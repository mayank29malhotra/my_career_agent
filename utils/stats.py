"""Usage stats for the weekly Telegram digest.

Stats live in memory and are saved (encrypted with ALERT_KEY) to the GitHub Actions variable
AGENT_STATS so they survive Space restarts. That needs the alert token to have the
"Variables: Read and write" permission; without it stats still work but reset on restart.
"""

import hashlib
import json
import logging
import re
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone

import requests
from cryptography.fernet import Fernet, InvalidToken

from utils import alerts

logger = logging.getLogger("career_agent")

IST = timezone(timedelta(hours=5, minutes=30))
VARIABLE = "AGENT_STATS"
DIGEST_WEEKDAY = 0  # Monday
DIGEST_HOUR_IST = 9
MAX_VISITORS = 1000
MAX_QUESTIONS = 20
MAX_ASKED = 60
MAX_SAMPLES = 3
COUNTERS = ("chats", "messages", "contacts", "likes", "dislikes", "errors", "fallbacks", "rate_limited")


def _today() -> str:
    return datetime.now(IST).date().isoformat()


def _empty(last_digest: str = "") -> dict:
    return {"since": _today(), "visitors": [], "unanswered": [], "asked": [], "samples": [],
            "last_digest": last_digest, **{c: 0 for c in COUNTERS}}


def _normalise(question: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", question.lower()).split())


class Stats:
    def __init__(self):
        self.data = _empty()
        self.lock = threading.Lock()
        self.dirty = False

    def incr(self, field: str, n: int = 1) -> None:
        with self.lock:
            self.data[field] += n
            self.dirty = True

    def visitor(self, visitor_id: str) -> None:
        # Hashed with the week's start date, so raw IPs are never stored.
        digest = hashlib.sha256(f"{visitor_id}|{self.data['since']}".encode()).hexdigest()[:10]
        with self.lock:
            visitors = self.data["visitors"]
            if digest not in visitors and len(visitors) < MAX_VISITORS:
                visitors.append(digest)
                self.dirty = True

    def unanswered(self, question: str) -> None:
        with self.lock:
            self.data["unanswered"] = (self.data["unanswered"] + [question[:200]])[-MAX_QUESTIONS:]
            self.dirty = True

    def question(self, question: str, answer: str) -> None:
        """Remember recent questions (for "most asked") and a few full Q&As as samples."""
        with self.lock:
            self.data["asked"] = (self.data["asked"] + [question[:150]])[-MAX_ASKED:]
            sample = {"q": question[:200], "a": " ".join(answer.split())[:300]}
            self.data["samples"] = (self.data["samples"] + [sample])[-MAX_SAMPLES:]
            self.dirty = True

    # ------------------------------------------------------------ persistence

    def _url(self, name: str = "") -> str:
        base = f"{alerts.GITHUB_API}/repos/{alerts.ALERT_REPO}/actions/variables"
        return f"{base}/{name}" if name else base

    def load(self) -> None:
        if not alerts.configured():
            return
        try:
            response = requests.get(self._url(VARIABLE), headers=alerts.github_headers(), timeout=10)
            if response.status_code == 404:
                return
            response.raise_for_status()
            saved = json.loads(Fernet(alerts.ALERT_KEY).decrypt(response.json()["value"].encode()))
            with self.lock:
                self.data = {**_empty(), **saved}
            logger.info("Loaded stats since %s", self.data["since"])
        except (requests.RequestException, InvalidToken, ValueError, KeyError) as exc:
            logger.warning("Could not load stats (%s); starting fresh", type(exc).__name__)

    def save(self) -> None:
        if not (alerts.configured() and self.dirty):
            return
        with self.lock:
            value = Fernet(alerts.ALERT_KEY).encrypt(json.dumps(self.data).encode()).decode()
            self.dirty = False
        body = {"name": VARIABLE, "value": value}
        try:
            response = requests.patch(self._url(VARIABLE), headers=alerts.github_headers(), json=body, timeout=10)
            if response.status_code == 404:
                response = requests.post(self._url(), headers=alerts.github_headers(), json=body, timeout=10)
            response.raise_for_status()
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", "")
            logger.warning("Could not save stats (%s %s); add 'Variables: Read and write' to the token", type(exc).__name__, status)
            self.dirty = True

    # ---------------------------------------------------------------- digest

    def digest_due(self, now: datetime | None = None) -> bool:
        now = (now or datetime.now(IST)).astimezone(IST)
        return (now.weekday() == DIGEST_WEEKDAY and now.hour >= DIGEST_HOUR_IST
                and self.data["last_digest"] != now.date().isoformat())

    def digest_text(self) -> str:
        d = self.data
        lines = [
            f"Since {d['since']}:",
            f"💬 Chats: {d['chats']} from {len(d['visitors'])} visitor(s), {d['messages']} messages",
            f"🤝 New contacts: {d['contacts']}",
            f"❓ Unanswered questions: {len(d['unanswered'])}",
            *[f"   • {q}" for q in d["unanswered"]],
            f"👍 {d['likes']}  👎 {d['dislikes']}",
            f"⚙️ Errors: {d['errors']} · Fallback model used: {d['fallbacks']} · Rate-limited: {d['rate_limited']}",
        ]
        asked = d.get("asked", [])
        if asked:
            counts = Counter(_normalise(q) for q in asked)
            first_wording = {}
            for q in asked:
                first_wording.setdefault(_normalise(q), q)
            repeated = [(first_wording[k], n) for k, n in counts.most_common(5) if n > 1]
            if repeated:
                lines += ["", "🔁 Most asked:", *[f"   • {q} (×{n})" for q, n in repeated]]
            lines += ["", "🗨️ Latest questions:", *[f"   • {q}" for q in asked[-8:]]]
        for sample in d.get("samples", []):
            lines += ["", f"🧑 {sample['q']}", f"🤖 {sample['a']}"]
        if not d["chats"]:
            lines.append("\nQuiet week. Sharing the link on LinkedIn or your resume brings in more visitors.")
        return "\n".join(lines)

    def send_digest_if_due(self) -> None:
        if not self.digest_due():
            return
        if alerts.notify("📊 Weekly digest", self.digest_text()):
            with self.lock:
                self.data = _empty(last_digest=_today())
                self.dirty = True
            self.save()
