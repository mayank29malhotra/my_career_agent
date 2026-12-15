"""Conversation log: what visitors ask and what the twin answers.

- Every turn is appended to a JSONL file and pushed (every 10 min) to a PRIVATE Hugging Face
  dataset (CONVERSATIONS_DATASET) when HF_TOKEN is set. Visitors are told chats are saved.
- When a conversation has been idle for IDLE_SECONDS, its transcript is sent to me on Telegram.
- Raw IPs are never stored; visitors are identified by a salted hash.
"""

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from utils import alerts
from utils.transcript import format_transcript

logger = logging.getLogger("career_agent")

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
DATASET = os.getenv("CONVERSATIONS_DATASET", "yomayank/career-agent-conversations")
LOG_DIR = Path(os.getenv("CONVERSATIONS_DIR", "/tmp/conversations"))
IDLE_SECONDS = 600


def _hash(value: str) -> str:
    return hashlib.sha256(f"{alerts.ALERT_KEY}|{value}".encode()).hexdigest()[:12]


class ConversationLog:
    def __init__(self, log_dir: Path = LOG_DIR):
        self.log_dir = log_dir / "conversations"
        self.file_id = uuid.uuid4().hex[:8]  # one file per process, so restarts never clash
        self.lock = threading.Lock()
        self.open_sessions: dict = {}
        self.scheduler = None

    def start_uploads(self) -> None:
        if not HF_TOKEN:
            logger.warning("HF_TOKEN not set; conversations are only sent to Telegram, not saved")
            return
        try:
            from huggingface_hub import CommitScheduler

            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.scheduler = CommitScheduler(repo_id=DATASET, repo_type="dataset", folder_path=self.log_dir.parent,
                                             every=10, private=True, token=HF_TOKEN)
            logger.info("Saving conversations to private dataset %s", DATASET)
        except Exception as exc:
            logger.error("Could not start conversation uploads (%s)", type(exc).__name__)

    def record(self, session: str, visitor: str, question: str, answer: str, **meta) -> None:
        now = datetime.now(timezone.utc)
        turn = {"time": now.isoformat(timespec="seconds"), "session": _hash(session), "visitor": _hash(visitor),
                "question": question, "answer": answer, **meta}
        path = self.log_dir / f"{now:%Y-%m-%d}_{self.file_id}.jsonl"
        lock = self.scheduler.lock if self.scheduler else self.lock
        with lock:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(turn, ensure_ascii=False) + "\n")
        with self.lock:
            entry = self.open_sessions.setdefault(turn["session"], {"turns": [], "last": 0.0})
            entry["turns"].append(turn)
            entry["last"] = time.monotonic()

    def flush_idle(self, idle_seconds: float = IDLE_SECONDS) -> int:
        """Send a Telegram transcript for each conversation that has gone quiet. Returns how many."""
        now = time.monotonic()
        with self.lock:
            done = [s for s, e in self.open_sessions.items() if now - e["last"] >= idle_seconds]
            finished = [self.open_sessions.pop(s) for s in done]
        for entry in finished:
            alerts.notify(f"💬 Conversation ({len(entry['turns'])} message(s))", format_transcript(entry["turns"]))
        return len(finished)
