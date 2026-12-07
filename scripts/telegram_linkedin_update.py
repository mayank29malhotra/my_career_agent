"""Update me/linkedin.txt from a LinkedIn PDF/ZIP sent to the Telegram bot.

Run by .github/workflows/linkedin_update.yml:
    python scripts/telegram_linkedin_update.py poll    # process files sent to the bot
    python scripts/telegram_linkedin_update.py remind  # monthly "time to refresh" message

Only messages from TELEGRAM_CHAT_ID are trusted; anyone else who finds the bot is ignored.
Actions logs are public, so never print the extracted profile text.

LinkedIn can deliver an export in installments, and which files land in which part varies.
So each ZIP is recognised by the profile files it contains (see EXPORT_FILES), merged with
parts received in the last PART_MAX_AGE_DAYS, and linkedin.txt is only rewritten once the
combined parts include work history. Raw parts are kept between runs in
me/linkedin_export.enc, encrypted with ALERT_KEY because the repo is public.
"""

import difflib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from extract_linkedin_pdf import extract_linkedin_text  # noqa: E402
from extract_linkedin_zip import EXPORT_FILES, IncompleteExportError, build_text, read_export_files  # noqa: E402

ROOT = SCRIPTS_DIR.parent
LINKEDIN_TXT = ROOT / "me" / "linkedin.txt"
PARTS_FILE = ROOT / "me" / "linkedin_export.enc"
PART_MAX_AGE_DAYS = 7
ALERT_KEY = os.getenv("ALERT_KEY", "").strip()
API_BASE = os.getenv("TELEGRAM_API_BASE", "https://api.telegram.org")
TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
CHAT_ID = str(os.environ["TELEGRAM_CHAT_ID"]).strip()
MAX_FILE_BYTES = 20 * 1024 * 1024  # Telegram bot download limit
MIN_CHARS = 300
HOW_TO = (
    "Send me your LinkedIn profile PDF (linkedin.com on desktop → your profile → More → Save to PDF) "
    "or your LinkedIn data-export ZIP, and I'll update your AI twin."
)


def api(method: str, **params):
    request = urllib.request.Request(
        f"{API_BASE}/bot{TOKEN}/{method}",
        data=json.dumps(params).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["result"]


def send(text: str) -> None:
    api("sendMessage", chat_id=CHAT_ID, text=text, disable_web_page_preview=True)


def set_output(name: str, value: str) -> None:
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"{name}={value}\n")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def commit(message: str, *paths: Path) -> bool:
    git("add", *[str(p) for p in paths if p.exists()])
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        return False
    git("commit", "-m", message)
    git("push")
    return True


# ------------------------------------------------------------ export parts

def load_parts(today: date) -> dict:
    """Recent export parts: {csv name: {"content", "received", "source"}}."""
    if not (ALERT_KEY and PARTS_FILE.exists()):
        return {}
    try:
        parts = json.loads(Fernet(ALERT_KEY).decrypt(PARTS_FILE.read_bytes()))
    except (InvalidToken, ValueError):
        print("::warning::Could not decrypt stored export parts; starting fresh")
        return {}
    return {name: part for name, part in parts.items()
            if (today - date.fromisoformat(part["received"])).days <= PART_MAX_AGE_DAYS}


def save_parts(parts: dict) -> None:
    if ALERT_KEY:
        PARTS_FILE.write_bytes(Fernet(ALERT_KEY).encrypt(json.dumps(parts).encode()))


def describe(parts: dict) -> str:
    """e.g. 'profile, skills (from part1.zip); work history, education (from part2.zip)'."""
    by_source: dict = {}
    for name in EXPORT_FILES:
        if name in parts:
            by_source.setdefault(parts[name]["source"], []).append(EXPORT_FILES[name])
    return "; ".join(f"{', '.join(labels)} (from {source})" for source, labels in by_source.items())


class NoProfileFilesError(Exception):
    """The ZIP has none of EXPORT_FILES (e.g. only messages and connections)."""


def update_from_zip(path: Path, file_name: str) -> dict:
    """Merge this ZIP with recent parts and rebuild linkedin.txt. Raises IncompleteExportError
    (after storing the part) if work history hasn't arrived yet."""
    found = read_export_files(path)
    print(f"{file_name}: {', '.join(EXPORT_FILES[n] for n in found) or 'no profile files'}")
    if not found:
        raise NoProfileFilesError()
    today = date.today()
    parts = load_parts(today)
    parts.update({name: {"content": content, "received": today.isoformat(), "source": file_name}
                  for name, content in found.items()})
    save_parts(parts)
    os.chdir(ROOT)  # the ZIP extractor writes to the relative path me/linkedin.txt
    build_text({name: part["content"] for name, part in parts.items()})
    return parts


def poll() -> int:
    updates = api("getUpdates", timeout=0, allowed_updates=["message"])
    if not updates:
        print("No new messages")
        return 0
    # Acknowledge everything up front so a failure can't cause the same file to be retried forever.
    api("getUpdates", offset=updates[-1]["update_id"] + 1, timeout=0)

    mine = [u["message"] for u in updates if str(u.get("message", {}).get("chat", {}).get("id")) == CHAT_ID]
    docs = [m["document"] for m in mine if m.get("document")]
    print(f"{len(updates)} update(s): {len(mine)} from owner, {len(docs)} file(s), {len(updates) - len(mine)} ignored")
    if not docs:
        if mine:
            send(HOW_TO)
        return 0

    # Every file, in the order sent: installments often arrive together and must all be combined.
    return max(handle_document(doc) for doc in docs)


def handle_document(doc: dict) -> int:
    file_name = Path(doc.get("file_name") or "upload").name
    if not file_name.lower().endswith((".pdf", ".zip")):
        send(f"⚠️ {file_name} isn't a PDF or ZIP.\n\n{HOW_TO}")
        return 0
    if doc.get("file_size", 0) > MAX_FILE_BYTES:
        send("⚠️ That file is over 20 MB, which is too big for Telegram bots. Use the profile PDF instead.")
        return 0

    before = LINKEDIN_TXT.read_text(encoding="utf-8") if LINKEDIN_TXT.exists() else ""
    file_path = api("getFile", file_id=doc["file_id"])["file_path"]
    parts: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / file_name
        urllib.request.urlretrieve(f"{API_BASE}/file/bot{TOKEN}/{file_path}", local)
        try:
            if file_name.lower().endswith(".pdf"):
                extract_linkedin_text(local)
            else:
                parts = update_from_zip(local, file_name)
        except IncompleteExportError:
            LINKEDIN_TXT.write_text(before, encoding="utf-8")
            if not ALERT_KEY:
                send(f"⏳ {file_name} has no work history, and I can't keep parts without the ALERT_KEY "
                     "secret, so nothing changed. Send the part of your export that includes work history.")
                return 0
            commit(f"Store LinkedIn export part ({file_name})", PARTS_FILE)
            send(f"📦 Got part of your LinkedIn export. So far I have: {describe(load_parts(date.today()))}.\n\n"
                 "Your work history isn't in it yet, so I've kept your current data. Send me the other part "
                 f"when LinkedIn emails it and I'll combine them (parts are kept for {PART_MAX_AGE_DAYS} days).")
            return 0
        except NoProfileFilesError:
            LINKEDIN_TXT.write_text(before, encoding="utf-8")
            send(f"⚠️ {file_name} doesn't contain any profile files (profile, work history, education, skills…). "
                 "It's probably the messages/connections part of the export. Nothing changed.")
            return 0
        except (Exception, SystemExit) as exc:
            LINKEDIN_TXT.write_text(before, encoding="utf-8")
            print(f"::error::Extraction failed: {type(exc).__name__}")
            send(f"⚠️ Couldn't read {file_name} ({type(exc).__name__}). Nothing was changed.\n\n{HOW_TO}")
            return 1

    after = LINKEDIN_TXT.read_text(encoding="utf-8")
    if len(after.strip()) < MIN_CHARS:
        LINKEDIN_TXT.write_text(before, encoding="utf-8")
        send(f"⚠️ I could only find {len(after.strip())} characters of profile text in {file_name}, "
             "so I didn't change anything. Is it the right file?")
        return 1
    combined = f"\nCombined: {describe(parts)}" if len({p['source'] for p in parts.values()}) > 1 else ""
    if after == before:
        commit(f"Store LinkedIn export part ({file_name})", PARTS_FILE)
        send(f"✅ Got it. Your LinkedIn data hasn't changed since the last update, so there's nothing to do.{combined}")
        return 0

    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0))
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    commit(f"Update LinkedIn data from Telegram ({file_name})", LINKEDIN_TXT, PARTS_FILE)
    set_output("changed", "true")
    send(f"✅ LinkedIn data updated from {file_name} (+{added} / -{removed} lines).{combined}\n"
         "Your AI twin will reload with it in a few minutes. If LinkedIn sends another part later, "
         "send that too and I'll add it.")
    return 0


def remind() -> int:
    last = git("log", "-1", "--format=%cs", "--", str(LINKEDIN_TXT))
    age = f" ({(date.today() - date.fromisoformat(last)).days} days ago)" if last else ""
    send(f"📅 Monthly reminder: refresh your AI twin's LinkedIn data.\nLast updated: {last or 'unknown'}{age}.\n\n{HOW_TO}")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "poll"
    sys.exit(remind() if mode == "remind" else poll())
