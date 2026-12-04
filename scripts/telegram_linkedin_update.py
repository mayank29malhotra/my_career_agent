"""Update me/linkedin.txt from a LinkedIn PDF/ZIP sent to the Telegram bot.

Run by .github/workflows/linkedin_update.yml:
    python scripts/telegram_linkedin_update.py poll    # process files sent to the bot
    python scripts/telegram_linkedin_update.py remind  # monthly "time to refresh" message

Only messages from TELEGRAM_CHAT_ID are trusted; anyone else who finds the bot is ignored.
Actions logs are public, so never print the extracted profile text.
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

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from extract_linkedin_pdf import extract_linkedin_text  # noqa: E402
from extract_linkedin_zip import IncompleteExportError, extract_linkedin_zip  # noqa: E402

ROOT = SCRIPTS_DIR.parent
LINKEDIN_TXT = ROOT / "me" / "linkedin.txt"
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


def extract(path: Path) -> None:
    if path.suffix.lower() == ".pdf":
        extract_linkedin_text(path)
    else:
        os.chdir(ROOT)  # the ZIP extractor writes to the relative path me/linkedin.txt
        extract_linkedin_zip(path)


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

    doc = docs[-1]
    file_name = Path(doc.get("file_name") or "upload").name
    if not file_name.lower().endswith((".pdf", ".zip")):
        send(f"⚠️ {file_name} isn't a PDF or ZIP.\n\n{HOW_TO}")
        return 0
    if doc.get("file_size", 0) > MAX_FILE_BYTES:
        send("⚠️ That file is over 20 MB, which is too big for Telegram bots. Use the profile PDF instead.")
        return 0

    before = LINKEDIN_TXT.read_text(encoding="utf-8") if LINKEDIN_TXT.exists() else ""
    file_path = api("getFile", file_id=doc["file_id"])["file_path"]
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / file_name
        urllib.request.urlretrieve(f"{API_BASE}/file/bot{TOKEN}/{file_path}", local)
        try:
            extract(local)
        except IncompleteExportError:
            LINKEDIN_TXT.write_text(before, encoding="utf-8")
            send(f"⏳ {file_name} looks like the first, partial part of your LinkedIn export: it has no work "
                 "history, education or skills, so I've kept your current data.\n\n"
                 "LinkedIn emails the complete archive within about 24 hours. It includes everything from this "
                 "part too, so just send me that one.")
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
    if after == before:
        send("✅ Got it. Your LinkedIn data hasn't changed since the last update, so there's nothing to do.")
        return 0

    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0))
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    git("add", str(LINKEDIN_TXT))
    git("commit", "-m", f"Update LinkedIn data from Telegram ({file_name})")
    git("push")
    set_output("changed", "true")
    send(f"✅ LinkedIn data updated from {file_name} (+{added} / -{removed} lines).\n"
         "Your AI twin will reload with it in a few minutes.")
    return 0


def remind() -> int:
    last = git("log", "-1", "--format=%cs", "--", str(LINKEDIN_TXT))
    age = f" ({(date.today() - date.fromisoformat(last)).days} days ago)" if last else ""
    send(f"📅 Monthly reminder: refresh your AI twin's LinkedIn data.\nLast updated: {last or 'unknown'}{age}.\n\n{HOW_TO}")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "poll"
    sys.exit(remind() if mode == "remind" else poll())
