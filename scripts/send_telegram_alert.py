"""Decrypt an alert from the Space and send it to Telegram. Run by .github/workflows/alert.yml.

The repo is public and workflow_dispatch inputs are visible to anyone, so the Space
encrypts alerts (Fernet, key in ALERT_KEY) and only this script sees the plaintext.
Never print the decrypted text: Actions logs are public too.
"""

import json
import os
import sys
import urllib.error
import urllib.request

from cryptography.fernet import Fernet, InvalidToken

MAX_AGE_SECONDS = 24 * 3600


def main() -> int:
    try:
        text = Fernet(os.environ["ALERT_KEY"]).decrypt(os.environ["PAYLOAD"].encode(), ttl=MAX_AGE_SECONDS).decode()
    except (InvalidToken, ValueError):
        print("::error::Could not decrypt alert. Check that ALERT_KEY matches on the Space and in GitHub secrets.")
        return 1

    api_base = os.getenv("TELEGRAM_API_BASE", "https://api.telegram.org")
    request = urllib.request.Request(
        f"{api_base}/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
        data=json.dumps({
            "chat_id": os.environ["TELEGRAM_CHAT_ID"],
            "text": text,
            "disable_web_page_preview": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            print(f"Telegram responded {response.status}")
    except urllib.error.HTTPError as exc:
        print(f"::error::Telegram responded {exc.code}. Check TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID and that you've messaged the bot.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
