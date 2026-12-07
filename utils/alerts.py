"""Telegram alerts, sent via the alert.yml GitHub workflow because HF Spaces block api.telegram.org.

The repo is public and workflow inputs are visible to anyone, so alert text is encrypted
with ALERT_KEY and only the workflow decrypts it.
"""

import logging
import os
import threading
import time
from datetime import datetime, timezone

import requests
from cryptography.fernet import Fernet

logger = logging.getLogger("career_agent")

GITHUB_API = "https://api.github.com"
GITHUB_ALERT_TOKEN = os.getenv("GITHUB_ALERT_TOKEN", "").strip()
ALERT_KEY = os.getenv("ALERT_KEY", "").strip()
ALERT_REPO = os.getenv("ALERT_REPO", "mayank29malhotra/my_career_agent")
TELEGRAM_MAX_CHARS = 4000
TOKEN_EXPIRY_WARN_DAYS = 14

_last_sent: dict = {}
_lock = threading.Lock()


def configured() -> bool:
    return bool(GITHUB_ALERT_TOKEN and ALERT_KEY)


def github_headers() -> dict:
    return {
        "Authorization": f"Bearer {GITHUB_ALERT_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _throttled(key: str, seconds: float) -> bool:
    now = time.monotonic()
    with _lock:
        if key in _last_sent and now - _last_sent[key] < seconds:
            return True
        _last_sent[key] = now
        return False


def notify(title: str, body: str, throttle_key: str = "", throttle_seconds: float = 3600) -> bool:
    """Queue a Telegram message to me. With throttle_key, at most one per throttle_seconds."""
    if not configured():
        logger.warning("GITHUB_ALERT_TOKEN/ALERT_KEY not set; notification not sent: %s", title)
        return False
    if throttle_key and _throttled(throttle_key, throttle_seconds):
        return False
    text = f"{title}\n\n{body}"[:TELEGRAM_MAX_CHARS]
    try:
        payload = Fernet(ALERT_KEY).encrypt(text.encode("utf-8")).decode()
        response = requests.post(
            f"{GITHUB_API}/repos/{ALERT_REPO}/actions/workflows/alert.yml/dispatches",
            headers=github_headers(),
            json={"ref": "main", "inputs": {"payload": payload}},
            timeout=10,
        )
        response.raise_for_status()
    except ValueError:
        logger.error("ALERT_KEY is not a valid Fernet key")
        return False
    except requests.RequestException as exc:
        status = getattr(exc.response, "status_code", None)
        logger.error("Failed to dispatch alert workflow (%s %s)", type(exc).__name__, status or "")
        return False
    check_token_expiry(response.headers)
    return True


def trigger_workflow(workflow: str, inputs: dict | None = None) -> bool:
    """Start a workflow run now. Manual triggers start within seconds, unlike GitHub's
    scheduled runs, which are often delayed by hours on small repos."""
    if not GITHUB_ALERT_TOKEN:
        return False
    try:
        response = requests.post(
            f"{GITHUB_API}/repos/{ALERT_REPO}/actions/workflows/{workflow}/dispatches",
            headers=github_headers(),
            json={"ref": "main", "inputs": inputs or {}},
            timeout=10,
        )
        response.raise_for_status()
        return True
    except requests.RequestException as exc:
        status = getattr(exc.response, "status_code", None)
        logger.warning("Failed to trigger %s (%s %s)", workflow, type(exc).__name__, status or "")
        return False


def check_token_expiry(headers) -> None:
    """GitHub reports a fine-grained token's expiry on every response; warn me before it lapses."""
    raw = headers.get("github-authentication-token-expiration")
    if not raw:
        return
    try:
        expires = datetime.strptime(raw.replace(" UTC", ""), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return
    days_left = (expires - datetime.now(timezone.utc)).days
    if days_left <= TOKEN_EXPIRY_WARN_DAYS:
        notify(
            "⚠️ Alert token expiring",
            f"The GITHUB_ALERT_TOKEN used for these alerts expires on {expires:%d %b %Y} ({days_left} days).\n"
            "Regenerate it (same settings: this repo only, Actions + Variables read/write) and update the "
            "Space secret, or alerts will stop.",
            throttle_key="token-expiry",
            throttle_seconds=86400,
        )


def daily_token_check() -> None:
    if not GITHUB_ALERT_TOKEN:
        return
    try:
        response = requests.get(f"{GITHUB_API}/repos/{ALERT_REPO}", headers=github_headers(), timeout=10)
        if response.status_code == 401:
            logger.error("GITHUB_ALERT_TOKEN is invalid or expired; Telegram alerts are not being sent")
            return
        check_token_expiry(response.headers)
    except requests.RequestException as exc:
        logger.warning("Token check failed (%s)", type(exc).__name__)
