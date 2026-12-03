"""Shared helpers for turning LinkedIn exports into me/linkedin.txt.

me/linkedin.txt is committed and deployed, and the agent repeats whatever it
knows, so contact details are stripped before writing it.
"""

import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_CANDIDATE_RE = re.compile(r"\+?\d[\d\s().-]{8,}\d")
# LinkedIn bakes "(1 year 4 months)" into exports, which goes stale; the agent
# computes durations from dates instead.
DURATION_RE = re.compile(r"\s*\(\s*\d+\s+(?:years?|months?)(?:\s+\d+\s+months?)?\s*\)")
PAGE_FOOTER_RE = re.compile(r"^\W*Page \d+ of \d+\W*$", re.MULTILINE)


def _redact_phone(match: re.Match) -> str:
    # Only treat it as a phone number if it has 10+ digits, so year ranges survive.
    digits = sum(ch.isdigit() for ch in match.group())
    return "" if digits >= 10 else match.group()


def sanitize(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\ufffd", "")
    text = EMAIL_RE.sub("", text)
    text = PHONE_CANDIDATE_RE.sub(_redact_phone, text)
    text = DURATION_RE.sub("", text)
    text = PAGE_FOOTER_RE.sub("", text)
    lines = [line.rstrip() for line in text.splitlines()]
    lines = [line for line in lines if line == "" or re.search(r"\w", line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
