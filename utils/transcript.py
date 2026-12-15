"""Format conversation turns for Telegram. Dependency-free: also used by GitHub Actions scripts."""

QUESTION_CHARS = 300
ANSWER_CHARS = 500


def format_transcript(turns: list, budget: int = 3800) -> str:
    parts = []
    for turn in turns:
        flags = " ❓" if turn.get("unanswered") else (" ⚠️" if turn.get("error") else "")
        parts.append(f"🧑 {_short(turn['question'], QUESTION_CHARS)}\n🤖{flags} {_short(turn['answer'], ANSWER_CHARS)}")
    text = "\n\n".join(parts)
    if len(text) > budget:
        text = text[:budget].rsplit("\n", 1)[0] + "\n…(truncated; full log in the HF dataset)"
    return text


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"
