"""Keep the prompt small: projects go in as a one-line index, and full details are added
only for the projects a conversation is about.

Groq's free plan allows 8K tokens/minute, and full write-ups of every project made each
request ~6.5K tokens. The index stays in the (cacheable) system prompt; the selected details
go in a later message so the prompt prefix stays identical across requests.
"""

import math
import re
from dataclasses import dataclass

PROJECTS_HEADING = re.compile(r"^# PROJECTS.*$", re.MULTILINE)
NEXT_TOP_HEADING = re.compile(r"^# ", re.MULTILINE)
WORD = re.compile(r"[a-z0-9+#]{3,}")
STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "are", "was", "what", "how", "about", "tell", "that", "this",
    "have", "has", "did", "can", "from", "using", "used", "use", "built", "build", "any", "some", "more",
    "project", "projects", "work", "worked", "made", "app", "application", "system", "which", "who", "why",
    "when", "where", "does", "into", "like", "also", "its", "our", "their", "them", "they", "been", "proud",
}
MAX_DETAILED = 3
MIN_SCORE = 1.5  # one rare word is enough; one word shared by most projects isn't
SUMMARY_CHARS = 140


@dataclass
class Project:
    title: str
    body: str

    def summary(self) -> str:
        lines = [line.strip() for line in self.body.splitlines() if line.strip()]
        duration = next((line.removeprefix("Duration:").strip() for line in lines if line.startswith("Duration:")), "")
        text = " ".join(line for line in lines if not line.startswith(("Duration:", "URL:")))
        first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
        if len(first) > SUMMARY_CHARS:
            first = first[:SUMMARY_CHARS].rsplit(" ", 1)[0] + "…"
        return f"- {self.title}" + (f" ({duration})" if duration else "") + (f": {first}" if first else "")

    def details(self) -> str:
        return f"## {self.title}\n{self.body.strip()}"


def split_projects(linkedin: str) -> tuple:
    """Return (linkedin text with the projects section replaced by an index, [Project])."""
    match = PROJECTS_HEADING.search(linkedin)
    if not match:
        return linkedin, []
    end_match = NEXT_TOP_HEADING.search(linkedin, match.end())
    end = end_match.start() if end_match else len(linkedin)
    section = linkedin[match.end():end]
    projects = []
    for block in re.split(r"^## ", section, flags=re.MULTILINE)[1:]:
        title, _, body = block.partition("\n")
        projects.append(Project(title.strip(), body))
    if not projects:
        return linkedin, []
    index = (f"{match.group(0)}\nOne-line index. Full details of the projects relevant to the conversation are "
             "provided separately; if a project's details aren't provided, describe it only from this index.\n"
             + "\n".join(p.summary() for p in projects) + "\n")
    return linkedin[:match.start()] + index + linkedin[end:], projects


def _words(text: str) -> set:
    # Light stemming so "apps"/"app" and "agents"/"agent" match.
    words = (w[:-1] if len(w) > 4 and w.endswith("s") else w for w in WORD.findall(text.lower()))
    return {w for w in words if w not in STOPWORDS}


def relevant_projects(projects: list, query: str, limit: int = MAX_DETAILED) -> list:
    """Projects matching the query's words. Rare words count more than ones most projects share
    (e.g. "Orion" or "Flutter" vs "Python"), and title matches count double. For a generic
    question about projects, fall back to the most recent ones."""
    words = _words(query)
    project_words = [(_words(p.title), _words(p.title + " " + p.body)) for p in projects]
    count = len(projects)
    scored = []
    for position, (project, (title_words, all_words)) in enumerate(zip(projects, project_words)):
        score = 0.0
        for word in words & all_words:
            frequency = sum(1 for _, other in project_words if word in other)
            score += math.log(1 + count / frequency) * (2 if word in title_words else 1)
        if score >= MIN_SCORE:
            scored.append((-score, position, project))
    if scored:
        return [project for *_, project in sorted(scored)[:limit]]
    if re.search(r"\bprojects?\b|built|side|portfolio|proud", query, re.IGNORECASE):
        return projects[:limit]
    return []
