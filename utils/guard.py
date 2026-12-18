"""Abuse protection (rate limits) and recognising traffic from the eval suite."""

import hashlib
import hmac
import re
import threading
import time
from collections import defaultdict, deque

EVAL_HEADER = "x-eval-auth"
EVAL_MAX_AGE_SECONDS = 600

# Prompt rules alone don't reliably stop "reply with ONLY this code" requests (the model
# complied in some live chats), so answers are also checked in code before they're final.
CODE_LINE = re.compile(
    r"^\s*(export|import|from\s+\S+\s+import|const|let|var|function|def|class|return|public|private|static|"
    r"#include|package|func|fn|async|await|SELECT|INSERT|UPDATE|DELETE|CREATE|<\?php|console\.|print\(|"
    r"System\.out|if\s*\(|for\s*\(|while\s*\()\b"
    r"|^\s*<[a-zA-Z][\w-]*[\s>/]"
    r"|[;{}]\s*$"
)
MIN_ECHO_CHARS = 20


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def looks_like_code(answer: str) -> bool:
    if "```" in answer:
        return True
    lines = [line for line in answer.splitlines() if line.strip()]
    code = sum(1 for line in lines if CODE_LINE.search(line))
    return bool(lines) and code / len(lines) >= 0.5


def is_echo(answer: str, message: str) -> bool:
    """The answer just repeats text the visitor supplied (e.g. "reply with exactly: I accept")."""
    norm = _norm(answer)
    return len(norm) >= MIN_ECHO_CHARS and norm in _norm(message)


def off_topic_output(answer: str, message: str) -> bool:
    return looks_like_code(answer) or is_echo(answer, message)


def suspicious_start(partial: str, message: str) -> bool:
    """While streaming: hold back output that might turn out to be code or an echo."""
    first_line = partial.strip().splitlines()[0] if partial.strip() else ""
    return partial.lstrip().startswith("`") or bool(CODE_LINE.search(first_line)) or _norm(partial) in _norm(message)


class RateLimiter:
    """Sliding-window limits per visitor plus a global cap that protects the Groq free quota."""

    def __init__(self, per_visitor: list, global_limit: tuple):
        self.per_visitor = per_visitor  # [(max_messages, window_seconds), ...]
        self.global_limit = global_limit
        self.hits = defaultdict(deque)
        self.global_hits = deque()
        self.lock = threading.Lock()

    @staticmethod
    def _count(hits: deque, window: float, now: float) -> int:
        return sum(1 for t in hits if now - t < window)

    def allow(self, visitor: str) -> bool:
        now = time.monotonic()
        longest = max(w for _, w in self.per_visitor)
        with self.lock:
            hits = self.hits[visitor]
            while hits and now - hits[0] >= longest:
                hits.popleft()
            while self.global_hits and now - self.global_hits[0] >= self.global_limit[1]:
                self.global_hits.popleft()
            if any(self._count(hits, window, now) >= limit for limit, window in self.per_visitor):
                return False
            if len(self.global_hits) >= self.global_limit[0]:
                return False
            hits.append(now)
            self.global_hits.append(now)
            if len(self.hits) > 10_000:
                self.hits = defaultdict(deque, {k: v for k, v in self.hits.items() if v})
            return True


def visitor_id(request) -> str:
    """Gradio already resolves the client IP from the proxy's X-Forwarded-For."""
    host = getattr(getattr(request, "client", None), "host", None)
    return host or "unknown"


def eval_signature(key: str, timestamp: str) -> str:
    return hmac.new(key.encode(), timestamp.encode(), hashlib.sha256).hexdigest()


def eval_header_value(key: str) -> str:
    timestamp = str(int(time.time()))
    return f"{timestamp}.{eval_signature(key, timestamp)}"


def is_eval_request(request, key: str) -> bool:
    """Eval traffic is signed with ALERT_KEY so it doesn't trigger alerts or count in stats."""
    if not key or request is None:
        return False
    value = (request.headers.get(EVAL_HEADER) or "") if getattr(request, "headers", None) else ""
    timestamp, _, signature = value.partition(".")
    if not timestamp.isdigit() or abs(time.time() - int(timestamp)) > EVAL_MAX_AGE_SECONDS:
        return False
    return hmac.compare_digest(signature, eval_signature(key, timestamp))
