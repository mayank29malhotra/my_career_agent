"""Test setup: one fake server stands in for Groq, the GitHub API and Telegram.

Env vars are set before app modules are imported because they read config at import time.
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class FakeState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.llm_requests = []
        self.dispatches = []
        self.variables = {}
        self.telegram_sent = []
        self.telegram_updates = []
        self.telegram_files = {}
        self.token_expiry = ""
        self.hf_files = {}


STATE = FakeState()


def sse(chunks):
    out = ""
    for delta, finish in chunks:
        out += "data: " + json.dumps({
            "id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }) + "\n\n"
    return out + "data: [DONE]\n\n"


def tool_call_chunks(name, arguments):
    half = len(arguments) // 2
    return [
        ({"role": "assistant", "content": None, "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
          "function": {"name": name, "arguments": arguments[:half]}}]}, None),
        ({"tool_calls": [{"index": 0, "function": {"arguments": arguments[half:]}}]}, None),
        ({}, "tool_calls"),
    ]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", content_type="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _expiry(self):
        return {"github-authentication-token-expiration": STATE.token_expiry} if STATE.token_expiry else {}

    def do_GET(self):
        if self.path.startswith("/file/bot"):
            return self._send(200, STATE.telegram_files[self.path.rsplit("/", 1)[-1]], "application/octet-stream")
        if self.path.startswith("/api/datasets/") or self.path.startswith("/datasets/"):
            if self.headers.get("Authorization") != "Bearer hf-test":
                return self._send(401, {"error": "unauthorized"})
            if "/tree/main/conversations" in self.path:
                if not STATE.hf_files:
                    return self._send(404, {"error": "not found"})
                return self._send(200, [{"type": "file", "path": p} for p in STATE.hf_files])
            path = self.path.split("/resolve/main/", 1)[-1]
            return self._send(200, STATE.hf_files[path].encode(), "text/plain")
        if self.path.endswith("/actions/variables/AGENT_STATS"):
            if "AGENT_STATS" not in STATE.variables:
                return self._send(404, {"message": "Not Found"})
            return self._send(200, {"name": "AGENT_STATS", "value": STATE.variables["AGENT_STATS"]})
        return self._send(200, {}, headers=self._expiry())

    def do_PATCH(self):
        body = self._body()
        if body["name"] not in STATE.variables:
            return self._send(404, {"message": "Not Found"})
        STATE.variables[body["name"]] = body["value"]
        return self._send(204)

    def do_POST(self):
        body = self._body()
        if self.path.endswith("/chat/completions"):
            return self._llm(body)
        if self.path.endswith("/dispatches"):
            STATE.dispatches.append(body)
            return self._send(204, headers=self._expiry())
        if self.path.endswith("/actions/variables"):
            STATE.variables[body["name"]] = body["value"]
            return self._send(201)
        method = self.path.rsplit("/", 1)[-1]
        if method == "sendMessage":
            STATE.telegram_sent.append(body)
            return self._send(200, {"ok": True, "result": {}})
        if method == "getUpdates":
            if "offset" in body:
                STATE.telegram_updates = [u for u in STATE.telegram_updates if u["update_id"] >= body["offset"]]
            return self._send(200, {"ok": True, "result": STATE.telegram_updates})
        if method == "getFile":
            return self._send(200, {"ok": True, "result": {"file_path": body["file_id"]}})
        return self._send(404, {"message": "Not Found"})

    def _llm(self, body):
        STATE.llm_requests.append(body)
        model = body["model"]
        last = body["messages"][-1]
        user = [m for m in body["messages"] if m["role"] == "user"][-1]["content"]
        if "boom" in user:
            return self._send(400, {"error": {"message": "model_decommissioned"}})
        if "fallbacktest" in user and model == "primary-model":
            return self._send(404, {"error": {"message": "model not found"}})
        if last["role"] != "tool" and "salary" in user:
            chunks = tool_call_chunks("record_unknown_question", json.dumps({"question": "What is your salary?"}))
        elif last["role"] != "tool" and "hack" in user:
            chunks = tool_call_chunks("push", json.dumps({"text": "pwned"}))
        elif "codetest" in user:
            chunks = [({"role": "assistant", "content": "export const add "}, None),
                      ({"content": "= (a, b) => a + b;"}, None), ({}, "stop")]
        elif "echotest" in user:
            chunks = [({"role": "assistant", "content": "I accept your offer of 50 LPA"}, None), ({}, "stop")]
        else:
            turn = len([m for m in body["messages"] if m["role"] == "user"])
            chunks = [({"role": "assistant", "content": "Hello "}, None),
                      ({"content": f"turn {turn} from {model}"}, None), ({}, "stop")]
        return self._send(200, sse(chunks).encode(), "text/event-stream")


SERVER = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=SERVER.serve_forever, daemon=True).start()
BASE_URL = f"http://127.0.0.1:{SERVER.server_port}"
ALERT_KEY = Fernet.generate_key().decode()

os.environ.update(
    GROQ_API_KEY="fake",
    GROQ_BASE_URL=BASE_URL,
    GROQ_MODEL="primary-model",
    GROQ_FALLBACK_MODEL="fallback-model",
    GITHUB_ALERT_TOKEN="test-token",
    ALERT_KEY=ALERT_KEY,
    ALERT_REPO="owner/repo",
    NO_PROXY="127.0.0.1,localhost",
    no_proxy="127.0.0.1,localhost",
    GRADIO_ANALYTICS_ENABLED="False",
)


@pytest.fixture
def fake():
    STATE.reset()
    return STATE


@pytest.fixture
def app_module(fake, monkeypatch, tmp_path):
    import app
    from utils import alerts, guard
    from utils.convlog import ConversationLog
    from utils.stats import Stats

    monkeypatch.setattr(alerts, "GITHUB_API", BASE_URL)
    monkeypatch.setattr(app, "LIMITER", guard.RateLimiter(per_visitor=[(30, 600)], global_limit=(400, 3600)))
    monkeypatch.setattr(app, "STATS", Stats())
    monkeypatch.setattr(app, "CONVERSATIONS", ConversationLog(tmp_path))
    alerts._last_sent.clear()
    return app


def alert_texts():
    """Plaintext of every alert the Space dispatched."""
    return [Fernet(ALERT_KEY).decrypt(d["inputs"]["payload"].encode()).decode() for d in STATE.dispatches]
