"""Thin wrapper around Groq's OpenAI-compatible chat completions API."""

import os
from functools import lru_cache
from typing import Dict, Iterator, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

# Groq retires models regularly (llama-3.3-70b-versatile was shut down 2026-08-16),
# so the model is configurable without a code change.
DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def get_model() -> str:
    return os.getenv("GROQ_MODEL") or DEFAULT_MODEL


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    return OpenAI(
        base_url=os.getenv("GROQ_BASE_URL") or GROQ_BASE_URL,
        api_key=api_key,
        timeout=60,
        max_retries=2,
    )


def stream_chat(
    messages: List[Dict],
    tools: Optional[List[Dict]] = None,
    temperature: float = 0.5,
) -> Iterator:
    """Yield streamed chat completion chunks from Groq."""
    kwargs: Dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }
    if tools:
        kwargs["tools"] = tools
    return get_client().chat.completions.create(**kwargs)
