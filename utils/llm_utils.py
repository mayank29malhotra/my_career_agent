"""Thin wrapper around Groq's OpenAI-compatible chat completions API."""

import logging
import os
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Tuple

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
logger = logging.getLogger("career_agent")

# Groq retires models regularly (llama-3.3-70b-versatile was shut down 2026-08-16),
# so models are configurable and a fallback is tried when the primary fails.
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-20b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def get_model() -> str:
    return os.getenv("GROQ_MODEL") or DEFAULT_MODEL


def get_models() -> List[str]:
    fallback = os.getenv("GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip()
    models = [get_model()]
    if fallback and fallback.lower() != "none" and fallback not in models:
        models.append(fallback)
    return models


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
) -> Tuple[Iterator, str, List[str]]:
    """Start a streamed completion, falling back to the next model if one fails.

    Returns (stream, model_used, failures) where failures describes models that errored.
    """
    failures: List[str] = []
    for model in get_models():
        kwargs: Dict = {"model": model, "messages": messages, "temperature": temperature, "stream": True}
        if tools:
            kwargs["tools"] = tools
        try:
            return get_client().chat.completions.create(**kwargs), model, failures
        except openai.APIError as exc:
            status = getattr(exc, "status_code", "")
            failures.append(f"{model}: {type(exc).__name__} {status}".strip())
            logger.warning("Model %s failed (%s %s)", model, type(exc).__name__, status)
            last_exc = exc
    raise last_exc
