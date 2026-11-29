"""Client for any OpenAI-compatible chat API, including Ollama's.

Set it up with environment variables only, so keys never end up in configs, checkpoints or logs:

    RVB_LLM_BASE_URL   for example http://localhost:11434/v1 (Ollama)
    RVB_LLM_MODEL      the model name
    RVB_LLM_API_KEY    optional; leave unset for local models
"""

import json
import os
import urllib.request
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
PROMPTS = Path(__file__).parent / "prompts"
TIMEOUT_SECONDS = 120


class LLMError(RuntimeError):
    """The LLM couldn't be reached, or its answer wasn't usable."""


def configured() -> bool:
    return bool(os.environ.get("RVB_LLM_BASE_URL") and os.environ.get("RVB_LLM_MODEL"))


def extract_json(text: str) -> dict:
    """Return the first JSON object in the reply. Models often wrap it in prose or code fences."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
            return value
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    raise LLMError("the reply contained no JSON object")


def ask(prompt_file: str, report: dict, schema: type[T]) -> T:
    """Send the prompt and report, then validate the reply. Any failure raises LLMError."""
    if not configured():
        raise LLMError("set RVB_LLM_BASE_URL and RVB_LLM_MODEL")
    url = os.environ["RVB_LLM_BASE_URL"].rstrip("/") + "/chat/completions"
    if not url.startswith(("http://", "https://")):
        raise LLMError("RVB_LLM_BASE_URL must start with http:// or https://")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("RVB_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": os.environ["RVB_LLM_MODEL"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": (PROMPTS / prompt_file).read_text(encoding="utf-8")},
            {"role": "user", "content": json.dumps(report)},
        ],
    }
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            reply = json.load(response)["choices"][0]["message"]["content"]
        return schema.model_validate(extract_json(reply))
    except LLMError:
        raise
    except Exception as error:  # network, HTTP, reply format or validation
        raise LLMError(f"{type(error).__name__}: {str(error)[:200]}") from error
