"""
Ollama LLM backend — drop-in replacement for mock_llm.

Requires a running Ollama instance (https://ollama.ai) with a model pulled.
Falls back to mock_llm automatically if Ollama is unreachable.

Setup:
    1. Install Ollama: https://ollama.ai/download
    2. Pull a model: ollama pull llama3.2
    3. Run the app:  LLM_BACKEND=ollama uvicorn app.main:app --reload

Environment variables:
    LLM_BACKEND      Set to "ollama" to activate (default: "mock")
    OLLAMA_MODEL     Model name (default: "llama3.2")
    OLLAMA_BASE_URL  Ollama server URL (default: "http://localhost:11434")
"""

import json
import os
import urllib.error
import urllib.request
from typing import Optional

from app.mock_llm import generate_response as _mock_fallback

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TIMEOUT_S = 180

_SYSTEM_PROMPT = (
    "You are a helpful AI assistant integrated into a WebSocket chat interface. "
    "Answer questions clearly and concisely."
)


def generate_response(user_message: str, session_id: Optional[str] = None) -> str:
    """
    Send user_message to Ollama and return the model's reply.
    If Ollama is unreachable or returns an error, falls back to mock_llm.
    """
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": user_message,
        "system": _SYSTEM_PROMPT,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["response"].strip()
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError, OSError):
        return _mock_fallback(user_message, session_id)
