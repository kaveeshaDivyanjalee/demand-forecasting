"""Optional local LLM summary with Ollama (free, runs on your computer).

No API key, no internet, no cost. Install Ollama from https://ollama.com, then:
    ollama pull llama3.2:3b
    ollama serve            (often already running after install)

If Ollama is not running, the app simply shows the rule-based advice.
We use plain HTTP (the `requests`-free urllib) so no extra package is needed.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "You are a supply-chain analyst writing for a store manager. "
    "Use ONLY the numbers in the JSON facts. Never invent numbers, dates or events. "
    "Write 3 to 5 short, simple sentences. End with one clear ordering action."
)


def ollama_available(base_url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def summarize(facts: dict, base_url: str, model: str, timeout: float = 60) -> str | None:
    body = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.2},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Facts:\n" + json.dumps(facts, indent=2)},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["message"]["content"].strip()
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError):
        return None
