"""LLM wrapper with two free-tier providers and automatic fallback.

Gemini is tried first, Groq second (free tiers rate-limit, so one backup matters).
Keys come from environment variables / .env, never from the code.
"""
import os

import requests

from src import config  # noqa: F401  (loads .env)

TIMEOUT = 40


def _gemini(prompt: str, system: str | None) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set")
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    r = requests.post(url, params={"key": key}, json=body, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def _groq(prompt: str, system: str | None) -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": messages, "temperature": 0.2},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


PROVIDERS = {"gemini": _gemini, "groq": _groq}


def chat(prompt: str, system: str | None = None, order=("gemini", "groq")) -> str:
    """Return the first successful completion; raise if every provider fails."""
    errors = []
    for name in order:
        try:
            return PROVIDERS[name](prompt, system)
        except Exception as exc:  # noqa: BLE001 - we want to fall through on anything
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All LLM providers failed -> " + " | ".join(errors))


if __name__ == "__main__":
    print(chat("Reply with the single word: ready"))
