"""LLM wrapper with two free-tier providers and automatic fallback.

Gemini is tried first, Groq second (free tiers rate-limit, so one backup matters).
Keys come from environment variables / .env, never from the code.

Hardening:
- API keys are sent in headers, never in URLs, and are redacted from every error message.
- If a configured model returns 404 (models get retired), we ask the provider which
  models this key can use and pick a suitable one automatically.
"""
import os
import re

import requests

from src import config  # noqa: F401  (loads .env)

TIMEOUT = 40
G_BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_BASE = "https://api.groq.com/openai/v1"
DEFAULT_GEMINI = "gemini-3.5-flash-lite"
DEFAULT_GROQ = "llama-3.3-70b-versatile"

_RESOLVED: dict[str, str] = {}  # provider -> model picked by discovery


def _err(resp, *secrets) -> str:
    """Short error text from a response: status + provider message, no URL, no key."""
    try:
        data = resp.json()
        e = data.get("error", resp.text) if isinstance(data, dict) else data
        msg = e.get("message", "") if isinstance(e, dict) else str(e)
    except Exception:  # noqa: BLE001
        msg = resp.text
    text = f"HTTP {resp.status_code}: {msg}"[:300]
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


# ---------------------------------------------------------------- Gemini
def _gemini_pick(key: str) -> str:
    r = requests.get(f"{G_BASE}/models", headers={"x-goog-api-key": key},
                     params={"pageSize": 200}, timeout=TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError("could not list Gemini models - " + _err(r, key))
    names = [m["name"].split("/", 1)[-1] for m in r.json().get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    skip = ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "vision")
    ok = [n for n in names if "flash" in n and not any(s in n for s in skip)]
    if not ok:
        raise RuntimeError("this Gemini key has no usable flash model")

    def rank(n):
        first = re.findall(r"\d+(?:\.\d+)?", n)
        return (1 if "lite" in n else 0, 0 if re.search("preview|exp", n) else 1,
                float(first[0]) if first else 0.0)

    return max(ok, key=rank)


def _gemini(prompt: str, system: str | None) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set")
    model = _RESOLVED.get("gemini") or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    for attempt in (1, 2):
        r = requests.post(f"{G_BASE}/models/{model}:generateContent",
                          headers={"x-goog-api-key": key}, json=body, timeout=TIMEOUT)
        if r.status_code == 404 and attempt == 1:
            model = _RESOLVED["gemini"] = _gemini_pick(key)
            continue
        if r.status_code != 200:
            raise RuntimeError(_err(r, key))
        try:
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("Gemini returned an empty answer (possibly blocked by safety filters)")
    raise RuntimeError("Gemini failed")


# ------------------------------------------------------------------ Groq
def _groq_pick(key: str) -> str:
    r = requests.get(f"{GROQ_BASE}/models", headers={"Authorization": f"Bearer {key}"},
                     timeout=TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError("could not list Groq models - " + _err(r, key))
    ids = [m["id"] for m in r.json().get("data", [])]
    for pref in (DEFAULT_GROQ, "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"):
        if pref in ids:
            return pref
    ok = [i for i in ids if not any(b in i.lower() for b in
                                    ("whisper", "guard", "tts", "playai", "embed", "distil"))]
    if not ok:
        raise RuntimeError("this Groq key has no usable chat model")
    return ok[0]


def _groq(prompt: str, system: str | None) -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set")
    model = _RESOLVED.get("groq") or os.getenv("GROQ_MODEL") or DEFAULT_GROQ
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": prompt})
    for attempt in (1, 2):
        r = requests.post(f"{GROQ_BASE}/chat/completions",
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "messages": messages, "temperature": 0.2},
                          timeout=TIMEOUT)
        gone = r.status_code == 404 or (r.status_code == 400 and "decommission" in r.text.lower())
        if gone and attempt == 1:
            model = _RESOLVED["groq"] = _groq_pick(key)
            continue
        if r.status_code != 200:
            raise RuntimeError(_err(r, key))
        try:
            return r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("Groq returned an empty answer")
    raise RuntimeError("Groq failed")


PROVIDERS = {"gemini": _gemini, "groq": _groq}


def chat(prompt: str, system: str | None = None, order=("gemini", "groq")) -> str:
    """Return the first successful completion; raise if every provider fails."""
    errors = []
    for name in order:
        try:
            return PROVIDERS[name](prompt, system)
        except Exception as exc:  # noqa: BLE001 - we want to fall through on anything
            msg = str(exc)
            for env in ("GEMINI_API_KEY", "GROQ_API_KEY"):
                if os.getenv(env):
                    msg = msg.replace(os.getenv(env), "***")
            errors.append(f"{name}: {msg}")
    raise RuntimeError("All LLM providers failed -> " + " | ".join(errors))


if __name__ == "__main__":
    print(chat("Reply with the single word: ready"))
