"""Voice-to-text transcription using Groq's free Whisper API.

Supports Urdu, Roman Urdu, and English speech from floor technicians using the
same GROQ_API_KEY already configured for LLM fallback.
"""
import os

import requests

from src import config  # noqa: F401  (loads .env)
from src.llm import GROQ_BASE, TIMEOUT, _err

DEFAULT_WHISPER = "whisper-large-v3"
FALLBACK_WHISPER = "whisper-large-v3-turbo"
DOMAIN_PROMPT = (
    "Factory machine maintenance question in Urdu or English: "
    "motor, pump, bearing, overheating, garam, awaaz, vibration, voltage, pressure, error1, error2."
)


def configured() -> bool:
    return bool((os.getenv("GROQ_API_KEY") or "").strip())


def transcribe_audio(audio_bytes: bytes, filename: str = "voice.wav", mime_type: str = "audio/wav") -> str:
    """Transcribe recorded audio bytes via Groq Whisper. Raises RuntimeError on failure."""
    if not audio_bytes:
        raise ValueError("Audio recording is empty.")
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set in .env (required for voice transcription).")

    model = (os.getenv("GROQ_WHISPER_MODEL") or DEFAULT_WHISPER).strip()
    models = [model] if model == FALLBACK_WHISPER else [model, FALLBACK_WHISPER]

    last_err = "Voice transcription failed."
    for m in models:
        try:
            r = requests.post(
                f"{GROQ_BASE}/audio/transcriptions",
                headers={"Authorization": f"Bearer {key}"},
                files={"file": (filename, audio_bytes, mime_type)},
                data={"model": m, "temperature": "0", "prompt": DOMAIN_PROMPT},
                timeout=TIMEOUT,
            )
        except requests.RequestException as exc:
            msg = str(exc).replace(key, "***")
            raise RuntimeError(f"Groq Whisper network error: {msg}") from exc

        if r.status_code == 200:
            try:
                text = (r.json().get("text") or "").strip()
            except ValueError as exc:
                raise RuntimeError("Groq Whisper returned invalid JSON.") from exc
            if not text:
                raise RuntimeError("No speech detected in the recording. Please try speaking closer to the mic.")
            return text

        last_err = _err(r, key)
        if r.status_code != 404:
            break

    raise RuntimeError(f"Groq Whisper error: {last_err}")
