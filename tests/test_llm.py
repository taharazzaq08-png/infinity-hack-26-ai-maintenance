"""LLM wrapper tests with a faked HTTP layer (no network, no real keys)."""
import json

import pytest

from src import llm


class R:
    def __init__(self, status, data):
        self.status_code, self._d, self.text = status, data, json.dumps(data)

    def json(self):
        return self._d


@pytest.fixture(autouse=True)
def _clean():
    llm._RESOLVED.clear()


def test_gemini_retired_model_is_replaced_and_key_never_in_url(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRETKEY123")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")
    urls = []

    def post(url, headers=None, json=None, timeout=None):
        urls.append(url)
        if "gemini-2.0-flash" in url:
            return R(404, {"error": {"message": "models/gemini-2.0-flash is not found"}})
        return R(200, {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]})

    def get(url, headers=None, params=None, timeout=None):
        return R(200, {"models": [
            {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.8-flash-image", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/text-embedding-9", "supportedGenerationMethods": ["embedContent"]},
        ]})

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.requests, "get", get)
    assert llm._gemini("hi", None) == "hello"
    assert "gemini-3.8-flash:generateContent" in urls[-1]
    assert all("SECRETKEY123" not in u for u in urls)


def test_groq_decommissioned_model_is_replaced(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret")
    monkeypatch.setenv("GROQ_MODEL", "old-model")
    seen = []

    def post(url, headers=None, json=None, timeout=None):
        seen.append(json["model"])
        if json["model"] == "old-model":
            return R(404, {"error": {"message": "model_not_found"}})
        return R(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.requests, "get", lambda *a, **k: R(200, {"data": [
        {"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-20b"}]}))
    assert llm._groq("hi", None) == "ok"
    assert seen == ["old-model", "openai/gpt-oss-20b"]


def test_errors_never_contain_keys_or_urls(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRETKEY123")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret")
    monkeypatch.setattr(llm.requests, "post",
                        lambda *a, **k: R(500, {"error": {"message": "boom SECRETKEY123 gsk_secret"}}))
    with pytest.raises(RuntimeError) as e:
        llm.chat("hi")
    text = str(e.value)
    assert "SECRETKEY123" not in text and "gsk_secret" not in text and "http" not in text.lower().replace("http 500", "")
    assert "HTTP 500" in text
