"""Tests for Groq Whisper voice transcription and repair-history search (no network)."""
import json

import pandas as pd
import pytest
import requests

from src import llm
from src.actions import work_order as wo
from src.agent import manual_qa
from src.history import HistorySearch, extract_errors, extract_machine_id
from src.rag.search import ManualSearch
from src.voice import transcribe_audio


class _R:
    def __init__(self, status, data):
        self.status_code, self._d, self.text = status, data, json.dumps(data)

    def json(self):
        return self._d


def test_transcribe_audio_fallback_and_key_redaction(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret")
    models = []

    def post(url, headers=None, files=None, data=None, timeout=None):
        models.append(data["model"])
        if data["model"] == "whisper-large-v3":
            return _R(404, {"error": {"message": "model_not_found"}})
        return _R(200, {"text": "motor bohat garam ho rahi hai"})

    monkeypatch.setattr(requests, "post", post)
    out = transcribe_audio(b"RIFF....WAVE")
    assert out == "motor bohat garam ho rahi hai"
    assert models == ["whisper-large-v3", "whisper-large-v3-turbo"]


def test_transcribe_audio_errors_redact_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret")
    monkeypatch.setattr(
        requests, "post",
        lambda *a, **k: _R(500, {"error": {"message": "boom gsk_super_secret"}}),
    )
    with pytest.raises(RuntimeError) as exc:
        transcribe_audio(b"RIFF....WAVE")
    assert "gsk_super_secret" not in str(exc.value)


def test_history_extractors():
    assert extract_machine_id("Machine 4 has error2") == 4
    assert extract_machine_id("M12 vibration zyada hai") == 12
    assert extract_machine_id("motor overheating") is None
    assert extract_errors("error 2 and error5") == ["error2", "error5"]


def test_history_correlates_error_to_replacement_and_work_orders(tmp_path):
    pd.DataFrame([
        {"datetime": "2015-05-01 06:00:00", "machineID": 4, "errorID": "error2"},
    ]).to_csv(tmp_path / "PdM_errors.csv", index=False)
    pd.DataFrame([
        {"datetime": "2015-05-01 18:00:00", "machineID": 4, "comp": "comp2"},
    ]).to_csv(tmp_path / "PdM_maint.csv", index=False)
    pd.DataFrame([
        {"datetime": "2015-05-02 06:00:00", "machineID": 4, "failure": "comp2"},
    ]).to_csv(tmp_path / "PdM_failures.csv", index=False)
    pd.DataFrame([
        {"machineID": 4, "model": "model2", "age": 12},
    ]).to_csv(tmp_path / "PdM_machines.csv", index=False)

    db = tmp_path / "wo.db"
    wo.create_work_order(4, "red", 0.9, ["High vibration on Machine 4"], db_path=db)

    hs = HistorySearch(data_dir=tmp_path, db_path=db)
    res = hs.lookup("Machine 4 has error2, what happened before?")
    assert res["machine_id"] == 4
    joined = "\n".join(res["records"])
    assert "comp2" in joined and "error2" in joined and "WO-0001" in joined


def test_manual_qa_includes_repair_history(tmp_path, monkeypatch):
    pd.DataFrame([
        {"datetime": "2015-05-01 06:00:00", "machineID": 4, "errorID": "error2"},
    ]).to_csv(tmp_path / "PdM_errors.csv", index=False)
    pd.DataFrame([
        {"datetime": "2015-05-01 18:00:00", "machineID": 4, "comp": "comp2"},
    ]).to_csv(tmp_path / "PdM_maint.csv", index=False)
    pd.DataFrame(columns=["datetime", "machineID", "failure"]).to_csv(tmp_path / "PdM_failures.csv", index=False)
    pd.DataFrame([{"machineID": 4, "model": "model2", "age": 12}]).to_csv(tmp_path / "PdM_machines.csv", index=False)

    hs = HistorySearch(data_dir=tmp_path, db_path=tmp_path / "wo.db")
    ms = ManualSearch([{"id": "1", "source": "m.pdf", "pdf_page": 4, "printed_page": 4,
                        "text": "Motor overheating: check cooling ducts."}])
    seen = {}

    def fake_chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            return '{"intent":"maintenance","language":"english","english_query":"error2"}'
        seen["prompt"] = prompt
        return "Machine 4 had error2 before and comp2 was replaced [Repair History]."

    monkeypatch.setattr(llm, "chat", fake_chat)
    res = manual_qa.answer_question("Machine 4 has error2", ms, history=hs)
    assert res["kind"] == "answer"
    assert res["history_records"]
    assert "[Repair History]" in seen["prompt"]


def test_load_all_falls_back_to_snapshot_when_raw_missing(tmp_path, monkeypatch):
    from src import config
    from src.data import load as data_load

    missing_raw = tmp_path / "missing_raw"
    snap = tmp_path / "snapshot"
    snap.mkdir()
    for fname in data_load.FILES.values():
        if fname == "PdM_machines.csv":
            pd.DataFrame([{"machineID": 1, "model": "model1", "age": 5}]).to_csv(snap / fname, index=False)
        elif fname == "PdM_telemetry.csv":
            pd.DataFrame([{"datetime": "2015-01-01 00:00:00", "machineID": 1,
                           "volt": 170, "rotate": 440, "pressure": 100, "vibration": 40}]).to_csv(snap / fname, index=False)
        elif fname == "PdM_errors.csv":
            pd.DataFrame(columns=["datetime", "machineID", "errorID"]).to_csv(snap / fname, index=False)
        elif fname == "PdM_maint.csv":
            pd.DataFrame(columns=["datetime", "machineID", "comp"]).to_csv(snap / fname, index=False)
        else:
            pd.DataFrame(columns=["datetime", "machineID", "failure"]).to_csv(snap / fname, index=False)

    monkeypatch.setattr(config, "DATA_DIR", missing_raw)
    monkeypatch.setattr(config, "SNAPSHOT_DIR", snap)
    assert data_load.resolve_data_dir() == snap
    loaded = data_load.load_all()
    assert len(loaded["machines"]) == 1 and len(loaded["telemetry"]) == 1
