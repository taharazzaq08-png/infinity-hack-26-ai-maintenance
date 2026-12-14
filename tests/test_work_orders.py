"""Work-order tests: dedupe, priority, assignment, steps fallback (LLM faked, temp database)."""
import pandas as pd
import pytest

from src import config, llm
from src.actions import work_order as wo
from src.rag.search import ManualSearch

CHUNKS = [
    {"id": "m-4-0", "source": "m.pdf", "pdf_page": 4, "printed_page": 10,
     "text": "Motor overheats under load | Blocked air ducts | Clean the air ducts. Fault finding corrective measure."},
    {"id": "m-5-0", "source": "m.pdf", "pdf_page": 5, "printed_page": 11,
     "text": "Unusual noise with load: check coupling alignment and the base."},
]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    tech = tmp_path / "technicians.json"
    tech.write_text('["Ali", "Sara"]')
    monkeypatch.setattr(config, "TECHNICIANS_FILE", tech)
    return tmp_path / "wo.db", ManualSearch(CHUNKS)


def _llm(monkeypatch, answer="1. Clean the air ducts [PDF p.4]."):
    def chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            return '{"intent":"maintenance","language":"english","english_query":"motor overheats under load"}'
        return answer
    monkeypatch.setattr(llm, "chat", chat)


def test_priority_rules():
    assert wo.priority_for("red", 0.95) == "critical"
    assert wo.priority_for("red", 0.5) == "high"
    assert wo.priority_for("yellow", 0.2) == "medium"


def test_create_uses_manual_steps_and_assigns_technician(env, monkeypatch):
    db, search = env
    _llm(monkeypatch)
    order, created = wo.create_work_order(12, "red", 0.93, ["Vibration is +55% vs normal"], search, db_path=db)
    assert created and order["priority"] == "critical" and order["status"] == "open"
    assert "[PDF p.4]" in order["steps"] and "Vibration" in order["problem"]
    assert order["technician"] == "Ali" and wo.display_id(order["id"]) == "WO-0001"


def test_no_duplicate_while_active_and_new_order_after_done(env, monkeypatch):
    db, search = env
    _llm(monkeypatch)
    first, _ = wo.create_work_order(7, "red", 0.7, ["x"], search, db_path=db)
    again, created = wo.create_work_order(7, "red", 0.8, ["x"], search, db_path=db)
    assert not created and again["id"] == first["id"]
    wo.update_order(first["id"], status="done", db_path=db)
    third, created = wo.create_work_order(7, "red", 0.8, ["x"], search, db_path=db)
    assert created and third["id"] != first["id"]


def test_work_is_spread_across_technicians(env, monkeypatch):
    db, search = env
    _llm(monkeypatch)
    techs = [wo.create_work_order(m, "red", 0.7, ["x"], search, db_path=db)[0]["technician"] for m in (1, 2, 3)]
    assert techs == ["Ali", "Sara", "Ali"]


def test_steps_fall_back_to_manual_text_when_llm_is_down(env, monkeypatch):
    db, search = env

    def boom(*a, **k):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(llm, "chat", boom)
    order, _ = wo.create_work_order(3, "red", 0.8, ["Motor overheats under load"], search, db_path=db)
    assert "AI summary unavailable" in order["steps"] and "PDF p.4" in order["steps"]


def test_create_for_alerts_only_red_by_default_and_highest_risk_first(env, monkeypatch):
    db, search = env
    _llm(monkeypatch)
    scores = pd.DataFrame([
        {"machineID": 1, "status": "green", "risk": 0.01, "reasons": []},
        {"machineID": 2, "status": "red", "risk": 0.6, "reasons": ["a"]},
        {"machineID": 3, "status": "red", "risk": 0.95, "reasons": ["b"]},
        {"machineID": 4, "status": "yellow", "risk": 0.2, "reasons": ["c"]},
    ])
    res = wo.create_for_alerts(scores, search, db_path=db)
    assert [o["machine_id"] for o, _ in res] == [3, 2]
    assert len(wo.list_orders(db_path=db)) == 2
    assert [o["machine_id"] for o in wo.list_orders(db_path=db)] == [3, 2]  # critical first


def test_update_validation(env, monkeypatch):
    db, search = env
    _llm(monkeypatch)
    order, _ = wo.create_work_order(5, "red", 0.7, ["x"], search, db_path=db)
    with pytest.raises(ValueError):
        wo.update_order(order["id"], status="bogus", db_path=db)
    with pytest.raises(ValueError):
        wo.update_order(9999, status="done", db_path=db)
    wo.update_order(order["id"], status="in_progress", technician="Sara", db_path=db)
    assert wo.list_orders("in_progress", db_path=db)[0]["technician"] == "Sara"


def test_mark_repaired_resets_red_machine_to_green_and_can_retrigger():
    if not (config.ARTIFACT_DIR / "model.json").exists():
        pytest.skip("Model artifact not present")
    from src.data.load import load_all
    from src.model.predict import Predictor

    pred = Predictor(data=load_all(config.SNAPSHOT_DIR))
    before = pred.score_latest().set_index("machineID")
    red_mids = before.index[before["status"] == "red"].tolist()
    assert red_mids, "Expected at least one red machine in snapshot"
    mid = int(red_mids[0])

    repaired = pred.mark_repaired(mid)
    assert repaired["status"] == "green"
    after = pred.score_latest().set_index("machineID")
    assert after.loc[mid, "status"] == "green"

    # A subsequent bad reading turns it red again
    spike = pred.score_reading(mid, {"volt": 260.0, "rotate": 446.0, "pressure": 100.0, "vibration": 85.0},
                               persist=True)
    assert spike["status"] == "red"
    assert pred.score_latest().set_index("machineID").loc[mid, "status"] == "red"


def test_wrong_csv_raises_clean_errors():
    if not (config.ARTIFACT_DIR / "model.json").exists():
        pytest.skip("Model artifact not present")
    from src.data.load import load_all
    from src.model.predict import Predictor

    pred = Predictor(data=load_all(config.SNAPSHOT_DIR))
    with pytest.raises(ValueError, match="Missing required columns"):
        pred.score_rows(pd.DataFrame([{"foo": 1, "bar": 2}]))
    with pytest.raises(ValueError, match="no data rows"):
        pred.score_rows(pd.DataFrame(columns=["machineID", "volt", "rotate", "pressure", "vibration"]))
    with pytest.raises(ValueError, match="invalid value for volt"):
        pred.score_rows(pd.DataFrame([{"machineID": 1, "volt": float("nan"), "rotate": 440, "pressure": 100, "vibration": 40}]))
    with pytest.raises(ValueError, match="unknown machineID 999"):
        pred.score_rows(pd.DataFrame([{"machineID": 999, "volt": 170, "rotate": 440, "pressure": 100, "vibration": 40}]))
