"""Telegram alert + automation tests (HTTP and LLM faked; no network, no real token)."""
import sqlite3

import pandas as pd
import pytest
import requests

from src import config, llm
from src.actions import alerts, automation
from src.actions import work_order as wo
from src.rag.search import ManualSearch

TOKEN = "123456:SECRET-TOKEN"
CHUNKS = [{"id": "m-4-0", "source": "m.pdf", "pdf_page": 4, "printed_page": 10,
           "text": "Motor overheats under load | Blocked air ducts | Clean the air ducts. Fault finding."}]


class R:
    def __init__(self, status=200, data=None):
        self.status_code, self._d = status, data if data is not None else {"ok": True}
        self.text = str(self._d)

    def json(self):
        return self._d


@pytest.fixture()
def env(tmp_path, monkeypatch):
    tech = tmp_path / "t.json"
    tech.write_text('["Ali", "Sara"]')
    monkeypatch.setattr(config, "TECHNICIANS_FILE", tech)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "555")

    def chat(prompt, system=None, order=None):
        if "Return ONLY JSON" in prompt:
            return '{"intent":"maintenance","language":"english","english_query":"motor overheats under load"}'
        return "1. Clean the air ducts [PDF p.4]."

    monkeypatch.setattr(llm, "chat", chat)
    sent = []

    def post(url, json=None, timeout=None):
        sent.append((url, json))
        return R()

    monkeypatch.setattr(requests, "post", post)
    return tmp_path / "wo.db", ManualSearch(CHUNKS), sent


def test_red_reading_creates_ticket_and_sends_one_alert(env):
    db, search, sent = env
    res = automation.handle_status(12, "red", 0.93, ["Vibration is +55% vs normal"], search, db_path=db)
    assert res["created"] and res["alert"] == "sent"
    assert res["order"]["alert_status"] == "sent"
    url, body = sent[0]
    assert url.endswith("/sendMessage") and body["chat_id"] == "555"
    assert "Machine 12" in body["text"] and "WO-0001" in body["text"] and "CRITICAL" in body["text"]
    assert "[PDF p.4]" in body["text"]


def test_staying_red_does_not_spam(env):
    db, search, sent = env
    automation.handle_status(12, "red", 0.9, ["x"], search, db_path=db)
    again = automation.handle_status(12, "red", 0.95, ["x"], search, db_path=db)
    assert not again["created"] and again["alert"] == "sent" and len(sent) == 1


def test_yellow_gets_ticket_but_no_alert_and_green_nothing(env):
    db, search, sent = env
    y = automation.handle_status(3, "yellow", 0.2, ["x"], search, db_path=db)
    assert y["created"] and y["alert"] == "skipped" and y["order"]["priority"] == "medium"
    assert automation.handle_status(4, "green", 0.0, [], search, db_path=db) is None
    assert sent == []


def test_failed_send_is_recorded_hides_token_and_is_retried(env, monkeypatch):
    db, search, sent = env
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None:
                        R(404, {"ok": False, "description": f"Not Found {TOKEN}"}))
    res = automation.handle_status(5, "red", 0.9, ["x"], search, db_path=db)
    assert res["created"] and res["alert"] == "failed"
    assert TOKEN not in res["error"] and "token looks wrong" in res["error"]
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: R())
    retry = automation.handle_status(5, "red", 0.9, ["x"], search, db_path=db)
    assert not retry["created"] and retry["alert"] == "sent"
    assert wo.get_order(res["order"]["id"], db)["alert_status"] == "sent"


def test_network_error_never_leaks_token(env, monkeypatch):
    def boom(url, json=None, timeout=None):
        raise requests.ConnectionError(f"HTTPSConnectionPool: {url} unreachable")

    monkeypatch.setattr(requests, "post", boom)
    ok, err = alerts.send_telegram("hi")
    assert not ok and TOKEN not in err and "network error" in err


def test_timeout_shows_clean_message(env, monkeypatch):
    def slow(url, json=None, timeout=None):
        raise requests.ConnectTimeout(f"Connection to api.telegram.org timed out ({url})")

    monkeypatch.setattr(requests, "post", slow)
    ok, err = alerts.send_telegram("hi")
    assert not ok and TOKEN not in err and "timed out" in err and "HTTPSConnectionPool" not in err


def test_not_configured_is_explained_and_ticket_still_created(env, monkeypatch):
    db, search, _ = env
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    res = automation.handle_status(8, "red", 0.9, ["x"], search, db_path=db)
    assert res["created"] and res["alert"] == "not_configured" and "not configured" in res["error"]


def test_chat_not_found_hint(env, monkeypatch):
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None:
                        R(400, {"ok": False, "description": "Bad Request: chat not found"}))
    ok, err = alerts.send_telegram("hi")
    assert not ok and "press Start" in err


def test_fleet_handles_only_red_by_default(env):
    db, search, sent = env
    scores = pd.DataFrame([
        {"machineID": 1, "status": "red", "risk": 0.6, "reasons": ["a"]},
        {"machineID": 2, "status": "red", "risk": 0.95, "reasons": ["b"]},
        {"machineID": 3, "status": "yellow", "risk": 0.2, "reasons": ["c"]},
    ])
    res = automation.handle_fleet(scores, search, db_path=db)
    assert [r["order"]["machine_id"] for r in res] == [2, 1] and len(sent) == 2


def test_old_database_without_alert_columns_is_migrated(tmp_path):
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE work_orders (id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id INTEGER NOT NULL, "
              "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, priority TEXT NOT NULL, "
              "status TEXT NOT NULL DEFAULT 'open', problem TEXT NOT NULL, risk REAL, steps TEXT NOT NULL, "
              "technician TEXT, source TEXT NOT NULL DEFAULT 'auto')")
    c.execute("INSERT INTO work_orders (machine_id, created_at, updated_at, priority, problem, steps) "
              "VALUES (1,'2026-12-14T08:00:00','2026-12-14T08:00:00','high','p','s')")
    c.commit(); c.close()
    assert wo.list_orders(db_path=db)[0]["alert_status"] == "not_sent"
