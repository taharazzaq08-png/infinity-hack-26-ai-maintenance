"""Work orders: auto-created maintenance tickets for machines that need attention.

Storage is a small SQLite file (no server). One OPEN work order per machine at a time:
asking again for a machine that already has an open/in-progress order returns that order
instead of creating a duplicate, so a machine staying red does not spam the team.
"""
import json
import sqlite3
from contextlib import closing
from datetime import datetime

from src import config
from src.agent.manual_qa import answer_question
from src.rag.search import ref

STATUSES = ["open", "in_progress", "done"]
ACTIVE = ("open", "in_progress")
PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2}

_SCHEMA = """CREATE TABLE IF NOT EXISTS work_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    machine_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    problem TEXT NOT NULL,
    risk REAL,
    steps TEXT NOT NULL,
    technician TEXT,
    source TEXT NOT NULL DEFAULT 'auto',
    alert_status TEXT NOT NULL DEFAULT 'not_sent',
    alert_error TEXT
)"""
_MIGRATIONS = {"alert_status": "TEXT NOT NULL DEFAULT 'not_sent'", "alert_error": "TEXT"}


def _conn(db_path=None):
    path = db_path or config.WORK_ORDERS_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.execute(_SCHEMA)
    have = {r[1] for r in c.execute("PRAGMA table_info(work_orders)")}
    for col, ddl in _MIGRATIONS.items():
        if col not in have:
            c.execute(f"ALTER TABLE work_orders ADD COLUMN {col} {ddl}")
    c.commit()
    return c


def display_id(order_id: int) -> str:
    return f"WO-{int(order_id):04d}"


def technicians() -> list[str]:
    try:
        names = json.loads(config.TECHNICIANS_FILE.read_text(encoding="utf-8"))
        names = [str(n).strip() for n in names if str(n).strip()]
        if names:
            return names
    except (OSError, ValueError):
        pass
    return ["Technician 1", "Technician 2", "Technician 3", "Technician 4"]


def priority_for(status: str, risk: float) -> str:
    if status == "red":
        return "critical" if risk >= 0.9 else "high"
    return "medium"


def pick_technician(db_path=None) -> str:
    """Least-loaded technician (fewest active orders); ties go to the first in the list."""
    names = technicians()
    with closing(_conn(db_path)) as c:
        rows = c.execute("SELECT technician, COUNT(*) n FROM work_orders "
                         "WHERE status IN ('open','in_progress') GROUP BY technician").fetchall()
    load = {r["technician"]: r["n"] for r in rows}
    return min(names, key=lambda n: (load.get(n, 0), names.index(n)))


def build_steps(machine_id: int, risk: float, reasons: list[str], search) -> str:
    """Repair steps for the ticket, from the manual, with page references."""
    signals = "; ".join(reasons[:3]) or "elevated failure risk"
    question = (f"Machine {machine_id} is at {risk:.0%} risk of failing within 24 hours. "
                f"Signals: {signals}. What should the technician inspect and fix?")
    res = answer_question(question, search)
    if res["kind"] == "answer":
        return res["answer"]
    if res["sources"]:  # AI unavailable: show the manual text itself
        lines = [f"- [{ref(h)}] {h['text'][:300]}" for h in res["sources"][:3]]
        return "AI summary unavailable. Relevant manual text:\n" + "\n".join(lines)
    return ("No matching procedure was found in the loaded manual. "
            "Inspect the machine and escalate to a senior technician.")


def _yellow_threshold() -> float:
    try:
        meta = json.loads((config.ARTIFACT_DIR / "meta.json").read_text(encoding="utf-8"))
        return float(meta.get("threshold_yellow", 0.05))
    except (OSError, ValueError, TypeError):
        return 0.05


def create_work_order(machine_id: int, status: str, risk: float, reasons: list[str],
                      search=None, source: str = "auto", db_path=None) -> tuple[dict, bool]:
    """Create a work order unless the machine already has an active one.

    Returns (order, created). `created` is False when an existing active order was returned.
    """
    machine_id = int(machine_id)
    with closing(_conn(db_path)) as c:
        row = c.execute("SELECT * FROM work_orders WHERE machine_id=? AND status IN ('open','in_progress') "
                        "ORDER BY id DESC LIMIT 1", (machine_id,)).fetchone()
    if row:
        return dict(row), False

    if risk < _yellow_threshold():  # flagged by the live sensor check, not by the 24h trend model
        head = f"Machine {machine_id} flagged {status.upper()}: current sensor reading is far outside normal."
    else:
        head = f"Machine {machine_id} flagged {status.upper()}: model failure risk {risk:.0%} within 24h."
    details = "; ".join(reasons[:3]) if reasons else ""
    problem = f"{head} {details}".strip()
    steps = build_steps(machine_id, risk, reasons, search) if search is not None else \
        "Inspect the machine according to its manual and report findings."
    now = datetime.now().isoformat(timespec="seconds")
    with closing(_conn(db_path)) as c:
        c.execute("BEGIN IMMEDIATE")
        existing = c.execute("SELECT * FROM work_orders WHERE machine_id=? AND status IN ('open','in_progress') "
                             "ORDER BY id DESC LIMIT 1", (machine_id,)).fetchone()
        if existing:
            c.rollback()
            return dict(existing), False
        tech = pick_technician(db_path)
        cur = c.execute(
            "INSERT INTO work_orders (machine_id, created_at, updated_at, priority, status, problem, "
            "risk, steps, technician, source) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (machine_id, now, now, priority_for(status, risk), "open", problem, float(risk),
             steps, tech, source))
        c.commit()
        oid = cur.lastrowid
        row = c.execute("SELECT * FROM work_orders WHERE id=?", (oid,)).fetchone()
    return dict(row), True


def create_for_alerts(scores, search=None, statuses=("red",), db_path=None) -> list[tuple[dict, bool]]:
    """scores: DataFrame from Predictor.score_latest(). Creates orders for the given statuses."""
    out = []
    for _, r in scores[scores["status"].isin(statuses)].sort_values("risk", ascending=False).iterrows():
        out.append(create_work_order(int(r["machineID"]), r["status"], float(r["risk"]),
                                     list(r["reasons"]), search, db_path=db_path))
    return out


def list_orders(status=None, db_path=None) -> list[dict]:
    q, args = "SELECT * FROM work_orders", ()
    if status:
        q, args = q + " WHERE status=?", (status,)
    with closing(_conn(db_path)) as c:
        rows = [dict(r) for r in c.execute(q + " ORDER BY id DESC", args).fetchall()]
    rows.sort(key=lambda r: (r["status"] == "done", PRIORITY_ORDER.get(r["priority"], 9), -r["id"]))
    return rows


def update_order(order_id: int, status=None, technician=None, db_path=None) -> None:
    if status is not None and status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    sets, args = ["updated_at=?"], [datetime.now().isoformat(timespec="seconds")]
    if status is not None:
        sets.append("status=?"); args.append(status)
    if technician is not None:
        sets.append("technician=?"); args.append(technician)
    with closing(_conn(db_path)) as c:
        cur = c.execute(f"UPDATE work_orders SET {', '.join(sets)} WHERE id=?", (*args, int(order_id)))
        c.commit()
        if cur.rowcount == 0:
            raise ValueError(f"No work order with id {order_id}")


def get_order(order_id: int, db_path=None) -> dict | None:
    with closing(_conn(db_path)) as c:
        row = c.execute("SELECT * FROM work_orders WHERE id=?", (int(order_id),)).fetchone()
    return dict(row) if row else None


def set_alert_status(order_id: int, status: str, error: str = "", db_path=None) -> None:
    with closing(_conn(db_path)) as c:
        c.execute("UPDATE work_orders SET alert_status=?, alert_error=? WHERE id=?",
                  (status, error or None, int(order_id)))
        c.commit()
