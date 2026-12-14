"""The automatic workflow: a machine turns red -> work order -> technician -> Telegram alert."""
from src.actions import alerts
from src.actions import work_order as wo


def handle_status(machine_id, status, risk, reasons, search=None, db_path=None, source="auto"):
    """Run the workflow for one machine. Returns None for green machines, else a dict:
    order (latest state), created (new ticket?), alert ('sent' / 'failed' / 'not_configured' /
    'skipped'), error. Only RED machines are alerted; yellow gets a medium ticket, no alert."""
    if status not in ("red", "yellow"):
        return None
    order, created = wo.create_work_order(machine_id, status, risk, list(reasons), search,
                                          source=source, db_path=db_path)
    error = ""
    if status != "red":
        alert = "skipped"
    elif created or order.get("alert_status") != "sent":  # retry if an earlier send failed
        ok, error = alerts.notify_order(order, db_path)
        alert = "sent" if ok else ("not_configured" if not alerts.configured() else "failed")
        order = wo.get_order(order["id"], db_path)
    else:
        alert = "sent"
    return {"order": order, "created": created, "alert": alert, "error": error}


def handle_fleet(scores, search=None, include_yellow=False, db_path=None):
    """scores: DataFrame from Predictor.score_latest(). Highest risk first."""
    wanted = ("red", "yellow") if include_yellow else ("red",)
    out = []
    for _, r in scores[scores["status"].isin(wanted)].sort_values("risk", ascending=False).iterrows():
        out.append(handle_status(int(r["machineID"]), r["status"], float(r["risk"]),
                                 list(r["reasons"]), search, db_path))
    return out
