"""Telegram alerts to the maintenance supervisor.

Errors never contain the bot token (it is part of Telegram's URL), and every failure is
reported with a plain hint, so a mistyped token or chat ID is easy to diagnose.
"""
import os

import requests

from src.actions import work_order as wo

API = "https://api.telegram.org"
TIMEOUT = 15
PRIORITY_LABEL = {"critical": "🟥 CRITICAL", "high": "🟧 HIGH", "medium": "🟨 MEDIUM"}


def configured() -> bool:
    return bool(os.getenv("TELEGRAM_BOT_TOKEN", "").strip() and os.getenv("TELEGRAM_CHAT_ID", "").strip())


def _hint(status: int, description: str) -> str:
    d = description.lower()
    if status in (401, 404):
        return " - the bot token looks wrong; copy it again from @BotFather (/mybots > API Token)."
    if "chat not found" in d:
        return " - wrong chat ID, or you have not sent your bot a message yet; open the bot, press Start, and try again."
    if status == 403:
        return " - the bot is blocked or removed from that chat; press Start on the bot again."
    return ""


def send_telegram(text: str) -> tuple[bool, str]:
    """Send a plain-text message. Returns (ok, error_message)."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat:
        return False, "Telegram is not configured (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env)"

    def clean(msg: str) -> str:
        return msg.replace(token, "***")

    try:
        r = requests.post(f"{API}/bot{token}/sendMessage", timeout=TIMEOUT,
                          json={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": True})
    except requests.Timeout:
        return False, (
            "Telegram network error: request timed out connecting to api.telegram.org "
            "(Telegram may be blocked on this local network/ISP — works from cloud deployment)."
        )
    except requests.RequestException:
        return False, (
            "Telegram network error: could not reach api.telegram.org "
            "(check your internet connection or network/ISP restrictions)."
        )
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code == 200 and data.get("ok"):
        return True, ""
    desc = str(data.get("description", r.text[:150]))
    return False, clean(f"HTTP {r.status_code}: {desc}{_hint(r.status_code, desc)}")


def format_alert(order: dict) -> str:
    steps = (order.get("steps") or "").strip()
    if len(steps) > 600:
        steps = steps[:600].rsplit(" ", 1)[0] + " ..."
    return (
        f"🔴 MACHINE ALERT - Machine {order['machine_id']}\n"
        f"Priority: {PRIORITY_LABEL.get(order['priority'], order['priority'])}\n\n"
        f"{order['problem']}\n\n"
        f"🧾 Work order {wo.display_id(order['id'])} assigned to {order['technician']}.\n\n"
        f"First steps (from the manual):\n{steps}"
    )


def notify_order(order: dict, db_path=None) -> tuple[bool, str]:
    """Send the alert for an order and record the outcome on it."""
    ok, err = send_telegram(format_alert(order))
    status = "sent" if ok else ("not_configured" if not configured() else "failed")
    wo.set_alert_status(order["id"], status, err, db_path)
    return ok, err
