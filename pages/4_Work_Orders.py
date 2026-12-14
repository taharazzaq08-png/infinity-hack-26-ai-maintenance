import pandas as pd
import streamlit as st

from src.actions import alerts, automation
from src.actions import work_order as wo
from src.ui import get_predictor, get_search, mark_machine_repaired

from src import auth

auth.require_role("supervisor")

st.title("🧾 Work orders & alerts")
st.caption("A machine turning 🔴 creates a ticket (problem, priority, repair steps from the manual, "
           "assigned technician) and alerts the supervisor on Telegram.")

PRIORITY_ICON = {"critical": "🟥 Critical", "high": "🟧 High", "medium": "🟨 Medium"}
ALERT_ICON = {"sent": "📲 sent", "failed": "⚠️ failed", "not_configured": "⚠️ not set up",
              "not_sent": "-"}

search = get_search()
if search is None:
    st.warning("No manual loaded - work orders will have generic steps. Add a PDF to the manuals/ folder.")

# ---- Telegram status ---------------------------------------------------------------
with st.expander("📲 Telegram alerts: " + ("configured" if alerts.configured() else "NOT configured")):
    if alerts.configured():
        st.write("Alerts go to the supervisor's Telegram chat when a machine turns red.")
        if st.button("Send a test message"):
            ok, err = alerts.send_telegram("✅ Test from AI Maintenance Engineer: alerts are working.")
            if ok:
                st.success("Test message sent - check Telegram.")
            else:
                st.error(err)
    else:
        st.write("Put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in your `.env` file "
                 "(or in the hosting platform's secrets), then restart the app.")

# ---- create from current alerts ------------------------------------------------
st.subheader("Check the fleet now")
try:
    scores = get_predictor().score_latest()
except FileNotFoundError as e:
    st.error(str(e))
    scores = None

if scores is not None:
    n_red = int((scores["status"] == "red").sum())
    n_yellow = int((scores["status"] == "yellow").sum())
    c1, c2 = st.columns(2)
    c1.metric("🔴 Need a work order", n_red)
    c2.metric("🟡 On watch", n_yellow)
    include_yellow = st.checkbox("Also create (medium priority, no alert) tickets for 🟡 machines")
    if st.button("Create work orders and send alerts", type="primary"):
        with st.spinner("Writing repair steps from the manual..."):
            results = automation.handle_fleet(scores, search, include_yellow=include_yellow)
        created = sum(r["created"] for r in results)
        sent = sum(r["alert"] == "sent" for r in results)
        st.success(f"{created} new work order(s); {len(results) - created} machine(s) already had an "
                   f"active one; {sent} Telegram alert(s) sent.")
        bad = [r for r in results if r["alert"] in ("failed", "not_configured")]
        if bad:
            st.warning(f"Telegram alert not sent: {bad[0]['error']}")

st.divider()

# ---- list -----------------------------------------------------------------------
st.subheader("All work orders")
if "alert_flash" in st.session_state:
    st.success(st.session_state.pop("alert_flash"))
all_orders = wo.list_orders()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Open", sum(o["status"] == "open" for o in all_orders))
k2.metric("In progress", sum(o["status"] == "in_progress" for o in all_orders))
k3.metric("Completed", sum(o["status"] == "done" for o in all_orders))
k4.metric("Telegram alerts sent", sum(o["alert_status"] == "sent" for o in all_orders))

flt = st.radio("Show", ["Active", "All", "Done"], horizontal=True)
orders = all_orders
if flt == "Active":
    orders = [o for o in all_orders if o["status"] in wo.ACTIVE]
elif flt == "Done":
    orders = [o for o in all_orders if o["status"] == "done"]

if not orders:
    st.info("No work orders here yet.")
else:
    st.dataframe(pd.DataFrame([{
        "Order": wo.display_id(o["id"]), "Machine": o["machine_id"],
        "Priority": PRIORITY_ICON.get(o["priority"], o["priority"]),
        "Status": o["status"].replace("_", " "), "Technician": o["technician"],
        "Alert": ALERT_ICON.get(o["alert_status"], o["alert_status"]),
        "Created": o["created_at"].replace("T", " "),
    } for o in orders]), hide_index=True, width="stretch")

    names = wo.technicians()
    for o in orders:
        with st.expander(f"{wo.display_id(o['id'])} - Machine {o['machine_id']} - "
                         f"{PRIORITY_ICON.get(o['priority'], o['priority'])} - {o['status'].replace('_', ' ')}"):
            st.markdown(f"**Problem:** {o['problem']}")
            st.markdown("**Repair steps (from the manual):**")
            st.markdown(o["steps"])
            if o["alert_status"] in ("failed", "not_configured"):
                st.warning(f"Alert not delivered: {o['alert_error']}")
                if st.button("Resend alert", key=f"r{o['id']}"):
                    ok, err = alerts.notify_order(o)
                    if ok:
                        st.session_state["alert_flash"] = f"Alert sent for {wo.display_id(o['id'])}."
                        st.rerun()
                    else:
                        st.error(err)
            a, b, c = st.columns([2, 2, 1])
            tech = a.selectbox("Technician", names if o["technician"] in names else [o["technician"], *names],
                               index=(names.index(o["technician"]) if o["technician"] in names else 0),
                               key=f"t{o['id']}")
            stat = b.selectbox("Status", wo.STATUSES, index=wo.STATUSES.index(o["status"]),
                               format_func=lambda s: s.replace("_", " "), key=f"s{o['id']}")
            if c.button("Save", key=f"b{o['id']}"):
                wo.update_order(o["id"], status=stat, technician=tech)
                if stat == "done" and o["status"] != "done":
                    mark_machine_repaired(o["machine_id"])
                    st.session_state["alert_flash"] = (
                        f"{wo.display_id(o['id'])} marked done — Machine {o['machine_id']} "
                        "maintenance logged and health reset to 🟢."
                    )
                st.rerun()
