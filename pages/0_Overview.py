import json

import pandas as pd
import streamlit as st

from src import auth, config
from src.actions import work_order as wo
from src.config import STATUS_EMOJI
from src.ui import get_predictor

auth.require_role("manager")
st.title("📈 Plant overview")
st.caption("A read-only summary for the plant manager: machine health, maintenance jobs and prediction accuracy.")

try:
    scores = get_predictor().score_latest()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.subheader("Machines right now")
c = st.columns(4)
c[0].metric("Machines", len(scores))
c[1].metric("🔴 At risk", int((scores["status"] == "red").sum()))
c[2].metric("🟡 Watch", int((scores["status"] == "yellow").sum()))
c[3].metric("🟢 Healthy", int((scores["status"] == "green").sum()))

st.subheader("Maintenance jobs")
orders = wo.list_orders()
done = [o for o in orders if o["status"] == "done"]
hours = [(pd.Timestamp(o["updated_at"]) - pd.Timestamp(o["created_at"])).total_seconds() / 3600 for o in done]
j = st.columns(4)
j[0].metric("Open", sum(o["status"] == "open" for o in orders))
j[1].metric("In progress", sum(o["status"] == "in_progress" for o in orders))
j[2].metric("Completed", len(done))
j[3].metric("Avg. time to close", f"{sum(hours) / len(hours):.1f} h" if hours else "-")
red_orders = [o for o in orders if o["priority"] in ("critical", "high")]
st.caption(f"Telegram alerts delivered: {sum(o['alert_status'] == 'sent' for o in red_orders)} of {len(red_orders)} red tickets.")

st.subheader("Machines to watch")
top = scores.sort_values("risk", ascending=False).head(5).copy()
top["status"] = top["status"].map(STATUS_EMOJI)
top["why"] = top["reasons"].map(lambda xs: "; ".join(xs[:2]) or "-")
st.dataframe(top[["status", "machineID", "risk", "why"]], hide_index=True, width="stretch",
             column_config={"risk": st.column_config.ProgressColumn("Model risk (24h)", min_value=0, max_value=1, format="%.0f%%")})

st.subheader("How reliable are the predictions?")
mpath, epath = config.ARTIFACT_DIR / "metrics.json", config.ARTIFACT_DIR / "event_report.json"
if mpath.exists():
    t = json.loads(mpath.read_text(encoding="utf-8"))["test"]
    a = st.columns(3)
    a[0].metric("Precision", f"{t['precision']:.1%}")
    a[1].metric("Recall", f"{t['recall']:.1%}")
    a[2].metric("F1", f"{t['f1']:.1%}")
if epath.exists():
    e = json.loads(epath.read_text(encoding="utf-8"))
    b = st.columns(3)
    b[0].metric("Failures warned 12h+ ahead", f"{e['warned_at_least_12h_before']:.0%}")
    b[1].metric("Median warning time", f"{e['median_lead_time_hours']:.0f} h" if e.get("median_lead_time_hours") is not None else "-")
    b[2].metric("False alarms / machine / month", f"{e['false_alarms_per_machine_per_month']:.2f}")
    st.caption(f"Measured on {e['test_failures']} real failures in a held-out period. "
               "The dataset is simulated, so real-plant results will differ.")
st.caption("Cost savings are not shown: they depend on your plant's own downtime cost.")
