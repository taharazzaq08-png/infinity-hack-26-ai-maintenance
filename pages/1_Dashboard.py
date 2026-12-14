import pandas as pd
import streamlit as st

from src.actions import automation
from src.config import ERROR_IDS, SENSORS, STATUS_EMOJI
from src.ui import get_predictor, get_search, show_workflow_result

from src import auth

auth.require_role("supervisor")

st.title("🛠️ Machine health dashboard")

try:
    pred = get_predictor()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

scores = pred.score_latest()
counts = scores["status"].value_counts()
c1, c2, c3 = st.columns(3)
c1.metric("🔴 At risk", int(counts.get("red", 0)))
c2.metric("🟡 Watch", int(counts.get("yellow", 0)))
c3.metric("🟢 Healthy", int(counts.get("green", 0)))

st.subheader("Fleet")
PER_ROW = 10
for start in range(0, len(scores), PER_ROW):
    cols = st.columns(PER_ROW)
    for col, (_, r) in zip(cols, scores.iloc[start:start + PER_ROW].iterrows()):
        col.markdown(f"{STATUS_EMOJI[r['status']]} **M{int(r['machineID'])}**  \n`{r['risk']:.0%}`")

st.subheader("Machines needing attention")
attention = scores[scores["status"] != "green"].copy()
if attention.empty:
    st.success("All machines look healthy.")
else:
    attention["status"] = attention["status"].map(STATUS_EMOJI)
    attention["reasons"] = attention["reasons"].map(lambda xs: "; ".join(xs[:3]))
    st.dataframe(
        attention.sort_values("risk", ascending=False)[["status", "machineID", "risk", "reasons"]],
        hide_index=True,
        column_config={"risk": st.column_config.ProgressColumn("Failure risk (24h)", min_value=0, max_value=1, format="%.0f%%")},
    )

st.divider()
st.subheader("Score a new sensor reading")
mid = st.selectbox("Machine", pred.machine_ids())
last = pred.last_reading(mid)
with st.form(f"reading_{mid}"):
    cols = st.columns(4)
    vals = {s: cols[i].number_input(s.capitalize(), value=round(last[s], 2)) for i, s in enumerate(SENSORS)}
    errs = st.multiselect("Errors seen at this time (optional)", ERROR_IDS)
    persist = st.checkbox("Add to this machine's history", value=True)
    go = st.form_submit_button("Score reading")
if go:
    res = pred.score_reading(mid, vals, errors=errs or None, persist=persist)
    st.session_state["last_reading_result"] = res  # lets the Work Orders page offer to raise a ticket
    st.markdown(f"### {STATUS_EMOJI[res['status']]} Machine {mid}: {res['status'].upper()} - model failure risk {res['risk']:.1%}")
    if res["status"] != "green" and res["risk"] < 0.05:
        st.caption("Flagged by the live sensor check: this reading is far outside the machine's normal range.")
    for reason in res["reasons"] or ["No unusual signals."]:
        st.write("- " + reason)
    if res["status"] in ("red", "yellow"):
        with st.spinner("Raising work order..."):
            show_workflow_result(automation.handle_status(
                mid, res["status"], res["risk"], res["reasons"], get_search()))

st.subheader("Score a CSV of new readings")
st.caption("Columns: machineID, volt, rotate, pressure, vibration  (optional: datetime, errors e.g. `error1;error3`)")
up = st.file_uploader("Upload CSV", type="csv")
if up is not None:
    try:
        out = pred.score_rows(pd.read_csv(up))
        results = [automation.handle_status(int(r["machineID"]), r["status"], float(r["risk"]),
                                            [x for x in str(r["reasons"]).split("; ") if x], get_search())
                   for _, r in out.iterrows() if r["status"] == "red"]
        out["status"] = out["status"].map(STATUS_EMOJI)
        st.dataframe(out, hide_index=True)
        if results:
            new_n = sum(r["created"] for r in results)
            sent = sum(r["alert"] == "sent" for r in results)
            st.info(f"{len(results)} red machine(s): {new_n} new work order(s), {sent} Telegram alert(s) sent.")
            for r in results:
                if r["alert"] not in ("sent", "skipped"):
                    st.warning(f"Telegram alert not sent: {r['error']}")
                    break
    except (KeyError, ValueError) as e:
        st.error(f"Could not score the file: {e}")
