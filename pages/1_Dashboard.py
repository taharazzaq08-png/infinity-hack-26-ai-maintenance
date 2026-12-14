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
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total fleet", len(scores))
c2.metric("🔴 At risk", int(counts.get("red", 0)))
c3.metric("🟡 Watch", int(counts.get("yellow", 0)))
c4.metric("🟢 Healthy", int(counts.get("green", 0)))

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
        width="stretch",
        column_config={"risk": st.column_config.ProgressColumn("Failure risk (24h)", min_value=0, max_value=1, format="%.0f%%")},
    )

st.subheader("Live fleet grid")
flt = st.radio("Filter", ["All", "Attention only (🔴/🟡)", "Healthy (🟢)"], horizontal=True, label_visibility="collapsed")
if flt.startswith("Attention"):
    grid_df = scores[scores["status"] != "green"]
elif flt.startswith("Healthy"):
    grid_df = scores[scores["status"] == "green"]
else:
    grid_df = scores

if grid_df.empty:
    st.info("No machines match this filter.")
else:
    PER_ROW = 10
    for start in range(0, len(grid_df), PER_ROW):
        cols = st.columns(PER_ROW)
        for col, (_, r) in zip(cols, grid_df.iloc[start:start + PER_ROW].iterrows()):
            st_cls = f"tile-{r['status']}"
            col.markdown(
                f"<div class='machine-tile {st_cls}'>"
                f"<div class='tile-id'>{STATUS_EMOJI[r['status']]} M{int(r['machineID'])}</div>"
                f"<div class='tile-risk'>{r['risk']:.0%} risk</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def _show_reading_result(res: dict, wf: dict | None) -> None:
    with st.container(border=True):
        st.markdown(f"### {STATUS_EMOJI[res['status']]} Machine {res['machineID']}: {res['status'].upper()} - model failure risk {res['risk']:.1%}")
        if res["status"] != "green" and res["risk"] < pred.meta["threshold_yellow"]:
            st.caption("Flagged by the live sensor check: this reading is far outside the machine's normal range.")
        for reason in res["reasons"] or ["No unusual signals."]:
            st.write("- " + reason)
        if wf is not None:
            show_workflow_result(wf)


st.divider()
st.subheader("Test & score live sensor readings")
tab_single, tab_csv = st.tabs(["🎛️ Score single reading", "📄 Batch CSV upload"])

with tab_single:
    mid = st.selectbox("Machine", pred.machine_ids())
    last = pred.last_reading(mid)
    with st.form(f"reading_{mid}"):
        cols = st.columns(4)
        vals = {s: cols[i].number_input(s.capitalize(), value=round(last[s], 2)) for i, s in enumerate(SENSORS)}
        errs = st.multiselect("Errors seen at this time (optional)", ERROR_IDS)
        persist = st.checkbox("Add to this machine's history", value=True)
        go = st.form_submit_button("Score reading", type="primary")

    if go:
        res = pred.score_reading(mid, vals, errors=errs or None, persist=persist)
        wf = None
        if res["status"] in ("red", "yellow"):
            with st.spinner("Raising work order..."):
                wf = automation.handle_status(mid, res["status"], res["risk"], res["reasons"], get_search())
        if persist:
            st.session_state["reading_flash"] = (res, wf)
            st.rerun()
        _show_reading_result(res, wf)
    elif "reading_flash" in st.session_state:
        res, wf = st.session_state.pop("reading_flash")
        _show_reading_result(res, wf)

with tab_csv:
    st.caption("Columns: `machineID`, `volt`, `rotate`, `pressure`, `vibration` (optional: `datetime`, `errors` e.g. `error1;error3`)")
    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None and st.button("Score uploaded CSV", type="primary"):
        try:
            out = pred.score_rows(pd.read_csv(up))
            results = [automation.handle_status(int(r["machineID"]), r["status"], float(r["risk"]),
                                                [x for x in str(r["reasons"]).split("; ") if x], get_search())
                       for _, r in out.iterrows() if r["status"] in ("red", "yellow")]
            out["status"] = out["status"].map(STATUS_EMOJI)
            st.session_state["csv_flash"] = (out, results)
            st.rerun()
        except (KeyError, ValueError) as e:
            st.error(f"Could not score the file: {e}")

    if "csv_flash" in st.session_state:
        out, results = st.session_state.pop("csv_flash")
        st.dataframe(out, hide_index=True, width="stretch")
        if results:
            new_n = sum(r["created"] for r in results)
            red_n = sum(r["order"]["priority"] in ("critical", "high") for r in results)
            sent = sum(r["alert"] == "sent" for r in results)
            st.info(f"{red_n} red, {len(results) - red_n} yellow machine(s): {new_n} new work order(s), {sent} Telegram alert(s) sent.")
            for r in results:
                if r["alert"] in ("failed", "not_configured"):
                    st.warning(f"Telegram alert not sent: {r['error']}")
                    break
