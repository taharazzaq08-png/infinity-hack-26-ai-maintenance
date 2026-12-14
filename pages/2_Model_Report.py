import json

import pandas as pd
import streamlit as st

from src import config

from src import auth

auth.require_role("supervisor", "manager")

st.title("📊 Failure-prediction accuracy report")

path = config.ARTIFACT_DIR / "metrics.json"
if not path.exists():
    st.error("Run `python -m src.model.train` first.")
    st.stop()

m = json.loads(path.read_text(encoding="utf-8"))
t = m["test"]
st.caption(
    f"Predicts a failure within the next {m['horizon_hours']}h. Evaluated on a held-out "
    f"**future** period (after {m['split_times']['val_end'][:10]}), not shuffled data."
)
c = st.columns(4)
c[0].metric("Precision", f"{t['precision']:.1%}")
c[1].metric("Recall", f"{t['recall']:.1%}")
c[2].metric("F1", f"{t['f1']:.1%}")
c[3].metric("ROC-AUC", f"{t['roc_auc']:.3f}")

epath = config.ARTIFACT_DIR / "event_report.json"
if epath.exists():
    e = json.loads(epath.read_text(encoding="utf-8"))
    st.subheader("Early-warning reliability (event-level)")
    ec = st.columns(3)
    ec[0].metric("Warned 12h+ ahead", f"{e['warned_at_least_12h_before']:.0%}")
    ec[1].metric("Median lead time", f"{e['median_lead_time_hours']:.0f} h" if e.get("median_lead_time_hours") is not None else "-")
    ec[2].metric("False alarms / machine / mo", f"{e['false_alarms_per_machine_per_month']:.2f}")

cm = t["confusion_matrix"]
left, right = st.columns([1, 2])
with left:
    st.subheader("Confusion matrix")
    st.dataframe(
        pd.DataFrame(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            index=["Actually healthy", "Actually failing"],
            columns=["Predicted healthy", "Predicted failing"],
        ),
        width="stretch",
    )
with right:
    st.subheader("What drives predictions")
    fi = pd.DataFrame(m["feature_importance"], columns=["feature", "importance"]).set_index("feature")
    st.bar_chart(fi)
st.caption(f"🔴 threshold = {m['threshold_red']:.3f} (tuned for best F1 on validation data), "
           f"🟡 threshold = {m['threshold_yellow']:.3f}.")
