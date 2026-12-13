import json

import pandas as pd
import streamlit as st

from src import config

st.set_page_config(page_title="Model Report", page_icon="📊", layout="wide")
st.title("📊 Failure-prediction accuracy report")

path = config.ARTIFACT_DIR / "metrics.json"
if not path.exists():
    st.error("Run `python -m src.model.train` first.")
    st.stop()

m = json.loads(path.read_text())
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

cm = t["confusion_matrix"]
st.subheader("Confusion matrix (test period)")
st.dataframe(pd.DataFrame(
    [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
    index=["Actually healthy", "Actually failing"],
    columns=["Predicted healthy", "Predicted failing"]))

st.subheader("What drives predictions")
fi = pd.DataFrame(m["feature_importance"], columns=["feature", "importance"]).set_index("feature")
st.bar_chart(fi)
st.caption(f"🔴 threshold = {m['threshold_red']:.3f} (tuned for best F1 on validation data), "
           f"🟡 threshold = {m['threshold_yellow']:.3f}.")
