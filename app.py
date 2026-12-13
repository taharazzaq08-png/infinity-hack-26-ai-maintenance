import streamlit as st

from src import config

st.set_page_config(page_title="AI Maintenance Engineer", page_icon="🛠️", layout="wide")
st.title("🛠️ AI Maintenance Engineer")
st.caption("Predict failures · guide technicians in English / Roman Urdu · automate paperwork")

st.markdown(
    """
**Pages (left sidebar)**
- **Dashboard** - every machine as 🟢 / 🟡 / 🔴, reasons for the risk, and a form to score a *new* sensor reading
- **Model Report** - precision, recall, F1 and confusion matrix on a held-out future period
"""
)

if not (config.ARTIFACT_DIR / "model.json").exists():
    st.warning("Model not trained yet. Run `python -m src.model.train` first (see README).")
