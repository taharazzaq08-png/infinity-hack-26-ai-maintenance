"""Shared Streamlit helpers (cached model + data)."""
import streamlit as st

from src.model.predict import Predictor


@st.cache_resource(show_spinner="Loading model and data...")
def get_predictor() -> Predictor:
    return Predictor()


@st.cache_resource(show_spinner="Reading the manuals...")
def get_search():
    """Manual search index, or None if no manual is available."""
    from src.rag.search import ManualSearch
    try:
        return ManualSearch()
    except FileNotFoundError:
        return None


def show_workflow_result(r: dict) -> None:
    """Render the outcome of automation.handle_status() in the UI."""
    from src.actions import work_order as wo
    if r is None:
        return
    oid = wo.display_id(r["order"]["id"])
    who = r["order"]["technician"]
    st.success(f"🧾 {oid} " + ("created" if r["created"] else "already open") + f" and assigned to {who}.")
    if r["alert"] == "sent":
        st.success("📲 Telegram alert sent to the supervisor.")
    elif r["alert"] == "skipped":
        st.caption("Watch-level machine: ticket raised, no alert sent.")
    else:
        st.warning(f"Telegram alert not sent: {r['error']}")
