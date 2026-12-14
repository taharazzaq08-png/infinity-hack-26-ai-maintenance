"""Shared Streamlit helpers (cached model + data + subtle styling)."""
import streamlit as st

from src.model.predict import Predictor

_CSS = """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.hero-box {
    background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
    color: #F8FAFC;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}
.hero-box h1 { margin: 0 0 0.35rem 0; font-size: 1.9rem; color: #FFFFFF; }
.hero-box p { margin: 0; color: #CBD5E1; font-size: 0.98rem; }
.hero-pills { margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.5rem; }
.hero-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 999px;
    padding: 0.22rem 0.75rem;
    font-size: 0.82rem;
    color: #F1F5F9;
}
.machine-tile {
    border-radius: 10px;
    padding: 0.45rem 0.55rem;
    margin-bottom: 0.4rem;
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
    font-size: 0.84rem;
    line-height: 1.25;
}
.tile-red { border-left: 4px solid #DC2626; background: #FEF2F2; }
.tile-yellow { border-left: 4px solid #D97706; background: #FFFBEB; }
.tile-green { border-left: 4px solid #16A34A; background: #F0FDF4; }
.tile-id { font-weight: 700; color: #0F172A; }
.tile-risk { color: #475569; font-family: monospace; font-size: 0.8rem; }
</style>
"""


def apply_style() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model and data...")
def get_predictor() -> Predictor:
    return Predictor()


def mark_machine_repaired(machine_id: int) -> None:
    """Update the cached Predictor when a work order is marked done."""
    try:
        get_predictor().mark_repaired(machine_id)
    except (FileNotFoundError, ValueError):
        pass


@st.cache_resource(show_spinner="Reading the manuals...")
def get_search():
    """Manual search index, or None if no manual is available."""
    from src.rag.search import ManualSearch
    try:
        return ManualSearch()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner="Loading repair history...")
def get_history():
    """Repair-history search over past errors, maintenance, failures, and work orders."""
    from src.history.search import HistorySearch
    return HistorySearch()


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
