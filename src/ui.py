"""Shared Streamlit helpers (cached model + data)."""
import streamlit as st

from src.model.predict import Predictor


@st.cache_resource(show_spinner="Loading model and data...")
def get_predictor() -> Predictor:
    return Predictor()
