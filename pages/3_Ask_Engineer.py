from pathlib import Path

import streamlit as st

from src import config
from src.agent.manual_qa import answer_question
from src.rag import ingest
from src.rag.search import ManualSearch, ref

st.set_page_config(page_title="Ask the Engineer", page_icon="💬", layout="wide")
st.title("💬 Ask the AI maintenance engineer")
st.caption("Describe the problem in English or Roman Urdu. Answers come only from the manuals, with page references.")

EXAMPLES = [
    "Motor is overheating under load, what should I check?",
    "motor bohat garam ho rahi hai aur awaaz aa rahi hai",
    "Motor does not start",
]


@st.cache_resource(show_spinner="Reading the manuals...")
def get_search() -> ManualSearch:
    return ManualSearch()


try:
    search = get_search()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.subheader("Manuals loaded")
    for name in sorted({c["source"] for c in search.chunks}):
        st.write("• " + name)
    up = st.file_uploader("Add another manual (PDF)", type="pdf")
    if up is not None and st.button("Add to library"):
        config.MANUALS_DIR.mkdir(parents=True, exist_ok=True)
        (config.MANUALS_DIR / Path(up.name).name).write_bytes(up.getbuffer())
        ingest.ingest_all()
        get_search.clear()
        st.rerun()
    st.subheader("Try these")
    for ex in EXAMPLES:
        if st.button(ex, key=ex):
            st.session_state["pending"] = ex


LANG_LABEL = {"roman_urdu": "Roman Urdu", "urdu": "Urdu"}


def show_assistant(m: dict):
    if m.get("language") in LANG_LABEL:
        st.caption(f"Detected: {LANG_LABEL[m['language']]}")
    st.markdown(m["answer"])
    for w in m.get("warnings", []):
        st.warning(w)
    if m.get("sources"):
        with st.expander(f"Sources ({len(m['sources'])} manual excerpts)"):
            st.caption(f"Searched for: _{m['search_query']}_")
            for s in m["sources"]:
                st.markdown(f"**{ref(s)}** - {s['source']}")
                st.text(s["text"][:500])


msgs = st.session_state.setdefault("qa_msgs", [])
for m in msgs:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            show_assistant(m)

question = st.chat_input("e.g. motor is overheating under load") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the manual..."):
            res = answer_question(question, search)
        show_assistant(res)
    msgs.append({"role": "user", "content": question})
    msgs.append({"role": "assistant", **res})
