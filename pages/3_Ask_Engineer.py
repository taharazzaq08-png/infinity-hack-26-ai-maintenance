import hashlib
from pathlib import Path

import streamlit as st

from src import auth, config
from src.agent.manual_qa import answer_question
from src.rag import ingest
from src.rag.search import ref
from src.ui import get_history, get_search
from src.voice import configured as voice_configured
from src.voice import transcribe_audio

auth.require_role("technician", "supervisor")

st.title("💬 Ask the AI maintenance engineer")
st.caption("Ask by text or voice in English, Roman Urdu, or Urdu. Uses the machine manuals and past repair history.")

EXAMPLES = [
    "Motor is overheating under load, what should I check?",
    "motor bohat garam ho rahi hai aur awaaz aa rahi hai",
    "Machine 4 has error2, what happened before?",
    "Motor does not start",
]


search = get_search()
history = get_history()
mids = history.machine_ids()

with st.sidebar:
    machine_opts = [None] + mids
    selected_mid = st.selectbox(
        "Machine context (optional)",
        machine_opts,
        format_func=lambda m: "Auto-detect from message" if m is None else f"Machine {m}",
    )
    st.subheader("Manuals loaded")
    if search is not None:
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
        if st.button(ex, key=ex, width="stretch"):
            st.session_state["pending"] = ex
    if st.session_state.get("qa_msgs") and st.button("Clear chat", width="stretch"):
        st.session_state["qa_msgs"] = []
        st.rerun()

if search is None:
    st.error("No manual found. Put a text-based PDF in the manuals/ folder or upload one in the sidebar.")
    st.stop()


LANG_LABEL = {"roman_urdu": "Roman Urdu", "urdu": "Urdu"}


def show_assistant(m: dict):
    if m.get("language") in LANG_LABEL:
        st.caption(f"Detected: {LANG_LABEL[m['language']]}")
    st.markdown(m["answer"])
    for w in m.get("warnings", []):
        st.warning(w)
    if m.get("history_records"):
        with st.expander(f"Repair history ({len(m['history_records'])} records)"):
            for rec in m["history_records"]:
                st.write("• " + rec)
    if m.get("sources"):
        with st.expander(f"Sources ({len(m['sources'])} manual excerpts)"):
            st.caption(f"Searched for: _{m['search_query']}_")
            for s in m["sources"]:
                st.markdown(f"**{ref(s)}** - {s['source']}")
                st.text(s["text"][:500])


msgs = st.session_state.setdefault("qa_msgs", [])
if not msgs:
    with st.container(border=True):
        st.markdown("**Quick start — pick a sample question or ask by text / voice below:**")
        qcols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if qcols[i % 2].button(ex, key=f"welcome_{i}", width="stretch"):
                st.session_state["pending"] = ex
                st.rerun()
for m in msgs:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            show_assistant(m)

voice_question = None
if voice_configured():
    audio = st.audio_input("🎙️ Voice question (Urdu / Roman Urdu / English)")
    if audio is not None:
        raw = audio.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        if st.session_state.get("last_audio_hash") != digest:
            st.session_state["last_audio_hash"] = digest
            try:
                with st.spinner("Transcribing voice..."):
                    voice_question = transcribe_audio(raw, filename=audio.name or "voice.wav")
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
else:
    st.caption("🎙️ Voice input requires `GROQ_API_KEY` in `.env` (text chat works normally).")

text_question = st.chat_input("e.g. motor is overheating under load") or st.session_state.pop("pending", None)
question = text_question or voice_question
if question:
    display_q = f"🎙️ {voice_question}" if voice_question and not text_question else question
    with st.chat_message("user"):
        st.markdown(display_q)
    with st.chat_message("assistant"):
        with st.spinner("Searching manuals and repair history..."):
            res = answer_question(question, search, history=history, machine_id=selected_mid)
        show_assistant(res)
    msgs.append({"role": "user", "content": display_q})
    msgs.append({"role": "assistant", **res})
