import streamlit as st

from src import auth
from src.actions import work_order as wo
from src.ui import mark_machine_repaired

user = auth.require_role("technician")
st.title("🧾 My work orders")
st.caption(f"Jobs assigned to **{user['name']}**. Update the status as you work — marking a job **done** "
           "logs maintenance and resets the machine's live health.")
if "tech_flash" in st.session_state:
    st.success(st.session_state.pop("tech_flash"))

PRIORITY_ICON = {"critical": "🟥 Critical", "high": "🟧 High", "medium": "🟨 Medium"}
mine = [o for o in wo.list_orders() if o["technician"] == user["name"]]
todo = [o for o in mine if o["status"] == "open"]
in_prog = [o for o in mine if o["status"] == "in_progress"]
active = [o for o in mine if o["status"] in wo.ACTIVE]
done = [o for o in mine if o["status"] == "done"]

c1, c2, c3 = st.columns(3)
c1.metric("Open", len(todo))
c2.metric("In progress", len(in_prog))
c3.metric("Completed", len(done))

if not mine:
    st.info("No jobs assigned to you yet. When a machine turns red, a job appears here.")


def show(o, expanded=False):
    with st.expander(f"{wo.display_id(o['id'])} - Machine {o['machine_id']} - "
                     f"{PRIORITY_ICON.get(o['priority'], o['priority'])} - {o['status'].replace('_', ' ')}",
                     expanded=expanded):
        st.markdown(f"**Problem:** {o['problem']}")
        st.markdown("**Repair steps (from the manual):**")
        st.markdown(o["steps"])
        col_s, col_b = st.columns([3, 1])
        stat = col_s.selectbox("Status", wo.STATUSES, index=wo.STATUSES.index(o["status"]),
                               format_func=lambda s: s.replace("_", " "), key=f"s{o['id']}")
        col_b.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if col_b.button("Update status", key=f"b{o['id']}", type="primary", width="stretch"):
            wo.update_order(o["id"], status=stat)  # technicians can change status only, not assignment
            if stat == "done" and o["status"] != "done":
                mark_machine_repaired(o["machine_id"])
                st.session_state["tech_flash"] = (
                    f"{wo.display_id(o['id'])} marked done — Machine {o['machine_id']} "
                    "maintenance logged and health reset to 🟢."
                )
            st.rerun()


if active:
    st.subheader("To do")
    for i, o in enumerate(active):
        show(o, expanded=(i == 0))
if done:
    st.subheader("Completed")
    for o in done:
        show(o)
