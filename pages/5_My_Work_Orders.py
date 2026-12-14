import streamlit as st

from src import auth
from src.actions import work_order as wo

user = auth.require_role("technician")
st.title("🧾 My work orders")
st.caption(f"Jobs assigned to **{user['name']}**. Update the status as you work.")

PRIORITY_ICON = {"critical": "🟥 Critical", "high": "🟧 High", "medium": "🟨 Medium"}
mine = [o for o in wo.list_orders() if o["technician"] == user["name"]]
active = [o for o in mine if o["status"] in wo.ACTIVE]
done = [o for o in mine if o["status"] == "done"]

c1, c2 = st.columns(2)
c1.metric("Open jobs", len(active))
c2.metric("Completed", len(done))

if not mine:
    st.info("No jobs assigned to you yet. When a machine turns red, a job appears here.")


def show(o, expanded=False):
    with st.expander(f"{wo.display_id(o['id'])} - Machine {o['machine_id']} - "
                     f"{PRIORITY_ICON.get(o['priority'], o['priority'])} - {o['status'].replace('_', ' ')}",
                     expanded=expanded):
        st.markdown(f"**Problem:** {o['problem']}")
        st.markdown("**Repair steps (from the manual):**")
        st.markdown(o["steps"])
        stat = st.selectbox("Status", wo.STATUSES, index=wo.STATUSES.index(o["status"]),
                            format_func=lambda s: s.replace("_", " "), key=f"s{o['id']}")
        if st.button("Update status", key=f"b{o['id']}"):
            wo.update_order(o["id"], status=stat)  # technicians can change status only, not assignment
            st.rerun()


if active:
    st.subheader("To do")
    for i, o in enumerate(active):
        show(o, expanded=(i == 0))
if done:
    st.subheader("Completed")
    for o in done:
        show(o)
