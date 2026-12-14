"""Demo role-based access: technician / supervisor / plant manager.

This is DEMO-LEVEL access control (one-click sign-in, no passwords) so judges are never locked
out. Each role gets its own menu, and every page also checks the role server-side, so a role
cannot open another role's page. A real deployment would use company sign-in (SSO).
"""
import streamlit as st

from src.actions import work_order as wo

ROLES = {
    "technician": {
        "label": "Floor technician", "icon": "🔧",
        "need": "Ask the problem in Urdu / Roman Urdu, get clear repair steps, and work through "
                "the jobs assigned to you.",
        "pages": [("pages/3_Ask_Engineer.py", "Ask the Engineer", "💬"),
                  ("pages/5_My_Work_Orders.py", "My Work Orders", "🧾")],
    },
    "supervisor": {
        "label": "Maintenance supervisor", "icon": "🧑‍💼",
        "need": "See which machine is at risk, get alerts, score new readings and assign work orders.",
        "pages": [("pages/1_Dashboard.py", "Machine Health", "🛠️"),
                  ("pages/4_Work_Orders.py", "Work Orders & Alerts", "🧾"),
                  ("pages/3_Ask_Engineer.py", "Ask the Engineer", "💬")],
    },
    "manager": {
        "label": "Plant manager", "icon": "📈",
        "need": "Less downtime, lower cost, and knowledge that stays in the company: "
                "a read-only summary of fleet health, jobs and prediction accuracy.",
        "pages": [("pages/0_Overview.py", "Plant Overview", "📈"),
                  ("pages/2_Model_Report.py", "Prediction Accuracy", "📊")],
    },
}


def can_access(role: str | None, page_path: str) -> bool:
    return bool(role in ROLES and any(p == page_path for p, _, _ in ROLES[role]["pages"]))


def current_user() -> dict | None:
    return st.session_state.get("auth")


def sign_in(role: str, name: str | None = None) -> None:
    st.session_state["auth"] = {"role": role, "name": name or ROLES[role]["label"]}


def sign_out() -> None:
    st.session_state.pop("auth", None)


def require_role(*roles: str) -> dict:
    """Call at the top of a page. Stops the page unless the signed-in role is allowed."""
    user = current_user()
    if user is None or user["role"] not in roles:
        st.error("🔒 You don't have access to this page with your current role. "
                 "Sign out and choose a different role.")
        st.stop()
    return user


def login_page() -> None:
    st.markdown(
        '<div class="hero-box">'
        '<h1>🛠️ AI Maintenance Engineer</h1>'
        '<p>Predict machine failures 24h ahead, guide technicians in Urdu / Roman Urdu / English '
        'by voice or text, and automate work orders &amp; alerts.</p>'
        '<div class="hero-pills">'
        '<span class="hero-pill">⚡ 24h Failure Prediction</span>'
        '<span class="hero-pill">🎙️ Urdu Voice + Manual Citations</span>'
        '<span class="hero-pill">🧾 Auto Work Orders &amp; Telegram</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.subheader("Choose your role to enter")
    names = wo.technicians()
    cols = st.columns(3)
    for col, (role, info) in zip(cols, ROLES.items()):
        with col:
            with st.container(border=True):
                st.markdown(f"### {info['icon']} {info['label']}")
                st.write(info["need"])
                name = None
                if role == "technician":
                    name = st.selectbox("Who are you?", names, key="login_tech")
                if st.button(f"Enter as {info['label']}", key=f"enter_{role}", type="primary", width="stretch"):
                    sign_in(role, name)
                    st.rerun()
    st.caption("Demo access: one click, no password. A real deployment would use company sign-in (SSO).")
