import streamlit as st

from src import auth, ui

st.set_page_config(page_title="AI Maintenance Engineer", page_icon="🛠️", layout="wide")
ui.apply_style()

user = auth.current_user()
if user is None:
    pg = st.navigation([st.Page(auth.login_page, title="Sign in", icon="🔐")])
else:
    pages = [st.Page(path, title=title, icon=icon, default=(i == 0))
             for i, (path, title, icon) in enumerate(auth.ROLES[user["role"]]["pages"])]
    pg = st.navigation(pages)
    with st.sidebar:
        info = auth.ROLES[user["role"]]
        st.markdown("### 🛠️ PlantOps AI")
        with st.container(border=True):
            st.markdown(f"{info['icon']} **{user['name']}**  \n"
                        f"<span style='color:#64748B;font-size:0.85rem'>{info['label']}</span>",
                        unsafe_allow_html=True)
        if st.button("Sign out", width="stretch"):
            auth.sign_out()
            st.rerun()
pg.run()
