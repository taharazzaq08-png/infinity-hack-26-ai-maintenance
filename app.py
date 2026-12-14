import streamlit as st

from src import auth

st.set_page_config(page_title="AI Maintenance Engineer", page_icon="🛠️", layout="wide")

user = auth.current_user()
if user is None:
    pg = st.navigation([st.Page(auth.login_page, title="Sign in", icon="🔐")])
else:
    pages = [st.Page(path, title=title, icon=icon, default=(i == 0))
             for i, (path, title, icon) in enumerate(auth.ROLES[user["role"]]["pages"])]
    pg = st.navigation(pages)
    with st.sidebar:
        info = auth.ROLES[user["role"]]
        st.markdown(f"{info['icon']} **{user['name']}**  \n{info['label']}")
        if st.button("Sign out"):
            auth.sign_out()
            st.rerun()
pg.run()
