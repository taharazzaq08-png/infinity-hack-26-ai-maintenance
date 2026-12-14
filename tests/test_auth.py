"""Role access tests: mapping, page guard, and sign-in/out (no model or network needed)."""
from streamlit.testing.v1 import AppTest

from src import auth


def test_each_role_only_reaches_its_own_pages():
    assert auth.can_access("supervisor", "pages/1_Dashboard.py")
    assert auth.can_access("supervisor", "pages/4_Work_Orders.py")
    assert not auth.can_access("technician", "pages/1_Dashboard.py")
    assert not auth.can_access("technician", "pages/4_Work_Orders.py")
    assert auth.can_access("technician", "pages/5_My_Work_Orders.py")
    assert not auth.can_access("supervisor", "pages/5_My_Work_Orders.py")
    assert auth.can_access("manager", "pages/0_Overview.py")
    assert not auth.can_access("manager", "pages/1_Dashboard.py")  # manager is read-only
    assert not auth.can_access(None, "pages/1_Dashboard.py")
    assert not auth.can_access("hacker", "pages/1_Dashboard.py")


def test_every_role_page_has_a_matching_guard_and_file():
    import pathlib
    for role, info in auth.ROLES.items():
        for path, _, _ in info["pages"]:
            src = pathlib.Path(path).read_text(encoding="utf-8")
            assert "auth.require_role" in src, f"{path} has no guard"
            assert f'"{role}"' in src.split("require_role(")[1].split(")")[0], f"{role} not allowed in {path}"


def _page():
    from src import auth as a
    a.require_role("supervisor")
    import streamlit as st
    st.write("SECRET SUPERVISOR CONTENT")


def test_guard_blocks_signed_out_and_wrong_role():
    at = AppTest.from_function(_page).run()
    assert at.error and not any("SECRET" in m.value for m in at.markdown)
    at.session_state["auth"] = {"role": "technician", "name": "Technician 1"}
    at.run()
    assert at.error and not any("SECRET" in m.value for m in at.markdown)


def test_guard_allows_the_right_role():
    at = AppTest.from_function(_page)
    at.session_state["auth"] = {"role": "supervisor", "name": "x"}
    at.run()
    assert not at.error and any("SECRET" in m.value for m in at.markdown)
