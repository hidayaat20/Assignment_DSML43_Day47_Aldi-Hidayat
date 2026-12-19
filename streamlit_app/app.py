"""Main entry point for the GTA VI Pastel light-mode Streamlit portfolio application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure streamlit_app/ is importable regardless of launch directory (local or Cloud)
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from content import APP_TITLE, CONTACT, PROFILE
from utils.loader import load_model_metadata
from utils.styles import inject_pastel_styles
from views import about, contact, projects

NAV_PAGES = ["About", "Projects", "Contact"]
NAV_LABELS = {
    "About": "✨ About",
    "Projects": "🚀 Projects",
    "Contact": "✉️ Contact",
}


def navigate_to(page_key: str, subview: str | None = None) -> None:
    """Programmatically navigate to a main page (and optional project subview)."""
    if page_key in NAV_PAGES:
        st.session_state["_pending_page"] = page_key
        st.session_state["project_subview"] = subview
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="✨",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_pastel_styles()

    # Handle programmatic navigation before sidebar widget binds to session_state
    if "_pending_page" in st.session_state:
        target_page = st.session_state.pop("_pending_page")
        st.session_state["active_page"] = target_page
        st.session_state["_last_nav_page"] = target_page

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "About"
    if "_last_nav_page" not in st.session_state:
        st.session_state["_last_nav_page"] = st.session_state["active_page"]
    if "project_subview" not in st.session_state:
        st.session_state["project_subview"] = None

    # Clean 3-Page Responsive Sidebar Navigation
    with st.sidebar:
        st.markdown(f"### {PROFILE['name']}")
        st.caption(f"{PROFILE['role']} · {PROFILE['location']}")
        st.markdown('<div class="pastel-topbar-accent"></div>', unsafe_allow_html=True)

        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            format_func=lambda k: NAV_LABELS[k],
            key="active_page",
        )

        # Auto-reset project sub-page whenever the user switches pages via sidebar
        if selected_page != st.session_state.get("_last_nav_page"):
            st.session_state["project_subview"] = None
            st.session_state["_last_nav_page"] = selected_page

        st.divider()
        meta = load_model_metadata()
        metrics = meta.get("metrics", {})
        st.markdown("**Production Model Snapshot**")
        st.caption(
            f"Algorithm: `{meta.get('best_model_name', 'gradient_boosting')}`\n\n"
            f"Validation RMSE: `${metrics.get('rmse', 25362.06):,.2f}`\n\n"
            f"Validation R²: `{metrics.get('r2', 0.9161):.4f}`"
        )
        st.divider()
        st.caption(CONTACT["footer"])

    active_page = st.session_state["active_page"]

    if active_page == "About":
        about.render(navigate_to=navigate_to)
    elif active_page == "Projects":
        projects.render()
    elif active_page == "Contact":
        contact.render()


if __name__ == "__main__":
    main()
