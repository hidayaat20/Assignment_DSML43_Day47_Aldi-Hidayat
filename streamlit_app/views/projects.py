"""Projects page: Single flagship MLOps showcase with sub-page routing to Predict & Analytics."""

from __future__ import annotations

from html import escape

import streamlit as st

from content import CONTACT, FEATURED_PROJECTS
from utils.loader import get_asset_path, load_model_metadata
from utils.styles import render_skill_pills_html
from views import analytics, predict


def _render_back_bar(subview_label: str) -> None:
    col_back, col_crumb = st.columns([0.9, 3.1], gap="medium")
    with col_back:
        if st.button("← Back to Projects", use_container_width=True):
            st.session_state["project_subview"] = None
            st.rerun()
    with col_crumb:
        st.caption(f"Projects  /  End-to-End MLOps House Price Prediction  /  **{subview_label}**")
    st.markdown('<div class="pastel-topbar-accent"></div>', unsafe_allow_html=True)


def render() -> None:
    """Render Projects overview or the selected interactive sub-page."""
    subview = st.session_state.get("project_subview")

    if subview == "predict":
        _render_back_bar("Model Prediction")
        predict.render()
        return

    if subview == "analytics":
        _render_back_bar("Data & Model Analytics")
        analytics.render()
        return

    # Main Projects Showcase View
    st.title("Projects")
    st.write(
        "Featured production-grade engineering work combining modular machine learning, "
        "observability, containerization, and interactive web deployment."
    )
    st.markdown('<div class="pastel-topbar-accent"></div>', unsafe_allow_html=True)

    meta = load_model_metadata()
    metrics = meta.get("metrics", {})

    for project in FEATURED_PROJECTS:
        with st.container(border=True):
            st.markdown(
                f'<div class="card-eyebrow">{escape(project["eyebrow"])}</div>',
                unsafe_allow_html=True,
            )
            st.subheader(project["title"])
            st.caption(project["subtitle"])

            # Clean project architecture visualization (st.image)
            img_path = get_asset_path(project["image"])
            if img_path.is_file():
                st.image(
                    str(img_path),
                    caption=project["image_caption"],
                    use_container_width=True,
                )

            # Summary & highlights (st.write — required by rubric)
            st.write(project["description"])

            # Key Production Metrics row
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Best Model", "Gradient Boosting")
            m2.metric("Validation RMSE", f"${metrics.get('rmse', 25362.06):,.2f}")
            m3.metric("Validation MAE", f"${metrics.get('mae', 16536.51):,.2f}")
            m4.metric("Validation R²", f"{metrics.get('r2', 0.9161):.4f}")

            st.markdown("**Architecture Highlights**")
            for item in project["highlights"]:
                st.write(f"- {item}")

            st.markdown(
                render_skill_pills_html(project["tech_stack"], tone="mixed"),
                unsafe_allow_html=True,
            )

            st.write("")

            # Interactive sub-page triggers (st.button) + external links
            if project.get("has_interactive_tools"):
                b1, b2, b3, b4 = st.columns([1.25, 1.35, 1.0, 1.15], gap="small")
                with b1:
                    if st.button(
                        "Open Model Prediction",
                        key=f"open_predict_{project['id']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        st.session_state["project_subview"] = "predict"
                        st.rerun()
                with b2:
                    if st.button(
                        "Open Data & Model Analytics",
                        key=f"open_analytics_{project['id']}",
                        use_container_width=True,
                    ):
                        st.session_state["project_subview"] = "analytics"
                        st.rerun()
                with b3:
                    st.link_button(
                        "GitHub Repo",
                        project["repo_url"],
                        use_container_width=True,
                    )
                with b4:
                    if project.get("demo_video_url"):
                        st.link_button(
                            "Watch Demo Video",
                            project["demo_video_url"],
                            use_container_width=True,
                        )
            else:
                b1, b2 = st.columns([1.0, 1.0])
                with b1:
                    st.link_button("GitHub Repo", project["repo_url"], use_container_width=True)
                if project.get("demo_video_url"):
                    with b2:
                        st.link_button(
                            "Watch Demo Video",
                            project["demo_video_url"],
                            use_container_width=True,
                        )

    st.markdown(
        f'<div class="portfolio-footer">{escape(CONTACT["footer"])}</div>',
        unsafe_allow_html=True,
    )
