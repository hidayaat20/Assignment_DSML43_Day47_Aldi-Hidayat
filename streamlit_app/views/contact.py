"""Contact page: Clean minimalist 'Let's connect' layout with optional CV download."""

from __future__ import annotations

from html import escape

import streamlit as st

from content import CONTACT, PROFILE
from utils.loader import get_asset_path
from utils.styles import clean_html


def render() -> None:
    """Render the Contact page (100% English, privacy-safe)."""
    st.title(CONTACT["heading"])
    st.markdown('<div class="pastel-topbar-accent"></div>', unsafe_allow_html=True)

    contact_html = clean_html(
        f"""
        <div class="contact-card">
            <div class="status-badge">
                <span class="status-dot"></span>
                {escape(PROFILE["status_badge"])}
            </div>
            <div class="hero-headline" style="font-size: 2.05rem;">
                Let's build something <span class="hero-accent">impactful.</span>
            </div>
            <p class="hero-intro">{escape(CONTACT["intro"])}</p>
        </div>
        """
    )
    st.markdown(contact_html, unsafe_allow_html=True)

    cv_path = get_asset_path(CONTACT["optional_cv_filename"])
    has_cv = cv_path.is_file()

    if has_cv:
        c1, c2, c3, c4 = st.columns(4, gap="medium")
    else:
        c1, c2, c3 = st.columns(3, gap="medium")
        c4 = None

    with c1:
        st.link_button("✉️ Email", CONTACT["email"], type="primary", use_container_width=True)
    with c2:
        st.link_button("🔗 LinkedIn", CONTACT["linkedin_url"], use_container_width=True)
    with c3:
        st.link_button("💻 GitHub", CONTACT["github_url"], use_container_width=True)

    if has_cv and c4 is not None:
        with c4:
            st.download_button(
                label="📄 Download CV",
                data=cv_path.read_bytes(),
                file_name="Aldi_Hidayat_CV.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    st.write("")
    st.caption(
        f"Based in {PROFILE['location']} · Focus: {PROFILE['role']} · "
        f"Direct email: `{CONTACT['email_display']}`"
    )
    if not has_cv:
        st.caption(
            "Tip: Place `cv.pdf` inside `streamlit_app/assets/` to automatically enable the "
            "Download CV button."
        )

    st.markdown(
        f'<div class="portfolio-footer">{escape(CONTACT["footer"])}</div>',
        unsafe_allow_html=True,
    )
