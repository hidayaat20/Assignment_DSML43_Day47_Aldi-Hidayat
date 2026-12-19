"""About page (default view): Portfolio header, Hero, Education & Bootcamps, and Technical Skills."""

from __future__ import annotations

from html import escape
from typing import Callable

import streamlit as st

from content import (
    APP_INTRO,
    APP_TITLE,
    CONTACT,
    EDUCATION_CARDS,
    PROFILE,
    SKILL_GROUPS,
)
from utils.loader import get_asset_path
from utils.styles import clean_html, render_skill_pills_html


def _render_hero_content() -> str:
    return clean_html(
        f"""
        <div class="hero-card">
            <div class="status-badge">
                <span class="status-dot"></span>
                {escape(PROFILE["status_badge"])}
            </div>
            <div class="hero-headline">
                {escape(PROFILE["headline_prefix"])}<br/>
                <span class="hero-accent">{escape(PROFILE["headline_accent"])}</span>
            </div>
            <p class="hero-intro">{escape(PROFILE["intro"])}</p>
        </div>
        """
    )


def render(navigate_to: Callable[[str], None]) -> None:
    """Render the default About page using both st.text and st.markdown."""
    # Exact required title & short portfolio description at the top
    st.title(APP_TITLE)
    st.markdown(APP_INTRO)
    st.markdown('<div class="pastel-topbar-accent"></div>', unsafe_allow_html=True)

    # Optional profile photo: only shown if `streamlit_app/assets/profile.jpg` exists
    photo_path = get_asset_path(PROFILE["optional_photo_filename"])
    if photo_path.is_file():
        col_hero, col_photo = st.columns([2.2, 1.0], gap="large")
        with col_hero:
            st.markdown(_render_hero_content(), unsafe_allow_html=True)
        with col_photo:
            st.image(str(photo_path), use_container_width=True)
    else:
        st.markdown(_render_hero_content(), unsafe_allow_html=True)

    # Combine st.text (rubric requirement) with clean CTA button
    col_cta, col_meta = st.columns([1.0, 2.4], gap="medium")
    with col_cta:
        if st.button("Explore Project →", type="primary", use_container_width=True):
            navigate_to("Projects")
    with col_meta:
        st.text(f"{PROFILE['name']}  |  {PROFILE['role']}  |  {PROFILE['location']}")
        st.text(PROFILE["summary_line"])

    st.divider()

    # Balanced 2-Column Layout: Left = Education & Bootcamps, Right = Technical Skills
    col_edu, col_skills = st.columns([1.05, 1.0], gap="large")

    with col_edu:
        st.subheader("Education & Bootcamps")
        for card in EDUCATION_CARDS:
            eyebrow_cls = (
                "card-eyebrow lavender" if card.get("accent") == "lavender" else "card-eyebrow"
            )
            items_html = []
            for item in card["items"]:
                items_html.append(
                    clean_html(
                        f"""
                        <div class="edu-item">
                            <div class="edu-title">{escape(item["title"])}</div>
                            <div class="edu-org">{escape(item["org"])}</div>
                            <p class="edu-desc">{escape(item["details"])}</p>
                        </div>
                        """
                    )
                )
            card_html = clean_html(
                f"""
                <div class="pastel-card">
                    <div class="{eyebrow_cls}">{escape(card["card_tag"])}</div>
                    <div class="card-title">{escape(card["card_title"])}</div>
                    {"".join(items_html)}
                </div>
                """
            )
            st.markdown(card_html, unsafe_allow_html=True)

    with col_skills:
        st.subheader("Technical Skills")
        for group in SKILL_GROUPS:
            pills_html = render_skill_pills_html(
                group["skills"],
                tone=group.get("pill_tone", "mixed"),
            )
            eyebrow_cls = "card-eyebrow"
            if group.get("pill_tone") == "cyan":
                eyebrow_cls = "card-eyebrow cyan"
            elif group.get("pill_tone") == "lavender":
                eyebrow_cls = "card-eyebrow lavender"

            skill_card_html = clean_html(
                f"""
                <div class="pastel-card">
                    <div class="{eyebrow_cls}">Core Stack</div>
                    <div class="card-title">{escape(group["category"])}</div>
                    {pills_html}
                </div>
                """
            )
            st.markdown(skill_card_html, unsafe_allow_html=True)

    st.markdown(
        f'<div class="portfolio-footer">{escape(CONTACT["footer"])}</div>',
        unsafe_allow_html=True,
    )
