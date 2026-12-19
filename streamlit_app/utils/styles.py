"""GTA VI Pastel (Vice City Sunset Pastel) light-mode CSS and reusable HTML components."""

from __future__ import annotations

from html import escape
import textwrap
from typing import Iterable

import streamlit as st

GTA_PASTEL_GRADIENT = "linear-gradient(90deg, #FF7EB6, #FFB085, #A78BFA, #38BDF8)"


def clean_html(html: str) -> str:
    """Strip leading indentation and blank lines so Markdown never parses HTML as a code block."""
    return "\n".join(
        line.strip() for line in textwrap.dedent(html).splitlines() if line.strip()
    )


def inject_pastel_styles() -> None:
    """Inject airy, minimalist GTA VI Pastel light-mode styling."""
    st.markdown(
        clean_html(
            f"""
        <style>
        /* Subtle pastel sunset top accent bar */
        header[data-testid="stHeader"] {{
            background: rgba(255, 253, 251, 0.85);
            backdrop-filter: blur(8px);
            border-bottom: 2px solid transparent;
            border-image: {GTA_PASTEL_GRADIENT} 1;
        }}

        .block-container {{
            max-width: 1120px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }}

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {{
            border-right: 1px solid #EFE6F4;
        }}

        .pastel-topbar-accent {{
            height: 4px;
            width: 100%;
            border-radius: 999px;
            background: {GTA_PASTEL_GRADIENT};
            margin-bottom: 1.25rem;
        }}

        /* Soft pastel status badge pill */
        .status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            background-color: #E0F7FA;
            border: 1px solid #B2EBF2;
            color: #0F4C5C;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            margin-bottom: 0.85rem;
        }}

        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #14B8A6;
            display: inline-block;
        }}

        /* Hero typography */
        .hero-card {{
            background: linear-gradient(135deg, #FFFFFF 0%, #FFF7FB 60%, #F5F2FF 100%);
            border: 1px solid #EFE6F4;
            border-radius: 18px;
            padding: 2rem 2.2rem;
            box-shadow: 0 8px 28px rgba(30, 27, 46, 0.045);
            margin-bottom: 1.25rem;
        }}

        .hero-headline {{
            font-size: clamp(1.9rem, 3.2vw, 2.75rem);
            font-weight: 800;
            line-height: 1.15;
            color: #1E1B2E;
            margin: 0.25rem 0 0.9rem 0;
            letter-spacing: -0.02em;
        }}

        .hero-accent {{
            background: linear-gradient(90deg, #E85D9A 0%, #9333EA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            color: #E85D9A;
        }}

        .hero-intro {{
            font-size: 1.05rem;
            line-height: 1.65;
            color: #4A445E;
            max-width: 720px;
            margin-bottom: 0.25rem;
        }}

        /* Crisp white content cards */
        .pastel-card {{
            background-color: #FFFFFF;
            border: 1px solid #EFE6F4;
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 4px 18px rgba(30, 27, 46, 0.04);
            margin-bottom: 1rem;
        }}

        .card-eyebrow {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #9D174D;
            background: #FCE7F3;
            border: 1px solid #FBCFE8;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }}

        .card-eyebrow.lavender {{
            color: #5B21B6;
            background: #F3E8FF;
            border-color: #E9D5FF;
        }}

        .card-eyebrow.cyan {{
            color: #075985;
            background: #E0F2FE;
            border-color: #BAE6FD;
        }}

        .card-title {{
            font-size: 1.12rem;
            font-weight: 700;
            color: #1E1B2E;
            margin: 0 0 0.75rem 0;
        }}

        .edu-item {{
            padding: 0.65rem 0;
            border-top: 1px solid #F5EEF8;
        }}

        .edu-item:first-of-type {{
            border-top: none;
            padding-top: 0.15rem;
        }}

        .edu-title {{
            font-weight: 700;
            font-size: 0.98rem;
            color: #1E1B2E;
            margin-bottom: 0.15rem;
        }}

        .edu-org {{
            font-size: 0.86rem;
            font-weight: 600;
            color: #C0267D;
            margin-bottom: 0.3rem;
        }}

        .edu-desc {{
            font-size: 0.88rem;
            line-height: 1.55;
            color: #5C5673;
            margin: 0;
        }}

        /* Pastel skill & tech pills */
        .pill-wrap {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.48rem;
            margin-top: 0.35rem;
        }}

        .skill-pill {{
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            line-height: 1.3;
        }}

        .pill-pink {{
            background-color: #FCE7F3;
            border: 1px solid #F9A8D4;
            color: #831843;
        }}

        .pill-peach {{
            background-color: #FFEDD5;
            border: 1px solid #FDBA74;
            color: #7C2D12;
        }}

        .pill-lavender {{
            background-color: #F3E8FF;
            border: 1px solid #D8B4FE;
            color: #4C1D95;
        }}

        .pill-cyan {{
            background-color: #E0F2FE;
            border: 1px solid #7DD3FC;
            color: #0C4A6E;
        }}

        /* Clean metric cards */
        [data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid #EFE6F4;
            border-radius: 14px;
            padding: 14px 16px;
            box-shadow: 0 3px 14px rgba(30, 27, 46, 0.035);
        }}

        /* Refined button corners */
        .stButton > button,
        .stLinkButton > a,
        .stDownloadButton > button {{
            border-radius: 12px !important;
            font-weight: 600 !important;
        }}

        /* Contact & footer */
        .contact-card {{
            background: linear-gradient(135deg, #FFFFFF 0%, #FDF4FA 55%, #F0F9FF 100%);
            border: 1px solid #EFE6F4;
            border-radius: 18px;
            padding: 2.1rem 2.2rem;
            box-shadow: 0 8px 26px rgba(30, 27, 46, 0.045);
            margin-bottom: 1.5rem;
        }}

        .portfolio-footer {{
            text-align: center;
            color: #7B7491;
            font-size: 0.85rem;
            padding-top: 2rem;
            margin-top: 2rem;
            border-top: 1px solid #EFE6F4;
        }}
        </style>
        """
        ),
        unsafe_allow_html=True,
    )


def render_skill_pills_html(skills: Iterable[str], tone: str = "mixed") -> str:
    """Build HTML string for soft pastel skill pills."""
    tones = ["pill-pink", "pill-peach", "pill-lavender", "pill-cyan"]
    tone_map = {
        "pink": "pill-pink",
        "peach": "pill-peach",
        "lavender": "pill-lavender",
        "cyan": "pill-cyan",
    }
    pills = []
    for idx, skill in enumerate(skills):
        css_cls = tone_map.get(tone, tones[idx % len(tones)])
        pills.append(f'<span class="skill-pill {css_cls}">{escape(str(skill))}</span>')
    return f'<div class="pill-wrap">{"".join(pills)}</div>'
