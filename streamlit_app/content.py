"""Centralized portfolio copy and metadata for Aldi Hidayat (100% English).

Edit this single file to update personal links, bio, education, skills,
contact details, or add future projects without touching view layouts.
"""

from __future__ import annotations

from typing import Any, Dict, List

# ==============================================================================
# 1. APP HEADER & PERSONAL BRANDING
# ==============================================================================
APP_TITLE = "My Portfolio with Streamlit"
APP_INTRO = (
    "An interactive portfolio showcasing production MLOps architecture, live batch "
    "house price inference, and model evaluation analytics powered by Streamlit."
)

PROFILE: Dict[str, Any] = {
    "name": "Aldi Hidayat",
    "role": "Data / Machine Learning / AI Engineer",
    "location": "Jakarta, Indonesia",
    "status_badge": "Open to opportunities",
    "headline_prefix": "Engineering data pipelines &",
    "headline_accent": "production AI.",
    "intro": (
        "Informatics Engineering graduate based in Jakarta, Indonesia, focused on "
        "Data Engineering, Machine Learning Engineering, MLOps, and AI Engineering."
    ),
    "summary_line": (
        "Building reliable data workflows, reproducible ML pipelines, and observable "
        "AI systems designed to run cleanly in production."
    ),
    # Optional profile photo: drop a file named `profile.jpg` into `streamlit_app/assets/`
    # and it will appear automatically on the right side of the Hero section.
    "optional_photo_filename": "profile.jpg",
}

# ==============================================================================
# 2. EDUCATION & BOOTCAMPS (2 Clean Cards covering all 3 credentials)
# ==============================================================================
EDUCATION_CARDS: List[Dict[str, Any]] = [
    {
        "card_tag": "Academic Foundation",
        "card_title": "University Degree",
        "accent": "pink",
        "items": [
            {
                "title": "Bachelor's Degree in Informatics Engineering",
                "org": "Computer Science & Software Engineering Foundations",
                "details": (
                    "Core focus on algorithms, data structures, relational databases, "
                    "software engineering principles, and modular Python development."
                ),
            }
        ],
    },
    {
        "card_tag": "Applied Training",
        "card_title": "Data & AI Bootcamps",
        "accent": "lavender",
        "items": [
            {
                "title": "Data Science, AI & Machine Learning Bootcamp (Batch 43)",
                "org": "Dibimbing.id",
                "details": (
                    "Hands-on specialization in EDA, supervised learning, end-to-end MLOps "
                    "(MLflow, FastAPI, Prometheus, Grafana, Docker), and Agentic AI."
                ),
            },
            {
                "title": "Full Stack Data Analytics",
                "org": "RevoU",
                "details": (
                    "Business problem framing, SQL analytics, exploratory analysis, "
                    "and executive dashboard storytelling with Tableau and Looker Studio."
                ),
            },
        ],
    },
]

# ==============================================================================
# 3. TECHNICAL SKILLS (Grouped Cards with Pastel Pills)
# ==============================================================================
SKILL_GROUPS: List[Dict[str, Any]] = [
    {
        "category": "Data & ML Engineering",
        "pill_tone": "pink",
        "skills": [
            "Python",
            "SQL",
            "Pandas",
            "NumPy",
            "Scikit-learn",
            "Tableau",
            "Looker Studio",
        ],
    },
    {
        "category": "MLOps & Deployment",
        "pill_tone": "cyan",
        "skills": [
            "FastAPI",
            "MLflow",
            "Docker Compose",
            "Prometheus",
            "Grafana",
            "pytest",
            "CI/CD Pipeline",
            "Streamlit",
        ],
    },
    {
        "category": "GenAI & Agentic AI",
        "pill_tone": "lavender",
        "skills": [
            "LangChain",
            "LangGraph",
            "LangSmith",
            "Retrieval-Augmented Generation (RAG)",
        ],
    },
]

# ==============================================================================
# 4. FEATURED PROJECT (Single Flagship MLOps Showcase)
# ==============================================================================
FEATURED_PROJECTS: List[Dict[str, Any]] = [
    {
        "id": "mlops_house_price",
        "eyebrow": "FLAGSHIP MLOPS PROJECT",
        "title": "End-to-End MLOps House Price Prediction",
        "subtitle": "Kaggle Ames Housing Regression · Production Serving · Drift Observability",
        "image": "project_mlops_house_price.png",
        "image_caption": (
            "End-to-end MLOps architecture: Ames Housing preprocessing, MLflow experiment "
            "tracking, FastAPI serving, Prometheus/Grafana drift monitoring, and Streamlit UI."
        ),
        "description": (
            "A production-grade regression system trained on the Kaggle House Prices "
            "(Ames Housing) dataset using 10 curated numeric and categorical features. "
            "It automates model comparison across Ridge, Random Forest, and Gradient Boosting "
            "with log1p/expm1 target transformation, tracks experiments in MLflow, serves "
            "strictly validated predictions via FastAPI + Pydantic v2, monitors latency and "
            "z-score data drift in Prometheus + Grafana, runs 17 automated pytest checks, "
            "and orchestrates all services with Docker Compose alongside this interactive Streamlit app."
        ),
        "highlights": [
            "Production Gradient Boosting pipeline achieves $25,362.06 RMSE, $16,536.51 MAE, and 0.9161 R² on validation data.",
            "Strict Pydantic v2 request validation, structured JSON logging, and real-time z-score (> 3.0) + unseen-category drift alerts.",
            "Containerized 4-service Docker Compose stack (FastAPI, MLflow, Prometheus, Grafana) with 10 pre-provisioned dashboard panels.",
            "Interactive Streamlit layer supports live CSV batch scoring across 3 trained models and deep-dive EDA/evaluation charts.",
        ],
        "tech_stack": [
            "Kaggle House Prices",
            "Scikit-learn",
            "FastAPI",
            "MLflow",
            "Prometheus",
            "Grafana",
            "Docker Compose",
            "pytest",
            "Streamlit",
        ],
        # TODO: Replace with your actual GitHub repository URL before deploying
        "repo_url": "https://github.com/YOUR-GITHUB-USERNAME/house_price_prediction",
        # Verified demo video URL from README.md
        "demo_video_url": (
            "https://drive.google.com/file/d/1zr_ITAOdpheT7mOGAG1GVgUoePseN0ql/view?usp=sharing"
        ),
        "has_interactive_tools": True,
    },
    # --------------------------------------------------------------------------
    # TEMPLATE: Uncomment and customize the block below to add future projects.
    # --------------------------------------------------------------------------
    # {
    #     "id": "my_next_project",
    #     "eyebrow": "GENAI / AGENT PROJECT",
    #     "title": "Project Title Here",
    #     "subtitle": "Short Stack Summary",
    #     "image": "project_cover_filename.png",  # Place inside streamlit_app/assets/
    #     "image_caption": "Caption describing the system architecture or result.",
    #     "description": "Concise summary of the problem, solution, and engineering impact.",
    #     "highlights": [
    #         "Key measurable result or architectural decision #1.",
    #         "Key measurable result or architectural decision #2.",
    #     ],
    #     "tech_stack": ["Python", "LangChain", "LangGraph"],
    #     "repo_url": "https://github.com/YOUR-GITHUB-USERNAME/your-repo",
    #     "demo_video_url": None,
    #     "has_interactive_tools": False,
    # },
]

# ==============================================================================
# 5. CONTACT LINKS & FOOTER
# ==============================================================================
CONTACT: Dict[str, Any] = {
    "heading": "Let's connect",
    "intro": (
        "I am actively open to entry-level opportunities, internships, and technical "
        "collaborations in Data Engineering, Machine Learning Engineering, MLOps, and AI "
        "Engineering. Feel free to reach out via any channel below."
    ),
    # TODO: Replace placeholder links below with your real Email, LinkedIn, and GitHub URLs
    "email": "mailto:your.email@example.com",
    "email_display": "your.email@example.com",
    "linkedin_url": "https://www.linkedin.com/in/your-linkedin-username",
    "github_url": "https://github.com/YOUR-GITHUB-USERNAME",
    # Optional CV download: place `cv.pdf` inside `streamlit_app/assets/` to enable automatically
    "optional_cv_filename": "cv.pdf",
    "footer": "© 2026 Aldi Hidayat",
}
