"""Model Prediction sub-page: Sample CSV download, CSV upload, validation, model selector, and batch scoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import plot_prediction_distribution
from utils.loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    REQUIRED_FEATURES,
    get_available_models,
    load_app_config,
    load_reference_stats,
    load_sample_inference_bytes,
    load_sample_inference_df,
    run_batch_prediction,
    validate_inference_dataframe,
)


def render() -> None:
    """Render the interactive CSV batch prediction pipeline sub-page (100% English)."""
    st.header("Model Prediction — Batch House Price Inference")
    st.markdown(
        "Upload a `.csv` file with property features to run real-time batch predictions "
        "through the trained scikit-learn pipeline (`ColumnTransformer` + "
        "`TransformedTargetRegressor`). Every row is validated against the 10-feature "
        "production schema before inference."
    )

    available_models = get_available_models()
    if not available_models:
        st.error(
            "No trained `.joblib` model artifacts were found. Ensure `models/model.joblib` "
            "exists and run `python streamlit_app/prepare_artifacts.py`."
        )
        return

    app_cfg = load_app_config()
    ref_stats = load_reference_stats()
    drift_threshold = float(
        app_cfg.get("monitoring", {}).get("drift_z_score_threshold", 3.0)
    )

    # ------------------------------------------------------------------
    # Step 1: Sample CSV Download & Schema Reference
    # ------------------------------------------------------------------
    st.subheader("1. Download Sample CSV & Schema Guide")
    col_dl, col_schema = st.columns([1.0, 1.8], gap="large")

    with col_dl:
        sample_bytes = load_sample_inference_bytes()
        st.download_button(
            label="Download Sample CSV",
            data=sample_bytes,
            file_name="sample_inference.csv",
            mime="text/csv",
            use_container_width=True,
            help="Contains 10 valid Ames Housing properties without SalePrice.",
        )
        st.caption("10 schema-validated rows without `SalePrice` — ready to upload.")

    with col_schema:
        with st.expander("Inspect Required 10-Column Schema & Sample Preview", expanded=False):
            st.markdown(
                f"- **7 Numeric Features:** `{', '.join(NUMERIC_FEATURES)}`\n"
                f"- **3 Categorical Features:** `{', '.join(CATEGORICAL_FEATURES)}`\n"
                "- **Allowed Quality Grades (`KitchenQual`, `ExterQual`):** `Ex`, `Gd`, `TA`, `Fa`, `Po`"
            )
            st.dataframe(load_sample_inference_df(), use_container_width=True, hide_index=True)

    st.divider()

    # ------------------------------------------------------------------
    # Step 2: Model Selector & CSV File Uploader
    # ------------------------------------------------------------------
    st.subheader("2. Select Trained Model & Upload CSV")
    col_model, col_upload = st.columns([1.05, 1.45], gap="large")

    with col_model:
        model_keys = list(available_models.keys())
        selected_model_key = st.selectbox(
            "Trained Model",
            options=model_keys,
            format_func=lambda k: available_models[k]["label"],
            index=0,
        )
        st.info(available_models[selected_model_key]["description"])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload property features CSV (.csv)",
            type=["csv"],
            help="Upload a CSV containing the 10 required features matching sample_inference.csv.",
        )
        use_builtin_sample = st.checkbox(
            "Use built-in `sample_inference.csv` for instant demo",
            value=False,
        )

    input_df: pd.DataFrame | None = None
    source_name = ""

    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            source_name = uploaded_file.name
        except Exception as exc:
            st.error(
                "Could not parse the uploaded CSV file. Please verify it is a valid "
                f"UTF-8 comma-separated file. Details: `{exc}`"
            )
            return
    elif use_builtin_sample:
        input_df = load_sample_inference_df()
        source_name = "sample_inference.csv (built-in)"

    if input_df is None:
        st.info(
            "Upload a `.csv` file above — or check **Use built-in sample_inference.csv** — "
            "to preview rows and run batch predictions."
        )
        return

    # ------------------------------------------------------------------
    # Step 3: Preview & Schema Validation
    # ------------------------------------------------------------------
    st.subheader(f"3. Data Preview & Schema Validation ({source_name})")
    st.caption(f"Detected shape: **{len(input_df):,} rows × {len(input_df.columns)} columns**")
    st.dataframe(input_df.head(50), use_container_width=True, hide_index=True)

    is_valid, errors, warnings, cleaned_df = validate_inference_dataframe(
        df=input_df,
        reference_stats=ref_stats,
        drift_z_threshold=drift_threshold,
    )

    for warn_msg in warnings:
        st.warning(warn_msg)

    if not is_valid:
        st.error(
            "**CSV Validation Failed.** Please resolve the following issue(s) before running inference:"
        )
        for err in errors:
            st.markdown(f"- {err}")
        st.caption(
            f"Required columns ({len(REQUIRED_FEATURES)}): `{'`, `'.join(REQUIRED_FEATURES)}`"
        )
        return

    st.success(
        f"Schema validation passed ({len(cleaned_df):,} valid row(s) matching the 10-feature schema). "
        "Ready to run inference."
    )

    # ------------------------------------------------------------------
    # Step 4: Trigger Prediction Pipeline via st.button
    # ------------------------------------------------------------------
    signature = f"{source_name}|{len(input_df)}|{selected_model_key}"
    run_clicked = st.button(
        "Run Prediction Pipeline",
        type="primary",
        use_container_width=False,
    )

    if run_clicked and cleaned_df is not None:
        with st.spinner("Running preprocessing and model inference..."):
            result_df, summary = run_batch_prediction(
                original_df=input_df,
                cleaned_features_df=cleaned_df,
                model_key=selected_model_key,
            )
            st.session_state["last_pred_signature"] = signature
            st.session_state["last_pred_result_df"] = result_df
            st.session_state["last_pred_summary"] = summary

    # ------------------------------------------------------------------
    # Step 5: Prediction Results Table, Summary Stats & CSV Download
    # ------------------------------------------------------------------
    if (
        st.session_state.get("last_pred_signature") == signature
        and "last_pred_result_df" in st.session_state
    ):
        result_df = st.session_state["last_pred_result_df"]
        summary = st.session_state["last_pred_summary"]

        st.divider()
        st.subheader("4. Prediction Results & Summary Statistics")
        st.caption(
            f"Active model: **{summary['model_label']}** · "
            f"Batch inference latency: **{summary['latency_ms']:.2f} ms**"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Properties", f"{summary['row_count']:,}")
        m2.metric("Mean Price", f"${summary['mean_price']:,.2f}")
        m3.metric("Median Price", f"${summary['median_price']:,.2f}")
        m4.metric("Min Price", f"${summary['min_price']:,.2f}")
        m5.metric("Max Price", f"${summary['max_price']:,.2f}")

        display_cols = ["Predicted_SalePrice", "Price_Segment"] + [
            c for c in result_df.columns if c not in {"Predicted_SalePrice", "Price_Segment"}
        ]
        st.dataframe(
            result_df[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Predicted_SalePrice": st.column_config.NumberColumn(
                    "Predicted_SalePrice (USD)",
                    format="$%,.2f",
                ),
            },
        )

        st.plotly_chart(
            plot_prediction_distribution(result_df),
            use_container_width=True,
        )

        csv_output = result_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Predictions (CSV)",
            data=csv_output,
            file_name=f"predicted_house_prices_{selected_model_key}.csv",
            mime="text/csv",
            type="primary",
        )
