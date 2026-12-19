"""Data & Model Analytics sub-page: Interactive EDA and per-model performance diagnostics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import (
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_feature_distribution,
    plot_feature_importance,
    plot_feature_vs_price,
    plot_learning_curve,
    plot_model_comparison_bar,
    plot_residuals,
    plot_target_correlation_bar,
)
from utils.loader import (
    NUMERIC_FEATURES,
    REQUIRED_FEATURES,
    load_artifact_json,
    load_eda_sample,
)


def _render_eda_tab() -> None:
    """Tab 1: Interactive dataset exploration, feature distribution, and correlation heatmap."""
    eda_summary = load_artifact_json("eda_summary.json")
    eda_df = load_eda_sample()
    target_stats = eda_summary["target_stats"]

    st.subheader("Ames Housing Dataset Overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Observations", f"{eda_summary['clean_rows']:,} rows")
    k2.metric("Median SalePrice", f"${target_stats['median']:,.0f}")
    k3.metric("Mean SalePrice", f"${target_stats['mean']:,.0f}")
    k4.metric(
        "Target Skew (Raw → log1p)",
        f"{target_stats['skew_raw']:.2f} → {target_stats['skew_log1p']:.2f}",
    )

    st.caption(
        f"Interactive distribution plots use a stratified {len(eda_df):,}-row sample "
        f"(`eda_sample.csv`), while summary statistics and correlations are computed across "
        f"all {eda_summary['clean_rows']:,} training observations."
    )

    st.divider()

    # Interactive Feature Distribution Explorer
    st.subheader("1. Interactive Feature Distribution Explorer")
    selected_feature = st.selectbox(
        "Select a feature to inspect its distribution and relationship with SalePrice:",
        options=REQUIRED_FEATURES,
        index=0,
    )
    is_numeric = selected_feature in NUMERIC_FEATURES

    col_dist, col_rel = st.columns(2, gap="medium")
    with col_dist:
        st.plotly_chart(
            plot_feature_distribution(eda_df, selected_feature, is_numeric=is_numeric),
            use_container_width=True,
        )
    with col_rel:
        st.plotly_chart(
            plot_feature_vs_price(eda_df, selected_feature, is_numeric=is_numeric),
            use_container_width=True,
        )

    if is_numeric:
        st_num = eda_summary["numeric_summary"].get(selected_feature, {})
        if st_num:
            stat_df = pd.DataFrame(
                [
                    {
                        "Feature": selected_feature,
                        "Min": st_num["min"],
                        "P25": st_num["p25"],
                        "Median": st_num["median"],
                        "Mean": st_num["mean"],
                        "P75": st_num["p75"],
                        "Max": st_num["max"],
                        "Std Dev": st_num["std"],
                    }
                ]
            )
            st.dataframe(stat_df, use_container_width=True, hide_index=True)
    else:
        cat_rows = eda_summary["categorical_price_summary"].get(selected_feature, [])
        if cat_rows:
            cat_df = pd.DataFrame(cat_rows).rename(
                columns={
                    "category": selected_feature,
                    "count": "Count",
                    "median_price": "Median SalePrice",
                    "mean_price": "Mean SalePrice",
                    "min_price": "Min SalePrice",
                    "max_price": "Max SalePrice",
                }
            )
            st.dataframe(
                cat_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Median SalePrice": st.column_config.NumberColumn(format="$%,.0f"),
                    "Mean SalePrice": st.column_config.NumberColumn(format="$%,.0f"),
                    "Min SalePrice": st.column_config.NumberColumn(format="$%,.0f"),
                    "Max SalePrice": st.column_config.NumberColumn(format="$%,.0f"),
                },
            )

    st.divider()

    # Correlation Heatmap & Target Correlation Ranking
    st.subheader("2. Feature Correlation Heatmap vs SalePrice")
    col_hm, col_rank = st.columns([1.35, 1.0], gap="medium")
    with col_hm:
        st.plotly_chart(
            plot_correlation_heatmap(eda_summary),
            use_container_width=True,
        )
    with col_rank:
        st.plotly_chart(
            plot_target_correlation_bar(eda_summary),
            use_container_width=True,
        )
        st.markdown(
            """
            **Key Takeaways:**
            - `OverallQual` (`r = 0.79`) and `GrLivArea` (`r = 0.71`) are the strongest
              numeric drivers of house sale prices.
            - Because `SalePrice` is right-skewed (`skew = 1.88`), wrapping regressors in
              `TransformedTargetRegressor(log1p/expm1)` reduces skewness to `0.12`, stabilizes
              residual variance, and guarantees strictly positive predictions.
            """
        )


def _render_model_performance_tab() -> None:
    """Tab 2: Model comparison table + interactive single-model deep-dive diagnostics."""
    comparison = load_artifact_json("model_comparison.json")
    learning_curves = load_artifact_json("learning_curves.json")
    feat_importance = load_artifact_json("feature_importance.json")

    models_list = comparison["models"]
    st.subheader("1. Regression Model Comparison (Validation Set)")
    st.caption(
        f"Evaluated on a reproducible **{comparison['train_rows']:,} train / "
        f"{comparison['val_rows']:,} validation** split (`test_size=0.2`, `random_state=42`) "
        "with `log1p/expm1` target transformation."
    )

    table_rows = []
    for m in models_list:
        vm = m["val_metrics"]
        table_rows.append(
            {
                "Model": m["model_label"],
                "Status": "Production Best" if m.get("is_production_model") else "Candidate",
                "RMSE (USD)": vm["rmse"],
                "MAE (USD)": vm["mae"],
                "R²": vm["r2"],
                "RMSLE": vm["rmsle"],
                "Train Time (s)": m["train_duration_sec"],
            }
        )
    comp_df = pd.DataFrame(table_rows)

    col_tbl, col_bar = st.columns([1.2, 1.0], gap="large")
    with col_tbl:
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "RMSE (USD)": st.column_config.NumberColumn(format="$%,.2f"),
                "MAE (USD)": st.column_config.NumberColumn(format="$%,.2f"),
                "R²": st.column_config.NumberColumn(format="%.4f"),
                "RMSLE": st.column_config.NumberColumn(format="%.4f"),
                "Train Time (s)": st.column_config.NumberColumn(format="%.3f s"),
            },
        )
        prod_meta = comparison.get("production_model_meta", {})
        if prod_meta.get("mlflow_run_id"):
            st.caption(
                f"MLflow Production Run ID: `{prod_meta['mlflow_run_id']}` · "
                f"Trained UTC: `{prod_meta.get('trained_at_utc', '-')}`"
            )

    with col_bar:
        comp_metric = st.radio(
            "Comparison Metric:",
            options=["rmse", "mae", "r2"],
            format_func=lambda k: {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}[k],
            horizontal=True,
        )
        st.plotly_chart(
            plot_model_comparison_bar(models_list, metric_key=comp_metric),
            use_container_width=True,
        )

    st.divider()

    # Interactive Single-Model Deep Dive
    st.subheader("2. Single-Model Deep Dive")
    model_map = {m["model_key"]: m for m in models_list}
    selected_model_key = st.selectbox(
        "Select a model to inspect detailed metrics, Actual vs Predicted, Residual Plot, Learning Curve, and Feature Importance:",
        options=list(model_map.keys()),
        format_func=lambda k: (
            f"{model_map[k]['model_label']} "
            f"({'Production Best' if model_map[k].get('is_production_model') else 'Candidate'})"
        ),
        index=0,
    )

    selected_model = model_map[selected_model_key]
    vm = selected_model["val_metrics"]
    tm = selected_model["train_metrics"]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric(
        "Validation RMSE",
        f"${vm['rmse']:,.2f}",
        delta=f"Train: ${tm['rmse']:,.0f}",
        delta_color="off",
    )
    d2.metric(
        "Validation MAE",
        f"${vm['mae']:,.2f}",
        delta=f"Train: ${tm['mae']:,.0f}",
        delta_color="off",
    )
    d3.metric(
        "Validation R²",
        f"{vm['r2']:.4f}",
        delta=f"Train: {tm['r2']:.4f}",
        delta_color="off",
    )
    d4.metric(
        "Validation RMSLE",
        f"{vm['rmsle']:.4f}",
        delta=f"Train: {tm['rmsle']:.4f}",
        delta_color="off",
    )

    with st.expander("Inspect Selected Model Hyperparameters", expanded=False):
        st.json(selected_model.get("hyperparameters", {}))

    diag_by_model = comparison.get("diagnostics_by_model", {})
    diagnostics = diag_by_model.get(selected_model_key) or comparison.get("best_model_diagnostics")

    if diagnostics:
        res_sum = diagnostics.get("residual_summary", {})
        c_avp, c_res = st.columns(2, gap="medium")
        with c_avp:
            st.plotly_chart(
                plot_actual_vs_predicted(diagnostics),
                use_container_width=True,
            )
        with c_res:
            st.plotly_chart(
                plot_residuals(diagnostics),
                use_container_width=True,
            )

        st.caption(
            f"Residual Summary ({diagnostics['model_label']}): "
            f"Mean = **${res_sum.get('mean', 0):,.2f}** · "
            f"Median = **${res_sum.get('median', 0):,.2f}** · "
            f"Std = **${res_sum.get('std', 0):,.2f}** · "
            f"Median Absolute Percentage Error (MdAPE) = **{res_sum.get('median_abs_pct_error', 0):.2f}%**"
        )

    st.divider()

    col_lc, col_fi = st.columns(2, gap="medium")

    with col_lc:
        lc_metric = st.radio(
            "Learning Curve Metric:",
            options=["rmse", "r2"],
            format_func=lambda k: "RMSE (USD)" if k == "rmse" else "R² Score",
            horizontal=True,
            key="lc_metric_radio",
        )
        curve_data = learning_curves.get("curves", {}).get(selected_model_key)
        if curve_data:
            st.plotly_chart(
                plot_learning_curve(curve_data, metric=lc_metric),
                use_container_width=True,
            )

    with col_fi:
        fi_mode = st.radio(
            "Feature Importance Method:",
            options=["grouped", "permutation"],
            format_func=lambda k: (
                "Native Importance (%)" if k == "grouped" else "Permutation Impact (RMSE USD)"
            ),
            horizontal=True,
            key="fi_mode_radio",
        )
        model_imp = feat_importance.get("by_model", {}).get(selected_model_key)
        if model_imp:
            st.plotly_chart(
                plot_feature_importance(model_imp, mode=fi_mode),
                use_container_width=True,
            )


def render() -> None:
    """Render the Data & Model Analytics sub-page with 2 interactive tabs."""
    st.header("Data & Model Analytics")
    st.markdown(
        "Explore **Ames Housing** feature distributions and correlations with `SalePrice`, "
        "and compare evaluation diagnostics across **Ridge, Random Forest, and Gradient Boosting**."
    )

    tab_eda, tab_perf = st.tabs(["Dataset Exploration", "Model Performance"])

    with tab_eda:
        _render_eda_tab()

    with tab_perf:
        _render_model_performance_tab()
