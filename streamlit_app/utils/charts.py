"""Interactive Plotly chart builders styled with plotly_white & GTA VI Pastel palette."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# GTA VI Pastel (Vice City Sunset Pastel) palette
PINK = "#E85D9A"
LAVENDER = "#A78BFA"
CYAN = "#38BDF8"
PEACH = "#FB923C"
INK = "#1E1B2E"
MUTED_INK = "#5C5673"
GRID_COLOR = "#F1E8F5"

PASTEL_CONTINUOUS = [
    [0.0, "#E0F2FE"],
    [0.35, "#A78BFA"],
    [0.7, "#E85D9A"],
    [1.0, "#FB923C"],
]

PASTEL_DIVERGING = [
    [0.0, "#38BDF8"],
    [0.5, "#FFFDFB"],
    [1.0, "#E85D9A"],
]


def _apply_pastel_layout(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, font=dict(size=15, color=INK)),
        font=dict(color=INK, size=12),
        height=height,
        margin=dict(l=24, r=24, t=54, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFDFB",
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=MUTED_INK),
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def plot_feature_distribution(
    eda_df: pd.DataFrame,
    feature: str,
    is_numeric: bool,
) -> go.Figure:
    """Plot interactive distribution for a selected numeric or categorical feature."""
    if is_numeric:
        fig = px.histogram(
            eda_df,
            x=feature,
            nbins=30,
            marginal="box",
            color_discrete_sequence=[PINK],
            opacity=0.82,
        )
        mean_val = float(eda_df[feature].mean())
        median_val = float(eda_df[feature].median())
        fig.add_vline(
            x=median_val,
            line_dash="dash",
            line_color=LAVENDER,
            annotation_text=f"Median: {median_val:,.1f}",
            annotation_position="top right",
            annotation_font_color=INK,
        )
        fig.add_vline(
            x=mean_val,
            line_dash="dot",
            line_color=PEACH,
            annotation_text=f"Mean: {mean_val:,.1f}",
            annotation_position="top left",
            annotation_font_color=INK,
        )
        fig.update_yaxes(title_text="Property Count", row=1, col=1)
        return _apply_pastel_layout(
            fig,
            title=f"Numeric Feature Distribution: {feature}",
            height=430,
        )

    counts = eda_df[feature].astype(str).value_counts().reset_index()
    counts.columns = [feature, "Count"]
    counts = counts.sort_values("Count", ascending=True)
    fig = px.bar(
        counts,
        x="Count",
        y=feature,
        orientation="h",
        color="Count",
        color_continuous_scale=PASTEL_CONTINUOUS,
        text="Count",
    )
    fig.update_traces(textposition="outside")
    fig.update_coloraxes(showscale=False)
    height = max(380, min(680, len(counts) * 24 + 100))
    return _apply_pastel_layout(
        fig,
        title=f"Category Frequency: {feature}",
        height=height,
    )


def plot_feature_vs_price(
    eda_df: pd.DataFrame,
    feature: str,
    is_numeric: bool,
) -> go.Figure:
    """Plot relationship between a chosen feature and SalePrice."""
    if is_numeric:
        fig = px.scatter(
            eda_df,
            x=feature,
            y="SalePrice",
            color="OverallQual",
            color_continuous_scale=PASTEL_CONTINUOUS,
            opacity=0.82,
            hover_data=["Neighborhood", "KitchenQual", "YearBuilt"],
            labels={"SalePrice": "SalePrice (USD)"},
        )
        fig.update_yaxes(tickprefix="$", tickformat=",")
        return _apply_pastel_layout(
            fig,
            title=f"{feature} vs SalePrice (Colored by OverallQual)",
            height=430,
        )

    order = (
        eda_df.groupby(feature)["SalePrice"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig = px.box(
        eda_df,
        x=feature,
        y="SalePrice",
        category_orders={feature: order},
        color_discrete_sequence=[LAVENDER],
        points="outliers",
        labels={"SalePrice": "SalePrice (USD)"},
    )
    fig.update_yaxes(tickprefix="$", tickformat=",")
    fig.update_xaxes(tickangle=-35)
    return _apply_pastel_layout(
        fig,
        title=f"SalePrice Spread by {feature} (Sorted by Median)",
        height=450,
    )


def plot_correlation_heatmap(eda_summary: Dict[str, Any]) -> go.Figure:
    """Plot annotated Pearson correlation heatmap of numeric features vs SalePrice."""
    corr_matrix = eda_summary["correlation_matrix"]
    cols: List[str] = corr_matrix["columns"]
    vals = np.array(corr_matrix["values"], dtype=float)

    fig = px.imshow(
        vals,
        x=cols,
        y=cols,
        zmin=-1.0,
        zmax=1.0,
        color_continuous_scale=PASTEL_DIVERGING,
        text_auto=".2f",
        aspect="auto",
    )
    fig.update_traces(textfont=dict(size=11, color=INK))
    fig.update_xaxes(side="bottom", tickangle=-30, showgrid=False)
    fig.update_yaxes(showgrid=False)
    return _apply_pastel_layout(
        fig,
        title="Pearson Correlation Heatmap (Numeric Features vs SalePrice)",
        height=500,
    )


def plot_target_correlation_bar(eda_summary: Dict[str, Any]) -> go.Figure:
    """Plot ranked horizontal bar chart of numeric feature correlations with SalePrice."""
    corr_map: Dict[str, float] = eda_summary.get("correlation_with_target", {})
    df_corr = (
        pd.DataFrame([{"Feature": k, "Correlation": v} for k, v in corr_map.items()])
        .sort_values("Correlation", ascending=True)
    )
    fig = px.bar(
        df_corr,
        x="Correlation",
        y="Feature",
        orientation="h",
        color="Correlation",
        color_continuous_scale=PASTEL_CONTINUOUS,
        text=df_corr["Correlation"].map(lambda x: f"{x:.3f}"),
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(range=[0, 1.0])
    fig.update_coloraxes(showscale=False)
    return _apply_pastel_layout(
        fig,
        title="Numeric Feature Correlation with SalePrice",
        height=380,
    )


def plot_model_comparison_bar(
    models_list: List[Dict[str, Any]],
    metric_key: str = "rmse",
) -> go.Figure:
    """Plot model comparison bar chart for RMSE, MAE, or R2."""
    metric_labels = {
        "rmse": ("Validation RMSE (USD — Lower is Better)", "$", ",.0f"),
        "mae": ("Validation MAE (USD — Lower is Better)", "$", ",.0f"),
        "r2": ("Validation R² (Higher is Better)", "", ".4f"),
        "rmsle": ("Validation RMSLE (Lower is Better)", "", ".4f"),
    }
    title, prefix, fmt = metric_labels.get(metric_key, (metric_key.upper(), "", ".4f"))

    rows = []
    for m in models_list:
        val = float(m["val_metrics"][metric_key])
        rows.append(
            {
                "Model": m["model_label"],
                "Value": val,
                "Status": "Production Best" if m.get("is_production_model") else "Candidate",
                "Text": f"{prefix}{val:{fmt}}",
            }
        )
    df_bar = pd.DataFrame(rows)
    fig = px.bar(
        df_bar,
        x="Model",
        y="Value",
        color="Status",
        text="Text",
        color_discrete_map={
            "Production Best": PINK,
            "Candidate": LAVENDER,
        },
    )
    fig.update_traces(textposition="outside")
    if prefix == "$":
        fig.update_yaxes(tickprefix="$", tickformat=",")
    elif metric_key == "r2":
        fig.update_yaxes(range=[0.8, 1.0])
    return _apply_pastel_layout(fig, title=title, height=380)


def plot_actual_vs_predicted(diagnostics: Dict[str, Any]) -> go.Figure:
    """Plot Actual vs Predicted SalePrice scatter with y=x reference diagonal."""
    pts = pd.DataFrame(diagnostics["validation_points"])
    min_val = float(min(pts["actual"].min(), pts["predicted"].min())) * 0.95
    max_val = float(max(pts["actual"].max(), pts["predicted"].max())) * 1.03

    fig = px.scatter(
        pts,
        x="actual",
        y="predicted",
        color="overall_qual",
        color_continuous_scale=PASTEL_CONTINUOUS,
        opacity=0.82,
        hover_data={
            "neighborhood": True,
            "overall_qual": True,
            "actual": ":$,.0f",
            "predicted": ":$,.0f",
            "abs_pct_error": ":.2f",
        },
        labels={
            "actual": "Actual SalePrice (USD)",
            "predicted": "Predicted SalePrice (USD)",
            "overall_qual": "OverallQual",
            "abs_pct_error": "APE (%)",
        },
    )
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=PEACH, dash="dash", width=2.2),
        )
    )
    fig.update_xaxes(tickprefix="$", tickformat=",")
    fig.update_yaxes(tickprefix="$", tickformat=",")
    return _apply_pastel_layout(
        fig,
        title=f"Actual vs Predicted — {diagnostics['model_label']}",
        height=430,
    )


def plot_residuals(diagnostics: Dict[str, Any]) -> go.Figure:
    """Plot Residual (Actual - Predicted) vs Predicted SalePrice."""
    pts = pd.DataFrame(diagnostics["validation_points"])
    fig = px.scatter(
        pts,
        x="predicted",
        y="residual",
        color="abs_pct_error",
        color_continuous_scale=PASTEL_CONTINUOUS,
        opacity=0.82,
        hover_data={
            "neighborhood": True,
            "actual": ":$,.0f",
            "predicted": ":$,.0f",
            "residual": ":$,.0f",
            "abs_pct_error": ":.2f",
        },
        labels={
            "predicted": "Predicted SalePrice (USD)",
            "residual": "Residual (Actual - Predicted, USD)",
            "abs_pct_error": "APE (%)",
        },
    )
    fig.add_hline(y=0, line_dash="dash", line_color=CYAN, line_width=2.2)
    fig.update_xaxes(tickprefix="$", tickformat=",")
    fig.update_yaxes(tickprefix="$", tickformat=",")
    return _apply_pastel_layout(
        fig,
        title=f"Residual Plot — {diagnostics['model_label']}",
        height=430,
    )


def plot_learning_curve(curve_data: Dict[str, Any], metric: str = "rmse") -> go.Figure:
    """Plot 5-fold CV learning curve with +/- 1 std pastel confidence bands."""
    sizes = curve_data["train_sizes"]
    if metric == "r2":
        tr_mean = np.array(curve_data["train_r2_mean"], dtype=float)
        tr_std = np.array(curve_data["train_r2_std"], dtype=float)
        va_mean = np.array(curve_data["val_r2_mean"], dtype=float)
        va_std = np.array(curve_data["val_r2_std"], dtype=float)
        y_title = "R² Score"
        title = f"Learning Curve (5-Fold CV R²) — {curve_data['model_label']}"
    else:
        tr_mean = np.array(curve_data["train_rmse_mean"], dtype=float)
        tr_std = np.array(curve_data["train_rmse_std"], dtype=float)
        va_mean = np.array(curve_data["val_rmse_mean"], dtype=float)
        va_std = np.array(curve_data["val_rmse_std"], dtype=float)
        y_title = "RMSE (USD)"
        title = f"Learning Curve (5-Fold CV RMSE) — {curve_data['model_label']}"

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=sizes + sizes[::-1],
            y=(tr_mean + tr_std).tolist() + (tr_mean - tr_std)[::-1].tolist(),
            fill="toself",
            fillcolor="rgba(167, 139, 250, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sizes + sizes[::-1],
            y=(va_mean + va_std).tolist() + (va_mean - va_std)[::-1].tolist(),
            fill="toself",
            fillcolor="rgba(232, 93, 154, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=sizes,
            y=tr_mean,
            mode="lines+markers",
            name="Training Score",
            line=dict(color=LAVENDER, width=2.6),
            marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sizes,
            y=va_mean,
            mode="lines+markers",
            name="Cross-Validation Score",
            line=dict(color=PINK, width=2.6),
            marker=dict(size=7),
        )
    )

    fig.update_xaxes(title_text="Training Set Size (Samples)")
    fig.update_yaxes(title_text=y_title)
    if metric != "r2":
        fig.update_yaxes(tickprefix="$", tickformat=",")
    return _apply_pastel_layout(fig, title=title, height=420)


def plot_feature_importance(
    model_imp: Dict[str, Any],
    mode: str = "grouped",
) -> go.Figure:
    """Plot model-specific feature importance (grouped % or permutation RMSE USD)."""
    label = model_imp.get("model_label", "Model")
    if mode == "permutation":
        df_imp = pd.DataFrame(model_imp["permutation_importance_val"]).sort_values(
            "rmse_increase_mean_usd", ascending=True
        )
        fig = px.bar(
            df_imp,
            x="rmse_increase_mean_usd",
            y="feature",
            error_x="rmse_increase_std_usd",
            orientation="h",
            color="feature_type",
            color_discrete_map={"numeric": CYAN, "categorical": PEACH},
            text=df_imp["rmse_increase_mean_usd"].map(lambda v: f"+${v:,.0f}"),
            labels={
                "rmse_increase_mean_usd": "RMSE Increase When Shuffled (USD)",
                "feature": "Feature",
                "feature_type": "Type",
            },
        )
        fig.update_traces(textposition="outside")
        fig.update_xaxes(tickprefix="$", tickformat=",")
        return _apply_pastel_layout(
            fig,
            title=f"Permutation Feature Importance (Validation RMSE Impact) — {label}",
            height=420,
        )

    df_imp = pd.DataFrame(model_imp["grouped_importance"]).sort_values(
        "importance_pct", ascending=True
    )
    method_label = (
        "Normalized Abs. Linear Coefficient (%)"
        if model_imp.get("method") == "abs_linear_coef"
        else "Impurity / Split Contribution (%)"
    )
    fig = px.bar(
        df_imp,
        x="importance_pct",
        y="feature",
        orientation="h",
        color="feature_type",
        color_discrete_map={"numeric": PINK, "categorical": LAVENDER},
        text=df_imp["importance_pct"].map(lambda v: f"{v:.1f}%"),
        labels={
            "importance_pct": method_label,
            "feature": "Feature",
            "feature_type": "Type",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(ticksuffix="%")
    return _apply_pastel_layout(
        fig,
        title=f"Feature Importance (Top 10 Features) — {label}",
        height=420,
    )


def plot_prediction_distribution(result_df: pd.DataFrame) -> go.Figure:
    """Plot predicted SalePrice distribution for batch inference results."""
    n_rows = len(result_df)
    segment_colors = {
        "Budget (< $130K)": CYAN,
        "Mid-Range ($130K-$200K)": LAVENDER,
        "Upper-Mid ($200K-$300K)": PINK,
        "Luxury (> $300K)": PEACH,
    }
    if n_rows <= 25:
        plot_df = result_df.copy()
        plot_df["Property"] = [
            f"#{i + 1} ({nb})"
            for i, nb in enumerate(plot_df["Neighborhood"].astype(str).tolist())
        ]
        fig = px.bar(
            plot_df,
            x="Property",
            y="Predicted_SalePrice",
            color="Price_Segment",
            color_discrete_map=segment_colors,
            text=plot_df["Predicted_SalePrice"].map(lambda v: f"${v:,.0f}"),
            labels={"Predicted_SalePrice": "Predicted SalePrice (USD)"},
        )
        fig.update_traces(textposition="outside")
        fig.update_yaxes(tickprefix="$", tickformat=",")
        fig.update_xaxes(tickangle=-30)
        return _apply_pastel_layout(
            fig,
            title="Predicted SalePrice by Property",
            height=410,
        )

    fig = px.histogram(
        result_df,
        x="Predicted_SalePrice",
        nbins=25,
        color_discrete_sequence=[PINK],
        labels={"Predicted_SalePrice": "Predicted SalePrice (USD)"},
    )
    fig.update_xaxes(tickprefix="$", tickformat=",")
    fig.update_yaxes(title_text="Property Count")
    return _apply_pastel_layout(
        fig,
        title="Batch Predicted SalePrice Distribution",
        height=390,
    )
