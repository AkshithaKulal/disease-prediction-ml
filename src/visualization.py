"""
visualization.py - EDA and evaluation visualizations (Plotly + Matplotlib/Seaborn).

All chart functions return Plotly Figure objects so they can be rendered
directly in Streamlit via st.plotly_chart().
"""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import seaborn as sns
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server environments
import matplotlib.pyplot as plt

from src.utils import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────
PALETTE = px.colors.qualitative.Set2


# ─────────────────────────────────────────────
# Missing-value heatmap
# ─────────────────────────────────────────────


def plot_missing_values(df: pd.DataFrame) -> go.Figure:
    """
    Render a heatmap of missing values.

    Args:
        df: DataFrame to inspect.

    Returns:
        Plotly Figure.
    """
    missing = df.isnull().astype(int)
    fig = px.imshow(
        missing,
        labels={"x": "Features", "y": "Samples", "color": "Missing"},
        color_continuous_scale=["#0d6efd", "#dc3545"],
        title="Missing Value Heatmap",
        aspect="auto",
    )
    fig.update_layout(coloraxis_showscale=True)
    return fig


# ─────────────────────────────────────────────
# Correlation heatmap
# ─────────────────────────────────────────────


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Correlation heatmap for numeric features.

    Args:
        df: DataFrame with numeric columns.

    Returns:
        Plotly Figure.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Heatmap",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return fig


# ─────────────────────────────────────────────
# Target (class) distribution
# ─────────────────────────────────────────────


def plot_class_distribution(df: pd.DataFrame, target_col: str) -> go.Figure:
    """
    Bar chart of target class distribution.

    Args:
        df:         DataFrame.
        target_col: Name of the target column.

    Returns:
        Plotly Figure.
    """
    counts = df[target_col].value_counts().reset_index()
    counts.columns = [target_col, "Count"]

    fig = px.bar(
        counts,
        x=target_col,
        y="Count",
        color=target_col,
        text="Count",
        title="Disease Class Distribution",
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(textposition="outside")
    return fig


# ─────────────────────────────────────────────
# Feature distributions (histogram grid)
# ─────────────────────────────────────────────


def plot_feature_distributions(
    df: pd.DataFrame,
    target_col: str,
    max_features: int = 12,
) -> go.Figure:
    """
    Faceted histograms for numeric features coloured by target class.

    Args:
        df:           DataFrame.
        target_col:   Target column name.
        max_features: Cap on number of features shown.

    Returns:
        Plotly Figure.
    """
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != target_col
    ][:max_features]

    n_cols = 3
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=numeric_cols)

    df_plot = df.copy()
    df_plot[target_col] = df_plot[target_col].astype(str)

    for idx, col in enumerate(numeric_cols):
        row = idx // n_cols + 1
        col_idx = idx % n_cols + 1
        for cls in sorted(df_plot[target_col].unique()):
            subset = df_plot[df_plot[target_col] == cls][col].dropna()
            fig.add_trace(
                go.Histogram(x=subset, name=f"Class {cls}", legendgroup=cls,
                             showlegend=(idx == 0),
                             marker_color=PALETTE[int(cls) % len(PALETTE)],
                             opacity=0.7),
                row=row, col=col_idx,
            )
    fig.update_layout(
        height=280 * n_rows,
        title_text="Feature Distributions by Class",
        barmode="overlay",
    )
    return fig


# ─────────────────────────────────────────────
# Box plots
# ─────────────────────────────────────────────


def plot_box_plots(
    df: pd.DataFrame,
    target_col: str,
    max_features: int = 12,
) -> go.Figure:
    """
    Box plots for numeric features grouped by target class.

    Args:
        df:           DataFrame.
        target_col:   Target column name.
        max_features: Cap on number of features shown.

    Returns:
        Plotly Figure.
    """
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != target_col
    ][:max_features]

    df_melt = df[numeric_cols + [target_col]].melt(
        id_vars=target_col, var_name="Feature", value_name="Value"
    )
    df_melt[target_col] = df_melt[target_col].astype(str)

    fig = px.box(
        df_melt,
        x="Feature",
        y="Value",
        color=target_col,
        title="Feature Box Plots by Class",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(xaxis_tickangle=-45)
    return fig


# ─────────────────────────────────────────────
# Outlier detection (IQR)
# ─────────────────────────────────────────────


def plot_outlier_detection(df: pd.DataFrame, target_col: str) -> go.Figure:
    """
    Violin plot to visualise outliers per feature.

    Args:
        df:         DataFrame.
        target_col: Target column name.

    Returns:
        Plotly Figure.
    """
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != target_col
    ]
    df_melt = df[numeric_cols].melt(var_name="Feature", value_name="Value")

    fig = px.violin(
        df_melt,
        x="Feature",
        y="Value",
        box=True,
        points="outliers",
        title="Outlier Detection — Violin Plot",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(xaxis_tickangle=-45)
    return fig


# ─────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[list[str]] = None,
) -> go.Figure:
    """
    Render a confusion matrix as an annotated heatmap.

    Args:
        cm:           2-D confusion matrix array.
        class_names:  Optional list of class label strings.

    Returns:
        Plotly Figure.
    """
    labels = class_names or [str(i) for i in range(cm.shape[0])]
    fig = ff.create_annotated_heatmap(
        z=cm,
        x=[f"Predicted: {l}" for l in labels],
        y=[f"Actual: {l}" for l in labels],
        colorscale="Blues",
        showscale=True,
    )
    fig.update_layout(title="Confusion Matrix")
    return fig


# ─────────────────────────────────────────────
# ROC curve
# ─────────────────────────────────────────────


def plot_roc_curve(y_test: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    """
    Plot a ROC curve.

    Args:
        y_test: True labels.
        y_prob: Predicted probabilities for the positive class.

    Returns:
        Plotly Figure.
    """
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                             name=f"AUC = {roc_auc:.3f}",
                             line=dict(color="#0d6efd", width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             name="Random",
                             line=dict(color="grey", dash="dash")))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return fig


# ─────────────────────────────────────────────
# Model comparison bar chart
# ─────────────────────────────────────────────


def plot_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Grouped bar chart comparing model metrics.

    Args:
        comparison_df: DataFrame with models as index and metric columns.

    Returns:
        Plotly Figure.
    """
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    available = [m for m in metrics if m in comparison_df.columns]
    df_plot = comparison_df[available].reset_index()

    fig = px.bar(
        df_plot.melt(id_vars="Model", value_vars=available,
                     var_name="Metric", value_name="Score"),
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model Performance Comparison",
        color_discrete_sequence=PALETTE,
        text_auto=".3f",
    )
    fig.update_layout(xaxis_tickangle=-15, yaxis_range=[0, 1.05])
    return fig


# ─────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────


def plot_feature_importance(
    model,
    feature_names: list[str],
    top_n: int = 15,
) -> Optional[go.Figure]:
    """
    Bar chart of feature importances (tree-based) or coefficients (linear).

    Args:
        model:         Trained estimator.
        feature_names: List of feature names.
        top_n:         Number of top features to display.

    Returns:
        Plotly Figure, or None if the model has no importance attribute.
    """
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).flatten()

    if importances is None:
        return None

    idx = np.argsort(importances)[::-1][:top_n]
    fig = px.bar(
        x=importances[idx],
        y=np.array(feature_names)[idx],
        orientation="h",
        labels={"x": "Importance", "y": "Feature"},
        title=f"Top {top_n} Feature Importances",
        color=importances[idx],
        color_continuous_scale="Blues",
    )
    fig.update_layout(yaxis={"autorange": "reversed"})
    return fig
