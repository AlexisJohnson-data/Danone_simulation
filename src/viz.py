"""
Visualization Module
--------------------
Matplotlib-based plotting functions for the dashboard.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple


def set_style():
    """Set consistent plot style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10


def plot_distribution(
    data: pd.Series,
    title: str = "Distribution",
    xlabel: str = "Value",
    bins: int = 20,
    color: str = "#1f77b4"
) -> plt.Figure:
    """
    Plot histogram with basic statistics overlay.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(data.dropna(), bins=bins, color=color, edgecolor='white', alpha=0.7)
    ax.axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.2f}')
    ax.axvline(data.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {data.median():.2f}')

    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()
    return fig


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "Correlation Matrix"
) -> plt.Figure:
    """
    Plot correlation matrix as heatmap.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(corr_matrix.values, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)

    # Labels
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.index)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
    ax.set_yticklabels(corr_matrix.index)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation')

    # Add correlation values
    for i in range(len(corr_matrix.index)):
        for j in range(len(corr_matrix.columns)):
            val = corr_matrix.iloc[i, j]
            color = 'white' if abs(val) > 0.5 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=8)

    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_target_correlations(
    corr_df: pd.DataFrame,
    target_name: str = "overall_liking"
) -> plt.Figure:
    """
    Plot bar chart of correlations with target variable.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in corr_df['correlation']]

    bars = ax.barh(corr_df['attribute'], corr_df['correlation'], color=colors, edgecolor='white')

    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel(f'Correlation with {target_name}')
    ax.set_ylabel('Attribute')
    ax.set_title(f'Attribute Correlations with {target_name}')

    # Add value labels
    for bar, val in zip(bars, corr_df['correlation']):
        x_pos = val + 0.02 if val >= 0 else val - 0.02
        ha = 'left' if val >= 0 else 'right'
        ax.text(x_pos, bar.get_y() + bar.get_height()/2, f'{val:.2f}',
                va='center', ha=ha, fontsize=9)

    plt.tight_layout()
    return fig


def plot_prototype_comparison(
    proto_stats: pd.DataFrame,
    metric_cols: Optional[List[str]] = None,
    title: str = "Prototype Comparison"
) -> plt.Figure:
    """
    Plot grouped bar chart comparing prototypes.
    """
    set_style()

    if metric_cols is None:
        metric_cols = [c for c in proto_stats.columns if c not in ['n_samples', 'prototype']]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(metric_cols))
    width = 0.8 / len(proto_stats)

    colors = plt.cm.Set2(np.linspace(0, 1, len(proto_stats)))

    for i, (proto, row) in enumerate(proto_stats.iterrows()):
        values = [row[col] for col in metric_cols]
        offset = (i - len(proto_stats)/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=f'Prototype {proto}', color=colors[i])

    ax.set_xlabel('Attribute')
    ax.set_ylabel('Mean Score')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 10)

    plt.tight_layout()
    return fig


def plot_prototype_boxplot(
    df: pd.DataFrame,
    value_col: str = "overall_liking",
    group_col: str = "prototype"
) -> plt.Figure:
    """
    Plot boxplot of values by prototype.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(8, 6))

    groups = df[group_col].unique()
    data = [df[df[group_col] == g][value_col].dropna().values for g in groups]

    bp = ax.boxplot(data, labels=groups, patch_artist=True)

    colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xlabel(group_col.capitalize())
    ax.set_ylabel(value_col.replace('_', ' ').title())
    ax.set_title(f'{value_col.replace("_", " ").title()} by {group_col.capitalize()}')

    plt.tight_layout()
    return fig


def plot_coefficients(
    coef_df: pd.DataFrame,
    title: str = "Preference Drivers (Ridge Coefficients)"
) -> plt.Figure:
    """
    Plot model coefficients as horizontal bar chart.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    # Sort by absolute value
    coef_sorted = coef_df.sort_values('abs_coefficient', ascending=True)

    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in coef_sorted['coefficient']]

    bars = ax.barh(coef_sorted['attribute'], coef_sorted['coefficient'], color=colors, edgecolor='white')

    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Coefficient (standardized)')
    ax.set_ylabel('Attribute')
    ax.set_title(title)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Positive (increases liking)'),
        Patch(facecolor='#e74c3c', label='Negative (decreases liking)')
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "Feature Importance (Random Forest)"
) -> plt.Figure:
    """
    Plot feature importance from tree-based model.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    importance_sorted = importance_df.sort_values('importance', ascending=True)

    ax.barh(importance_sorted['attribute'], importance_sorted['importance'],
            color='#3498db', edgecolor='white')

    ax.set_xlabel('Importance')
    ax.set_ylabel('Attribute')
    ax.set_title(title)

    plt.tight_layout()
    return fig


def plot_cluster_profiles(
    cluster_profiles: pd.DataFrame,
    feature_cols: List[str]
) -> plt.Figure:
    """
    Plot radar/spider chart for cluster profiles.
    """
    set_style()

    # Prepare data for radar chart
    n_clusters = len(cluster_profiles)
    n_features = len(feature_cols)

    angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))

    colors = plt.cm.Set2(np.linspace(0, 1, n_clusters))

    for idx, (cluster, row) in enumerate(cluster_profiles.iterrows()):
        values = [row[col] for col in feature_cols]
        values += values[:1]  # Complete the circle

        ax.plot(angles, values, 'o-', linewidth=2, label=f'Cluster {cluster}', color=colors[idx])
        ax.fill(angles, values, alpha=0.25, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feature_cols)
    ax.set_ylim(0, 9)
    ax.set_title('Cluster Profiles')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    return fig


def plot_segment_comparison(
    segment_stats: pd.DataFrame,
    metric: str = "overall_liking_mean"
) -> plt.Figure:
    """
    Plot bar chart comparing segments on a specific metric.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    if metric not in segment_stats.columns:
        return fig

    segments = segment_stats.index
    values = segment_stats[metric]

    colors = plt.cm.Set2(np.linspace(0, 1, len(segments)))
    bars = ax.bar(segments, values, color=colors, edgecolor='white')

    ax.set_xlabel('Segment')
    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title(f'{metric.replace("_", " ").title()} by Segment')

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    return fig
