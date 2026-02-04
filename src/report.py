"""
Report Generation Module
------------------------
Generates markdown reports summarizing analysis results.
"""

from typing import Dict, Any, Optional
import pandas as pd
from datetime import datetime


def build_quality_report_section(validation_report: Dict[str, Any]) -> str:
    """Generate markdown section for data quality report."""
    lines = ["## Data Quality Report\n"]

    for dataset_name, report in validation_report.items():
        lines.append(f"### {dataset_name.capitalize()} Dataset\n")

        if report.get("errors"):
            lines.append("**Errors:**")
            for error in report["errors"]:
                lines.append(f"- {error}")
            lines.append("")

        if report.get("warnings"):
            lines.append("**Warnings:**")
            for warning in report["warnings"]:
                lines.append(f"- {warning}")
            lines.append("")

        if report.get("stats"):
            lines.append("**Statistics:**")
            for key, value in report["stats"].items():
                if not isinstance(value, (list, dict)):
                    lines.append(f"- {key}: {value}")
            lines.append("")

    return "\n".join(lines)


def build_cleaning_report_section(cleaning_report: Dict[str, Any]) -> str:
    """Generate markdown section for cleaning operations."""
    lines = ["## Data Cleaning Summary\n"]

    for dataset_name, report in cleaning_report.items():
        if dataset_name == "merged_rows":
            lines.append(f"**Final merged dataset:** {report} rows\n")
            continue

        if isinstance(report, dict):
            lines.append(f"### {dataset_name.capitalize()}\n")
            lines.append(f"- Rows before: {report.get('rows_before', 'N/A')}")
            lines.append(f"- Rows after: {report.get('rows_after', 'N/A')}")

            if report.get("actions"):
                lines.append("\n**Actions performed:**")
                for action in report["actions"]:
                    lines.append(f"- {action}")
            lines.append("")

    return "\n".join(lines)


def build_eda_section(
    basic_stats: pd.DataFrame,
    target_corr: pd.DataFrame
) -> str:
    """Generate markdown section for exploratory data analysis."""
    lines = ["## Exploratory Data Analysis\n"]

    lines.append("### Descriptive Statistics\n")
    lines.append(basic_stats.to_markdown())
    lines.append("")

    if not target_corr.empty:
        lines.append("### Top Correlations with Overall Liking\n")
        lines.append(target_corr.head(5).to_markdown(index=False))
        lines.append("")

    return "\n".join(lines)


def build_drivers_section(
    model_metrics: Dict[str, float],
    coef_df: pd.DataFrame,
    model_type: str = "Ridge"
) -> str:
    """Generate markdown section for driver analysis."""
    lines = [f"## Preference Drivers ({model_type} Model)\n"]

    lines.append("### Model Performance\n")
    lines.append(f"- R² (train): {model_metrics.get('r2_train', 0):.3f}")
    lines.append(f"- R² (test): {model_metrics.get('r2_test', 0):.3f}")
    lines.append(f"- MAE (test): {model_metrics.get('mae_test', 0):.3f}")
    lines.append("")

    lines.append("### Top Drivers\n")

    # Positive drivers
    positive = coef_df[coef_df["coefficient"] > 0].head(3)
    if not positive.empty:
        lines.append("**Positive drivers (increase liking):**")
        for _, row in positive.iterrows():
            lines.append(f"- {row['attribute']}: {row['coefficient']:.3f}")
        lines.append("")

    # Negative drivers
    negative = coef_df[coef_df["coefficient"] < 0].head(3)
    if not negative.empty:
        lines.append("**Negative drivers (decrease liking):**")
        for _, row in negative.iterrows():
            lines.append(f"- {row['attribute']}: {row['coefficient']:.3f}")
        lines.append("")

    return "\n".join(lines)


def build_prototype_section(proto_stats: pd.DataFrame) -> str:
    """Generate markdown section for prototype comparison."""
    lines = ["## Prototype Comparison\n"]

    if proto_stats.empty:
        lines.append("No prototype data available.\n")
        return "\n".join(lines)

    lines.append("### Mean Scores by Prototype\n")
    lines.append(proto_stats.to_markdown())
    lines.append("")

    # Highlight best performing prototype
    if "overall_liking" in proto_stats.columns:
        best_proto = proto_stats["overall_liking"].idxmax()
        best_score = proto_stats.loc[best_proto, "overall_liking"]
        lines.append(f"\n**Best performing prototype:** {best_proto} (liking = {best_score:.2f})")
        lines.append("")

    return "\n".join(lines)


def build_markdown_report(
    validation_report: Optional[Dict[str, Any]] = None,
    cleaning_report: Optional[Dict[str, Any]] = None,
    basic_stats: Optional[pd.DataFrame] = None,
    target_corr: Optional[pd.DataFrame] = None,
    model_metrics: Optional[Dict[str, float]] = None,
    coef_df: Optional[pd.DataFrame] = None,
    proto_stats: Optional[pd.DataFrame] = None,
    title: str = "Sensory-Consumer Insights Report"
) -> str:
    """
    Build complete markdown report combining all analysis sections.

    Returns:
        Complete markdown report as string
    """
    lines = [f"# {title}\n"]
    lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")
    lines.append("---\n")

    # Executive Summary
    lines.append("## Executive Summary\n")

    if model_metrics and coef_df is not None and not coef_df.empty:
        top_positive = coef_df[coef_df["coefficient"] > 0].head(2)["attribute"].tolist()
        top_negative = coef_df[coef_df["coefficient"] < 0].head(1)["attribute"].tolist()

        lines.append(f"The analysis identifies key drivers of consumer preference:")
        if top_positive:
            lines.append(f"- **Key positive drivers:** {', '.join(top_positive)}")
        if top_negative:
            lines.append(f"- **Key negative driver:** {', '.join(top_negative)}")
        lines.append(f"- **Model predictive accuracy (R²):** {model_metrics.get('r2_test', 0):.1%}")
        lines.append("")

    if proto_stats is not None and not proto_stats.empty and "overall_liking" in proto_stats.columns:
        best_proto = proto_stats["overall_liking"].idxmax()
        lines.append(f"- **Recommended prototype:** {best_proto}")
        lines.append("")

    lines.append("---\n")

    # Add sections if data is available
    if validation_report:
        lines.append(build_quality_report_section(validation_report))
        lines.append("---\n")

    if cleaning_report:
        lines.append(build_cleaning_report_section(cleaning_report))
        lines.append("---\n")

    if basic_stats is not None and not basic_stats.empty:
        lines.append(build_eda_section(
            basic_stats,
            target_corr if target_corr is not None else pd.DataFrame()
        ))
        lines.append("---\n")

    if proto_stats is not None and not proto_stats.empty:
        lines.append(build_prototype_section(proto_stats))
        lines.append("---\n")

    if model_metrics and coef_df is not None and not coef_df.empty:
        lines.append(build_drivers_section(model_metrics, coef_df))
        lines.append("---\n")

    # Footer
    lines.append("\n*Report generated by Sensory-Consumer Insights Dashboard*")

    return "\n".join(lines)
