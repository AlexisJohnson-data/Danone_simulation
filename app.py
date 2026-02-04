"""
Sensory-Consumer Insights Dashboard
====================================
Streamlit application for analyzing sensory panel and consumer preference data.

This tool supports R&I teams in:
- Managing and validating test data quality
- Exploring relationships between sensory attributes and consumer liking
- Comparing product prototypes
- Identifying preference drivers
- Simulating product optimization scenarios

Author: Alexis (Danone R&I UX Data Scientist Internship Application)
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.data_generation import generate_synthetic_data, get_sample_data_info
from src.validation import run_full_validation
from src.preprocessing import prepare_analysis_data, pivot_sensory, merge_datasets
from src.analysis import (
    compute_basic_stats,
    compute_correlations,
    get_feature_columns,
    fit_ridge,
    fit_random_forest,
    kmeans_cluster,
    segment_analysis,
    prototype_comparison,
    predict_liking
)
from src.viz import (
    plot_distribution,
    plot_correlation_heatmap,
    plot_target_correlations,
    plot_prototype_comparison,
    plot_prototype_boxplot,
    plot_coefficients,
    plot_feature_importance,
    plot_cluster_profiles,
    plot_segment_comparison
)
from src.report import build_markdown_report

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Sensory-Consumer Insights",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "sensory_df": None,
        "consumer_df": None,
        "sensory_cleaned": None,
        "consumer_cleaned": None,
        "merged_df": None,
        "validation_report": None,
        "cleaning_report": None,
        "is_valid": False,
        "ridge_model": None,
        "ridge_metrics": None,
        "ridge_coef": None,
        "rf_model": None,
        "rf_metrics": None,
        "rf_importance": None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

st.sidebar.title("Navigation")

pages = [
    "1. Upload & Quality",
    "2. Overview / EDA",
    "3. Prototype Comparison",
    "4. Drivers (Model)",
    "5. Segments",
    "6. What-if Simulator",
    "7. Export"
]

selected_page = st.sidebar.radio("Go to", pages)

st.sidebar.markdown("---")
st.sidebar.markdown("### Data Status")

if st.session_state.sensory_df is not None:
    st.sidebar.success(f"Sensory: {len(st.session_state.sensory_df)} rows")
else:
    st.sidebar.warning("Sensory: Not loaded")

if st.session_state.consumer_df is not None:
    st.sidebar.success(f"Consumer: {len(st.session_state.consumer_df)} rows")
else:
    st.sidebar.warning("Consumer: Not loaded")

if st.session_state.merged_df is not None:
    st.sidebar.success(f"Merged: {len(st.session_state.merged_df)} rows")


# =============================================================================
# PAGE 1: UPLOAD & QUALITY
# =============================================================================

def page_upload_quality():
    st.title("1. Data Upload & Quality Checks")

    st.markdown("""
    Upload your sensory and consumer CSV files, or generate synthetic sample data
    to explore the tool's capabilities.
    """)

    # Data source selection
    data_source = st.radio(
        "Select data source",
        ["Upload CSV files", "Generate sample data"],
        horizontal=True
    )

    if data_source == "Upload CSV files":
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Sensory Data (long format)")
            st.caption("Required columns: test_id, attribute, score")
            sensory_file = st.file_uploader("Upload sensory.csv", type="csv", key="sensory_upload")

            if sensory_file is not None:
                st.session_state.sensory_df = pd.read_csv(sensory_file)
                st.success(f"Loaded {len(st.session_state.sensory_df)} rows")

        with col2:
            st.subheader("Consumer Data")
            st.caption("Required columns: test_id, consumer_id, overall_liking")
            consumer_file = st.file_uploader("Upload consumer.csv", type="csv", key="consumer_upload")

            if consumer_file is not None:
                st.session_state.consumer_df = pd.read_csv(consumer_file)
                st.success(f"Loaded {len(st.session_state.consumer_df)} rows")

    else:
        st.subheader("Generate Sample Data")

        col1, col2, col3 = st.columns(3)
        with col1:
            n_tests = st.slider("Number of tests", 50, 500, 200)
        with col2:
            n_consumers = st.slider("Consumers per test", 2, 10, 4)
        with col3:
            seed = st.number_input("Random seed", value=42)

        if st.button("Generate Data", type="primary"):
            with st.spinner("Generating realistic synthetic data..."):
                sensory_df, consumer_df = generate_synthetic_data(
                    n_tests=n_tests,
                    n_consumers_per_test=n_consumers,
                    seed=int(seed)
                )
                st.session_state.sensory_df = sensory_df
                st.session_state.consumer_df = consumer_df

            st.success("Data generated successfully!")

            # Show sample data info
            info = get_sample_data_info()
            with st.expander("About the generated data"):
                st.markdown("**Attributes evaluated:**")
                st.write(info["attributes"])
                st.markdown("**Liking drivers (built into data):**")
                for attr, effect in info["liking_drivers"].items():
                    st.write(f"- {attr}: {effect}")
                st.markdown("**Prototype profiles:**")
                for proto, desc in info["prototype_profiles"].items():
                    st.write(f"- **{proto}**: {desc}")

    # Data preview
    st.markdown("---")
    st.subheader("Data Preview")

    if st.session_state.sensory_df is not None:
        with st.expander("Sensory Data (first 10 rows)"):
            st.dataframe(st.session_state.sensory_df.head(10))

    if st.session_state.consumer_df is not None:
        with st.expander("Consumer Data (first 10 rows)"):
            st.dataframe(st.session_state.consumer_df.head(10))

    # Validation
    st.markdown("---")
    st.subheader("Data Quality Validation")

    if st.session_state.sensory_df is not None and st.session_state.consumer_df is not None:
        if st.button("Run Validation", type="primary"):
            with st.spinner("Validating data quality..."):
                report, is_valid = run_full_validation(
                    st.session_state.sensory_df,
                    st.session_state.consumer_df
                )
                st.session_state.validation_report = report
                st.session_state.is_valid = is_valid

        if st.session_state.validation_report is not None:
            report = st.session_state.validation_report

            # Display validation results
            for dataset_name, ds_report in report.items():
                st.markdown(f"### {dataset_name.capitalize()} Dataset")

                # Errors
                if ds_report.get("errors"):
                    for error in ds_report["errors"]:
                        st.error(f"ERROR: {error}")

                # Warnings
                if ds_report.get("warnings"):
                    for warning in ds_report["warnings"]:
                        st.warning(f"WARNING: {warning}")

                # Stats
                if ds_report.get("stats"):
                    with st.expander(f"{dataset_name.capitalize()} Statistics"):
                        stats = ds_report["stats"]
                        col1, col2 = st.columns(2)
                        for i, (key, value) in enumerate(stats.items()):
                            if not isinstance(value, (list, dict)):
                                if i % 2 == 0:
                                    col1.metric(key, f"{value:.2f}" if isinstance(value, float) else value)
                                else:
                                    col2.metric(key, f"{value:.2f}" if isinstance(value, float) else value)

            # Cleaning options
            if st.session_state.is_valid:
                st.success("Validation passed! Data can be processed.")

                st.markdown("### Cleaning Options")
                col1, col2 = st.columns(2)
                with col1:
                    impute_missing = st.checkbox("Impute missing values", value=True)
                with col2:
                    filter_outliers = st.checkbox("Filter outliers (IQR)", value=False)

                if st.button("Clean & Prepare Data", type="primary"):
                    with st.spinner("Cleaning and merging data..."):
                        sensory_cleaned, consumer_cleaned, merged, clean_report = prepare_analysis_data(
                            st.session_state.sensory_df,
                            st.session_state.consumer_df,
                            impute_missing=impute_missing,
                            filter_outliers=filter_outliers
                        )
                        st.session_state.sensory_cleaned = sensory_cleaned
                        st.session_state.consumer_cleaned = consumer_cleaned
                        st.session_state.merged_df = merged
                        st.session_state.cleaning_report = clean_report

                    st.success(f"Data prepared! Merged dataset has {len(merged)} rows.")

                    # Display cleaning actions
                    for ds_name, ds_report in clean_report.items():
                        if isinstance(ds_report, dict) and ds_report.get("actions"):
                            st.info(f"**{ds_name.capitalize()}:** {', '.join(ds_report['actions'])}")

            else:
                st.error("Validation failed. Please fix the errors above before proceeding.")

    else:
        st.info("Please upload or generate data to run validation.")


# =============================================================================
# PAGE 2: OVERVIEW / EDA
# =============================================================================

def page_eda():
    st.title("2. Exploratory Data Analysis")

    if st.session_state.merged_df is None:
        st.warning("Please complete data upload and cleaning first (Page 1).")
        return

    df = st.session_state.merged_df
    feature_cols = get_feature_columns(df)

    # Basic stats
    st.subheader("Descriptive Statistics")
    stats = compute_basic_stats(df)
    st.dataframe(stats)

    # Distributions
    st.subheader("Distributions")

    col1, col2 = st.columns(2)

    with col1:
        selected_var = st.selectbox(
            "Select variable",
            ["overall_liking"] + feature_cols
        )
        if selected_var in df.columns:
            fig = plot_distribution(
                df[selected_var],
                title=f"Distribution of {selected_var}",
                xlabel=selected_var
            )
            st.pyplot(fig)

    with col2:
        if "prototype" in df.columns:
            fig = plot_prototype_boxplot(df, "overall_liking", "prototype")
            st.pyplot(fig)

    # Correlations
    st.subheader("Correlations")

    corr_matrix, target_corr = compute_correlations(df, "overall_liking", feature_cols)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("#### Correlation Matrix")
        fig = plot_correlation_heatmap(corr_matrix)
        st.pyplot(fig)

    with col2:
        st.markdown("#### Top Correlations with Liking")
        st.dataframe(target_corr.round(3))

        fig = plot_target_correlations(target_corr)
        st.pyplot(fig)


# =============================================================================
# PAGE 3: PROTOTYPE COMPARISON
# =============================================================================

def page_prototype():
    st.title("3. Prototype Comparison")

    if st.session_state.merged_df is None:
        st.warning("Please complete data upload and cleaning first (Page 1).")
        return

    df = st.session_state.merged_df

    if "prototype" not in df.columns:
        st.warning("No 'prototype' column found in the data.")
        return

    feature_cols = get_feature_columns(df)
    proto_stats = prototype_comparison(df)

    st.subheader("Mean Scores by Prototype")
    st.dataframe(proto_stats.style.highlight_max(axis=0, color='lightgreen'))

    # Overall liking comparison
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Overall Liking by Prototype")
        fig = plot_prototype_boxplot(df, "overall_liking", "prototype")
        st.pyplot(fig)

    with col2:
        st.subheader("Sensory Profile Comparison")
        fig = plot_prototype_comparison(proto_stats, feature_cols)
        st.pyplot(fig)

    # Statistical summary
    st.subheader("Key Insights")

    if "overall_liking" in proto_stats.columns:
        best_proto = proto_stats["overall_liking"].idxmax()
        worst_proto = proto_stats["overall_liking"].idxmin()
        best_score = proto_stats.loc[best_proto, "overall_liking"]
        worst_score = proto_stats.loc[worst_proto, "overall_liking"]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Best Prototype", best_proto, f"{best_score:.2f} liking")

        with col2:
            st.metric("Lowest Prototype", worst_proto, f"{worst_score:.2f} liking")

        with col3:
            st.metric("Score Gap", f"{best_score - worst_score:.2f}")

        # Attribute differences
        st.subheader("What differentiates prototypes?")

        for attr in feature_cols:
            if attr in proto_stats.columns:
                attr_range = proto_stats[attr].max() - proto_stats[attr].min()
                if attr_range > 1:  # Meaningful difference
                    best_attr_proto = proto_stats[attr].idxmax()
                    st.write(f"- **{attr}**: Highest in Prototype {best_attr_proto} ({proto_stats[attr].max():.2f} vs {proto_stats[attr].min():.2f})")


# =============================================================================
# PAGE 4: DRIVERS (MODEL)
# =============================================================================

def page_drivers():
    st.title("4. Preference Drivers Analysis")

    if st.session_state.merged_df is None:
        st.warning("Please complete data upload and cleaning first (Page 1).")
        return

    df = st.session_state.merged_df
    feature_cols = get_feature_columns(df)

    st.markdown("""
    This analysis identifies which sensory attributes most strongly influence consumer liking.
    **Positive coefficients** indicate attributes that increase liking when higher.
    **Negative coefficients** indicate attributes that decrease liking when higher.
    """)

    # Model selection
    model_type = st.radio("Select model type", ["Ridge Regression", "Random Forest"], horizontal=True)

    col1, col2 = st.columns(2)
    with col1:
        test_size = st.slider("Test set size", 0.1, 0.4, 0.2)
    with col2:
        random_state = st.number_input("Random state", value=42)

    if st.button("Fit Model", type="primary"):
        with st.spinner("Training model..."):
            if model_type == "Ridge Regression":
                model, metrics, coef_df = fit_ridge(
                    df, "overall_liking", feature_cols,
                    test_size=test_size, random_state=int(random_state)
                )
                st.session_state.ridge_model = model
                st.session_state.ridge_metrics = metrics
                st.session_state.ridge_coef = coef_df
            else:
                model, metrics, importance_df = fit_random_forest(
                    df, "overall_liking", feature_cols,
                    test_size=test_size, random_state=int(random_state)
                )
                st.session_state.rf_model = model
                st.session_state.rf_metrics = metrics
                st.session_state.rf_importance = importance_df

        st.success("Model trained successfully!")

    # Display results
    if model_type == "Ridge Regression" and st.session_state.ridge_metrics is not None:
        metrics = st.session_state.ridge_metrics
        coef_df = st.session_state.ridge_coef

        st.subheader("Model Performance")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² (train)", f"{metrics['r2_train']:.3f}")
        with col2:
            st.metric("R² (test)", f"{metrics['r2_test']:.3f}")
        with col3:
            st.metric("MAE (test)", f"{metrics['mae_test']:.3f}")

        st.subheader("Preference Drivers")
        col1, col2 = st.columns([2, 1])

        with col1:
            fig = plot_coefficients(coef_df)
            st.pyplot(fig)

        with col2:
            st.markdown("#### Coefficient Table")
            st.dataframe(coef_df[["attribute", "coefficient", "direction"]].round(3))

        # Interpretation
        st.subheader("Key Findings")
        top_positive = coef_df[coef_df["coefficient"] > 0].head(2)
        top_negative = coef_df[coef_df["coefficient"] < 0].head(1)

        if not top_positive.empty:
            st.success(f"**Positive drivers:** Increasing {', '.join(top_positive['attribute'].tolist())} tends to increase liking.")
        if not top_negative.empty:
            st.error(f"**Negative driver:** Increasing {', '.join(top_negative['attribute'].tolist())} tends to decrease liking.")

    elif model_type == "Random Forest" and st.session_state.rf_metrics is not None:
        metrics = st.session_state.rf_metrics
        importance_df = st.session_state.rf_importance

        st.subheader("Model Performance")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R² (train)", f"{metrics['r2_train']:.3f}")
        with col2:
            st.metric("R² (test)", f"{metrics['r2_test']:.3f}")
        with col3:
            st.metric("MAE (test)", f"{metrics['mae_test']:.3f}")

        st.subheader("Feature Importance")
        col1, col2 = st.columns([2, 1])

        with col1:
            fig = plot_feature_importance(importance_df)
            st.pyplot(fig)

        with col2:
            st.markdown("#### Importance Table")
            st.dataframe(importance_df.round(3))


# =============================================================================
# PAGE 5: SEGMENTS
# =============================================================================

def page_segments():
    st.title("5. Consumer Segmentation")

    if st.session_state.merged_df is None:
        st.warning("Please complete data upload and cleaning first (Page 1).")
        return

    df = st.session_state.merged_df
    feature_cols = get_feature_columns(df)

    # Check if segment column exists
    has_segments = "segment" in df.columns

    if has_segments:
        st.subheader("Analysis by Existing Segments")

        seg_stats = segment_analysis(df)
        st.dataframe(seg_stats.round(2))

        # Visualization
        if "overall_liking_mean" in seg_stats.columns:
            fig = plot_segment_comparison(seg_stats, "overall_liking_mean")
            st.pyplot(fig)

    st.markdown("---")
    st.subheader("K-Means Clustering")

    st.markdown("Discover natural groupings in the data based on sensory preferences.")

    k = st.slider("Number of clusters (k)", 2, 6, 3)

    if st.button("Run Clustering", type="primary"):
        with st.spinner("Clustering..."):
            df_clustered, cluster_profiles = kmeans_cluster(df, k=k, feature_cols=feature_cols)

        st.success(f"Created {k} clusters")

        st.subheader("Cluster Profiles")
        st.dataframe(cluster_profiles.round(2))

        # Radar chart
        if len(feature_cols) >= 3:
            fig = plot_cluster_profiles(cluster_profiles, feature_cols)
            st.pyplot(fig)

        # Cluster interpretation
        st.subheader("Cluster Interpretation")
        for cluster_id in range(k):
            profile = cluster_profiles.loc[cluster_id]
            n_samples = int(profile.get("n_samples", 0))

            # Find distinctive attributes
            mean_values = df[feature_cols].mean()
            distinctive = []
            for attr in feature_cols:
                if attr in profile.index:
                    diff = profile[attr] - mean_values[attr]
                    if abs(diff) > 0.5:
                        direction = "high" if diff > 0 else "low"
                        distinctive.append(f"{direction} {attr}")

            st.write(f"**Cluster {cluster_id}** ({n_samples} samples): {', '.join(distinctive[:3]) if distinctive else 'balanced profile'}")


# =============================================================================
# PAGE 6: WHAT-IF SIMULATOR
# =============================================================================

def page_whatif():
    st.title("6. What-If Simulator")

    if st.session_state.ridge_model is None:
        st.warning("Please train a Ridge model first (Page 4).")
        return

    model = st.session_state.ridge_model
    df = st.session_state.merged_df
    feature_cols = model.feature_names_

    st.markdown("""
    Simulate how changing sensory attributes would affect predicted consumer liking.
    Adjust the sliders below to explore different product formulations.
    """)

    # Baseline selection
    st.subheader("Baseline Selection")

    col1, col2 = st.columns(2)

    with col1:
        if "prototype" in df.columns:
            prototypes = ["All"] + df["prototype"].unique().tolist()
            selected_proto = st.selectbox("Filter by prototype", prototypes)
        else:
            selected_proto = "All"

    with col2:
        if "segment" in df.columns:
            segments = ["All"] + df["segment"].unique().tolist()
            selected_segment = st.selectbox("Filter by segment", segments)
        else:
            selected_segment = "All"

    # Filter data for baseline
    baseline_df = df.copy()
    if selected_proto != "All" and "prototype" in df.columns:
        baseline_df = baseline_df[baseline_df["prototype"] == selected_proto]
    if selected_segment != "All" and "segment" in df.columns:
        baseline_df = baseline_df[baseline_df["segment"] == selected_segment]

    baseline_values = {col: baseline_df[col].mean() for col in feature_cols}
    baseline_liking = baseline_df["overall_liking"].mean() if "overall_liking" in baseline_df.columns else 5.0

    # Attribute sliders
    st.subheader("Adjust Attributes")

    slider_values = {}
    cols = st.columns(min(4, len(feature_cols)))

    for i, attr in enumerate(feature_cols):
        col = cols[i % len(cols)]
        with col:
            slider_values[attr] = st.slider(
                attr.capitalize(),
                min_value=1.0,
                max_value=9.0,
                value=float(baseline_values[attr]),
                step=0.1,
                key=f"slider_{attr}"
            )

    # Prediction
    predicted_liking = predict_liking(model, slider_values)
    delta = predicted_liking - baseline_liking

    st.markdown("---")
    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Baseline Liking", f"{baseline_liking:.2f}")

    with col2:
        st.metric("Predicted Liking", f"{predicted_liking:.2f}", f"{delta:+.2f}")

    with col3:
        if delta > 0.3:
            st.success("Significant improvement expected")
        elif delta < -0.3:
            st.error("Expected decrease in liking")
        else:
            st.info("Minimal change expected")

    # Changes summary
    st.subheader("Changes Made")
    changes = []
    for attr in feature_cols:
        diff = slider_values[attr] - baseline_values[attr]
        if abs(diff) > 0.1:
            direction = "increased" if diff > 0 else "decreased"
            changes.append(f"- **{attr}**: {direction} by {abs(diff):.1f} points")

    if changes:
        st.markdown("\n".join(changes))
    else:
        st.info("No significant changes from baseline")

    # Interpretation
    st.subheader("Interpretation")
    if delta > 0:
        st.markdown(f"""
        Based on the model, this formulation is expected to achieve a **{delta:.2f} point higher**
        liking score compared to the baseline ({baseline_liking:.2f} → {predicted_liking:.2f}).
        """)
    else:
        st.markdown(f"""
        Based on the model, this formulation is expected to achieve a **{abs(delta):.2f} point lower**
        liking score compared to the baseline ({baseline_liking:.2f} → {predicted_liking:.2f}).
        """)


# =============================================================================
# PAGE 7: EXPORT
# =============================================================================

def page_export():
    st.title("7. Export Data & Report")

    st.markdown("Download cleaned datasets and analysis reports.")

    # Data exports
    st.subheader("Data Downloads")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.session_state.sensory_cleaned is not None:
            csv = st.session_state.sensory_cleaned.to_csv(index=False)
            st.download_button(
                label="Download Sensory (cleaned)",
                data=csv,
                file_name="sensory_cleaned.csv",
                mime="text/csv"
            )
        else:
            st.info("Sensory data not cleaned yet")

    with col2:
        if st.session_state.consumer_cleaned is not None:
            csv = st.session_state.consumer_cleaned.to_csv(index=False)
            st.download_button(
                label="Download Consumer (cleaned)",
                data=csv,
                file_name="consumer_cleaned.csv",
                mime="text/csv"
            )
        else:
            st.info("Consumer data not cleaned yet")

    with col3:
        if st.session_state.merged_df is not None:
            csv = st.session_state.merged_df.to_csv(index=False)
            st.download_button(
                label="Download Merged Dataset",
                data=csv,
                file_name="merged_dataset.csv",
                mime="text/csv"
            )
        else:
            st.info("Merged data not available yet")

    st.markdown("---")

    # Report generation
    st.subheader("Analysis Report")

    if st.button("Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            # Prepare report data
            basic_stats = None
            target_corr = None
            proto_stats = None

            if st.session_state.merged_df is not None:
                df = st.session_state.merged_df
                basic_stats = compute_basic_stats(df)
                _, target_corr = compute_correlations(df)
                if "prototype" in df.columns:
                    proto_stats = prototype_comparison(df)

            report = build_markdown_report(
                validation_report=st.session_state.validation_report,
                cleaning_report=st.session_state.cleaning_report,
                basic_stats=basic_stats,
                target_corr=target_corr,
                model_metrics=st.session_state.ridge_metrics,
                coef_df=st.session_state.ridge_coef,
                proto_stats=proto_stats
            )

            st.download_button(
                label="Download Report (Markdown)",
                data=report,
                file_name="analysis_report.md",
                mime="text/markdown"
            )

            # Preview
            with st.expander("Report Preview"):
                st.markdown(report)


# =============================================================================
# MAIN ROUTING
# =============================================================================

if selected_page == "1. Upload & Quality":
    page_upload_quality()
elif selected_page == "2. Overview / EDA":
    page_eda()
elif selected_page == "3. Prototype Comparison":
    page_prototype()
elif selected_page == "4. Drivers (Model)":
    page_drivers()
elif selected_page == "5. Segments":
    page_segments()
elif selected_page == "6. What-if Simulator":
    page_whatif()
elif selected_page == "7. Export":
    page_export()


# =============================================================================
# FOOTER
# =============================================================================

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <small>
    Developed for Danone R&I<br>
    UX Data Scientist Internship Application
    </small>
    """,
    unsafe_allow_html=True
)
