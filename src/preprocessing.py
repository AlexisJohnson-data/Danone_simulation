"""
Data Preprocessing Module
-------------------------
Handles cleaning, transformation, and merging of sensory and consumer data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def clean_sensory(
    df: pd.DataFrame,
    impute_missing: bool = True,
    filter_outliers: bool = False,
    outlier_iqr_factor: float = 1.5
) -> Tuple[pd.DataFrame, dict]:
    """
    Clean sensory dataset.

    Operations:
    - Drop rows with missing key columns (test_id)
    - Clip scores to valid range [1, 9]
    - Optionally impute missing scores with median per attribute
    - Optionally filter outliers using IQR method

    Args:
        df: Raw sensory dataframe
        impute_missing: If True, fill missing scores with attribute median
        filter_outliers: If True, remove outliers based on IQR
        outlier_iqr_factor: IQR multiplier for outlier detection

    Returns:
        Tuple of (cleaned_df, cleaning_report)
    """
    df = df.copy()
    report = {"rows_before": len(df), "actions": []}

    # Drop rows with missing test_id
    n_before = len(df)
    df = df.dropna(subset=["test_id"])
    if len(df) < n_before:
        report["actions"].append(f"Dropped {n_before - len(df)} rows with missing test_id")

    # Clip scores to valid range
    if "score" in df.columns:
        out_of_range = ((df["score"] < 1) | (df["score"] > 9)).sum()
        if out_of_range > 0:
            df["score"] = df["score"].clip(1, 9)
            report["actions"].append(f"Clipped {out_of_range} scores to range [1, 9]")

    # Impute missing scores
    if impute_missing and "score" in df.columns:
        missing_scores = df["score"].isnull().sum()
        if missing_scores > 0:
            # Impute with median per attribute
            df["score"] = df.groupby("attribute")["score"].transform(
                lambda x: x.fillna(x.median())
            )
            # Fallback to global median if still missing
            global_median = df["score"].median()
            df["score"] = df["score"].fillna(global_median)
            report["actions"].append(f"Imputed {missing_scores} missing scores with attribute median")

    # Outlier filtering (optional)
    if filter_outliers and "score" in df.columns:
        n_before = len(df)
        # Per-attribute IQR filtering
        def remove_outliers(group):
            q1 = group["score"].quantile(0.25)
            q3 = group["score"].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - outlier_iqr_factor * iqr
            upper = q3 + outlier_iqr_factor * iqr
            return group[(group["score"] >= lower) & (group["score"] <= upper)]

        df = df.groupby("attribute", group_keys=False).apply(remove_outliers)
        n_removed = n_before - len(df)
        if n_removed > 0:
            report["actions"].append(f"Removed {n_removed} outliers (IQR factor={outlier_iqr_factor})")

    # Remove exact duplicates
    n_before = len(df)
    df = df.drop_duplicates(subset=["test_id", "attribute"], keep="first")
    if len(df) < n_before:
        report["actions"].append(f"Removed {n_before - len(df)} duplicate (test_id, attribute) pairs")

    report["rows_after"] = len(df)
    return df, report


def clean_consumer(
    df: pd.DataFrame,
    impute_missing: bool = True
) -> Tuple[pd.DataFrame, dict]:
    """
    Clean consumer dataset.

    Operations:
    - Drop rows with missing key columns
    - Clip liking scores to valid range [1, 9]
    - Optionally impute missing values

    Args:
        df: Raw consumer dataframe
        impute_missing: If True, fill missing liking with median

    Returns:
        Tuple of (cleaned_df, cleaning_report)
    """
    df = df.copy()
    report = {"rows_before": len(df), "actions": []}

    # Drop rows with missing key columns
    n_before = len(df)
    df = df.dropna(subset=["test_id", "consumer_id"])
    if len(df) < n_before:
        report["actions"].append(f"Dropped {n_before - len(df)} rows with missing keys")

    # Clip liking scores
    if "overall_liking" in df.columns:
        out_of_range = ((df["overall_liking"] < 1) | (df["overall_liking"] > 9)).sum()
        if out_of_range > 0:
            df["overall_liking"] = df["overall_liking"].clip(1, 9)
            report["actions"].append(f"Clipped {out_of_range} liking scores to range [1, 9]")

    # Impute missing liking
    if impute_missing and "overall_liking" in df.columns:
        missing = df["overall_liking"].isnull().sum()
        if missing > 0:
            median_liking = df["overall_liking"].median()
            df["overall_liking"] = df["overall_liking"].fillna(median_liking)
            report["actions"].append(f"Imputed {missing} missing liking scores with median")

    report["rows_after"] = len(df)
    return df, report


def pivot_sensory(df_long: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot sensory data from long to wide format.

    Input: test_id | attribute | score
    Output: test_id | sweetness | acidity | ... (one column per attribute)

    Also preserves prototype and product_id if present.
    """
    # Identify metadata columns to preserve
    meta_cols = ["test_id"]
    for col in ["prototype", "product_id"]:
        if col in df_long.columns:
            meta_cols.append(col)

    # Get unique metadata per test_id
    meta_df = df_long[meta_cols].drop_duplicates(subset=["test_id"])

    # Pivot scores
    pivoted = df_long.pivot_table(
        index="test_id",
        columns="attribute",
        values="score",
        aggfunc="mean"  # In case of duplicates, take mean
    ).reset_index()

    # Merge back metadata
    result = meta_df.merge(pivoted, on="test_id", how="left")

    return result


def merge_datasets(
    sensory_wide: pd.DataFrame,
    consumer_df: pd.DataFrame,
    agg_consumer: bool = True
) -> pd.DataFrame:
    """
    Merge sensory (wide format) with consumer data.

    Args:
        sensory_wide: Pivoted sensory data (1 row per test)
        consumer_df: Consumer evaluations (multiple rows per test)
        agg_consumer: If True, aggregate consumer data to test level

    Returns:
        Merged dataframe ready for analysis
    """
    if agg_consumer:
        # Aggregate consumer data per test_id
        agg_cols = {"overall_liking": "mean"}

        if "purchase_intent" in consumer_df.columns:
            agg_cols["purchase_intent"] = "mean"

        consumer_agg = consumer_df.groupby("test_id").agg(agg_cols).reset_index()

        # Add segment mode if present
        if "segment" in consumer_df.columns:
            segment_mode = consumer_df.groupby("test_id")["segment"].agg(
                lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.iloc[0]
            ).reset_index()
            consumer_agg = consumer_agg.merge(segment_mode, on="test_id", how="left")

        # Add consumer count
        consumer_counts = consumer_df.groupby("test_id").size().reset_index(name="n_consumers")
        consumer_agg = consumer_agg.merge(consumer_counts, on="test_id", how="left")

        merged = sensory_wide.merge(consumer_agg, on="test_id", how="inner")
    else:
        # Keep all consumer rows (for segment-level analysis)
        merged = consumer_df.merge(sensory_wide, on="test_id", how="inner")

    return merged


def prepare_analysis_data(
    sensory_df: pd.DataFrame,
    consumer_df: pd.DataFrame,
    impute_missing: bool = True,
    filter_outliers: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Full preprocessing pipeline: clean, pivot, merge.

    Returns:
        Tuple of (sensory_cleaned, consumer_cleaned, merged_df, full_report)
    """
    sensory_cleaned, sensory_report = clean_sensory(
        sensory_df,
        impute_missing=impute_missing,
        filter_outliers=filter_outliers
    )

    consumer_cleaned, consumer_report = clean_consumer(
        consumer_df,
        impute_missing=impute_missing
    )

    sensory_wide = pivot_sensory(sensory_cleaned)
    merged = merge_datasets(sensory_wide, consumer_cleaned, agg_consumer=True)

    full_report = {
        "sensory": sensory_report,
        "consumer": consumer_report,
        "merged_rows": len(merged)
    }

    return sensory_cleaned, consumer_cleaned, merged, full_report
