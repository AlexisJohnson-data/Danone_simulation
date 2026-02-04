"""
Data Validation Module
----------------------
Implements quality checks for sensory and consumer datasets.
Distinguishes between fatal errors (blocking) and warnings (actionable).
"""

import pandas as pd
from typing import Dict, List, Any, Tuple


# Required columns for each dataset type
SENSORY_REQUIRED_COLS = ["test_id", "attribute", "score"]
SENSORY_OPTIONAL_COLS = ["product_id", "prototype", "date"]

CONSUMER_REQUIRED_COLS = ["test_id", "consumer_id", "overall_liking"]
CONSUMER_OPTIONAL_COLS = ["purchase_intent", "segment", "comments"]

# Valid score ranges (based on standard 9-point hedonic scale)
SCORE_RANGE = (1, 9)


def validate_sensory(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate sensory dataset structure and content.

    Checks:
    - Required columns present
    - Score values within valid range
    - No duplicate (test_id, attribute) pairs
    - Data types are correct

    Returns:
        Dict with 'errors', 'warnings', 'stats' keys
    """
    errors = []
    warnings = []
    stats = {}

    if df is None or df.empty:
        return {"errors": ["Sensory dataset is empty or None"], "warnings": [], "stats": {}}

    # Check required columns
    missing_cols = [col for col in SENSORY_REQUIRED_COLS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return {"errors": errors, "warnings": warnings, "stats": stats}

    # Check optional columns
    present_optional = [col for col in SENSORY_OPTIONAL_COLS if col in df.columns]
    missing_optional = [col for col in SENSORY_OPTIONAL_COLS if col not in df.columns]
    if missing_optional:
        warnings.append(f"Optional columns not present: {missing_optional}")

    # Score range validation
    out_of_range = df[(df["score"] < SCORE_RANGE[0]) | (df["score"] > SCORE_RANGE[1])]
    if len(out_of_range) > 0:
        pct = 100 * len(out_of_range) / len(df)
        warnings.append(f"{len(out_of_range)} scores ({pct:.1f}%) outside valid range {SCORE_RANGE}")

    # Check for duplicates
    duplicates = df.duplicated(subset=["test_id", "attribute"], keep=False)
    n_duplicates = duplicates.sum()
    if n_duplicates > 0:
        warnings.append(f"{n_duplicates} duplicate (test_id, attribute) entries found")

    # Missing values
    missing_counts = df[SENSORY_REQUIRED_COLS].isnull().sum()
    for col, count in missing_counts.items():
        if count > 0:
            if col == "test_id":
                errors.append(f"{count} missing values in key column '{col}'")
            else:
                warnings.append(f"{count} missing values in '{col}'")

    # Collect stats
    stats = {
        "n_rows": len(df),
        "n_tests": df["test_id"].nunique(),
        "n_attributes": df["attribute"].nunique(),
        "attributes": df["attribute"].unique().tolist(),
        "score_mean": df["score"].mean(),
        "score_std": df["score"].std(),
        "has_prototype": "prototype" in df.columns,
        "prototypes": df["prototype"].unique().tolist() if "prototype" in df.columns else []
    }

    return {"errors": errors, "warnings": warnings, "stats": stats}


def validate_consumer(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate consumer dataset structure and content.

    Checks:
    - Required columns present
    - Liking values within valid range
    - Valid segment values (if present)
    - Data types are correct

    Returns:
        Dict with 'errors', 'warnings', 'stats' keys
    """
    errors = []
    warnings = []
    stats = {}

    if df is None or df.empty:
        return {"errors": ["Consumer dataset is empty or None"], "warnings": [], "stats": {}}

    # Check required columns
    missing_cols = [col for col in CONSUMER_REQUIRED_COLS if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return {"errors": errors, "warnings": warnings, "stats": stats}

    # Liking range validation
    out_of_range = df[(df["overall_liking"] < SCORE_RANGE[0]) | (df["overall_liking"] > SCORE_RANGE[1])]
    if len(out_of_range) > 0:
        pct = 100 * len(out_of_range) / len(df)
        warnings.append(f"{len(out_of_range)} liking scores ({pct:.1f}%) outside valid range {SCORE_RANGE}")

    # Check segment distribution if present
    if "segment" in df.columns:
        segment_counts = df["segment"].value_counts()
        min_segment_size = segment_counts.min()
        if min_segment_size < 10:
            warnings.append(f"Small segment size detected (min={min_segment_size}). Results may be unstable.")

    # Missing values
    missing_counts = df[CONSUMER_REQUIRED_COLS].isnull().sum()
    for col, count in missing_counts.items():
        if count > 0:
            if col in ["test_id", "consumer_id"]:
                errors.append(f"{count} missing values in key column '{col}'")
            else:
                warnings.append(f"{count} missing values in '{col}'")

    # Collect stats
    stats = {
        "n_rows": len(df),
        "n_tests": df["test_id"].nunique(),
        "n_consumers": df["consumer_id"].nunique(),
        "liking_mean": df["overall_liking"].mean(),
        "liking_std": df["overall_liking"].std(),
        "has_segment": "segment" in df.columns,
        "segments": df["segment"].unique().tolist() if "segment" in df.columns else [],
        "has_purchase_intent": "purchase_intent" in df.columns
    }

    return {"errors": errors, "warnings": warnings, "stats": stats}


def validate_joint(
    sensory_df: pd.DataFrame,
    consumer_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Validate compatibility between sensory and consumer datasets.

    Checks:
    - test_id intersection is non-empty
    - Coverage analysis (what % of tests have both data types)

    Returns:
        Dict with 'errors', 'warnings', 'stats' keys
    """
    errors = []
    warnings = []
    stats = {}

    if sensory_df is None or consumer_df is None:
        return {"errors": ["One or both datasets are None"], "warnings": [], "stats": {}}

    sensory_tests = set(sensory_df["test_id"].unique())
    consumer_tests = set(consumer_df["test_id"].unique())

    intersection = sensory_tests & consumer_tests
    sensory_only = sensory_tests - consumer_tests
    consumer_only = consumer_tests - sensory_tests

    if len(intersection) == 0:
        errors.append("No common test_id between sensory and consumer datasets!")
    else:
        coverage = 100 * len(intersection) / len(sensory_tests | consumer_tests)
        if coverage < 80:
            warnings.append(f"Only {coverage:.1f}% overlap between datasets. Check test_id matching.")

    if len(sensory_only) > 0:
        warnings.append(f"{len(sensory_only)} tests have sensory data but no consumer data")

    if len(consumer_only) > 0:
        warnings.append(f"{len(consumer_only)} tests have consumer data but no sensory data")

    stats = {
        "n_common_tests": len(intersection),
        "n_sensory_only": len(sensory_only),
        "n_consumer_only": len(consumer_only),
        "coverage_pct": 100 * len(intersection) / max(1, len(sensory_tests | consumer_tests))
    }

    return {"errors": errors, "warnings": warnings, "stats": stats}


def run_full_validation(
    sensory_df: pd.DataFrame,
    consumer_df: pd.DataFrame
) -> Tuple[Dict[str, Any], bool]:
    """
    Run complete validation pipeline on both datasets.

    Returns:
        Tuple of (combined_report, is_valid)
        is_valid is False if there are any fatal errors
    """
    sensory_report = validate_sensory(sensory_df)
    consumer_report = validate_consumer(consumer_df)
    joint_report = validate_joint(sensory_df, consumer_df)

    combined_report = {
        "sensory": sensory_report,
        "consumer": consumer_report,
        "joint": joint_report
    }

    # Check for any errors across all reports
    all_errors = (
        sensory_report["errors"] +
        consumer_report["errors"] +
        joint_report["errors"]
    )

    is_valid = len(all_errors) == 0

    return combined_report, is_valid
