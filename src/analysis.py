"""
Analysis Module
---------------
Statistical analysis, modeling, and segmentation functions.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_absolute_error
from typing import Tuple, List, Optional, Dict, Any


def compute_basic_stats(df: pd.DataFrame, numeric_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Compute descriptive statistics for numeric columns.

    Returns:
        DataFrame with mean, std, min, max, quartiles
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    stats = df[numeric_cols].describe().T
    stats["missing"] = df[numeric_cols].isnull().sum()
    stats["missing_pct"] = 100 * stats["missing"] / len(df)

    return stats.round(2)


def compute_correlations(
    df: pd.DataFrame,
    target: str = "overall_liking",
    feature_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix and correlations with target.

    Args:
        df: Merged dataframe
        target: Target variable (typically overall_liking)
        feature_cols: Feature columns (if None, auto-detect sensory attributes)

    Returns:
        Tuple of (full_corr_matrix, target_correlations)
    """
    if feature_cols is None:
        # Auto-detect: exclude id columns, target, and categorical
        exclude_cols = ["test_id", "consumer_id", "product_id", target, "prototype", "segment"]
        feature_cols = [
            col for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude_cols
        ]

    cols_for_corr = feature_cols + [target]
    cols_present = [c for c in cols_for_corr if c in df.columns]

    corr_matrix = df[cols_present].corr()

    # Correlations with target
    if target in corr_matrix.columns:
        target_corr = corr_matrix[target].drop(target).sort_values(ascending=False)
        target_corr_df = pd.DataFrame({
            "attribute": target_corr.index,
            "correlation": target_corr.values
        })
    else:
        target_corr_df = pd.DataFrame()

    return corr_matrix, target_corr_df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Identify sensory attribute columns suitable for modeling.
    """
    exclude_cols = [
        "test_id", "consumer_id", "product_id", "prototype", "segment",
        "overall_liking", "purchase_intent", "n_consumers", "date", "comments"
    ]
    feature_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns
        if col not in exclude_cols
    ]
    return feature_cols


def fit_ridge(
    df: pd.DataFrame,
    target: str = "overall_liking",
    feature_cols: Optional[List[str]] = None,
    alpha: float = 1.0,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[Ridge, dict, pd.DataFrame]:
    """
    Fit Ridge regression to identify preference drivers.

    Business interpretation:
    - Positive coefficients = attributes that increase liking
    - Negative coefficients = attributes that decrease liking
    - Coefficient magnitude = importance

    Returns:
        Tuple of (fitted_model, metrics_dict, coefficients_df)
    """
    if feature_cols is None:
        feature_cols = get_feature_columns(df)

    # Prepare data
    X = df[feature_cols].copy()
    y = df[target].copy()

    # Handle missing values
    X = X.fillna(X.median())
    y = y.fillna(y.median())

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Standardize features for interpretable coefficients
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit model
    model = Ridge(alpha=alpha)
    model.fit(X_train_scaled, y_train)

    # Predictions and metrics
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)

    metrics = {
        "r2_train": r2_score(y_train, y_pred_train),
        "r2_test": r2_score(y_test, y_pred_test),
        "mae_test": mean_absolute_error(y_test, y_pred_test),
        "n_train": len(X_train),
        "n_test": len(X_test)
    }

    # Coefficients dataframe
    coef_df = pd.DataFrame({
        "attribute": feature_cols,
        "coefficient": model.coef_,
        "abs_coefficient": np.abs(model.coef_)
    }).sort_values("abs_coefficient", ascending=False)

    coef_df["direction"] = coef_df["coefficient"].apply(
        lambda x: "positive" if x > 0 else "negative"
    )

    # Store scaler for predictions
    model.scaler_ = scaler
    model.feature_names_ = feature_cols

    return model, metrics, coef_df


def fit_random_forest(
    df: pd.DataFrame,
    target: str = "overall_liking",
    feature_cols: Optional[List[str]] = None,
    n_estimators: int = 100,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[RandomForestRegressor, dict, pd.DataFrame]:
    """
    Fit Random Forest for non-linear importance analysis.

    Returns:
        Tuple of (fitted_model, metrics_dict, importance_df)
    """
    if feature_cols is None:
        feature_cols = get_feature_columns(df)

    X = df[feature_cols].copy().fillna(df[feature_cols].median())
    y = df[target].copy().fillna(df[target].median())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=5,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)

    metrics = {
        "r2_train": r2_score(y_train, model.predict(X_train)),
        "r2_test": r2_score(y_test, y_pred_test),
        "mae_test": mean_absolute_error(y_test, y_pred_test),
        "n_train": len(X_train),
        "n_test": len(X_test)
    }

    importance_df = pd.DataFrame({
        "attribute": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    model.feature_names_ = feature_cols

    return model, metrics, importance_df


def kmeans_cluster(
    df: pd.DataFrame,
    k: int = 3,
    feature_cols: Optional[List[str]] = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform K-means clustering on consumer/sensory profiles.

    Returns:
        Tuple of (df_with_clusters, cluster_profiles)
    """
    if feature_cols is None:
        feature_cols = get_feature_columns(df)

    X = df[feature_cols].copy().fillna(df[feature_cols].median())

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Cluster
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    # Add cluster labels
    df_clustered = df.copy()
    df_clustered["cluster"] = clusters

    # Compute cluster profiles
    profile_cols = feature_cols.copy()
    if "overall_liking" in df.columns:
        profile_cols.append("overall_liking")

    cluster_profiles = df_clustered.groupby("cluster")[profile_cols].mean()
    cluster_profiles["n_samples"] = df_clustered.groupby("cluster").size()

    return df_clustered, cluster_profiles


def segment_analysis(
    df: pd.DataFrame,
    segment_col: str = "segment"
) -> pd.DataFrame:
    """
    Analyze differences across existing segments.

    Returns:
        DataFrame with mean values per segment
    """
    if segment_col not in df.columns:
        return pd.DataFrame()

    feature_cols = get_feature_columns(df)
    analysis_cols = feature_cols.copy()

    if "overall_liking" in df.columns:
        analysis_cols.append("overall_liking")
    if "purchase_intent" in df.columns:
        analysis_cols.append("purchase_intent")

    segment_stats = df.groupby(segment_col)[analysis_cols].agg(["mean", "std"])
    segment_stats.columns = [f"{col}_{stat}" for col, stat in segment_stats.columns]

    # Add counts
    counts = df[segment_col].value_counts().rename("n_samples")
    segment_stats = segment_stats.join(counts)

    return segment_stats


def prototype_comparison(
    df: pd.DataFrame,
    prototype_col: str = "prototype"
) -> pd.DataFrame:
    """
    Compare prototypes on all metrics.

    Returns:
        DataFrame with mean values per prototype
    """
    if prototype_col not in df.columns:
        return pd.DataFrame()

    feature_cols = get_feature_columns(df)
    analysis_cols = feature_cols.copy()

    if "overall_liking" in df.columns:
        analysis_cols.append("overall_liking")
    if "purchase_intent" in df.columns:
        analysis_cols.append("purchase_intent")

    proto_stats = df.groupby(prototype_col)[analysis_cols].mean()
    proto_stats["n_samples"] = df.groupby(prototype_col).size()

    return proto_stats.round(2)


def predict_liking(
    model: Ridge,
    attribute_values: Dict[str, float]
) -> float:
    """
    Predict liking score for given attribute values.

    Args:
        model: Fitted Ridge model with scaler_ and feature_names_ attributes
        attribute_values: Dict mapping attribute names to values

    Returns:
        Predicted liking score
    """
    # Create feature vector in correct order
    X = np.array([[attribute_values.get(f, 5.0) for f in model.feature_names_]])

    # Scale and predict
    X_scaled = model.scaler_.transform(X)
    prediction = model.predict(X_scaled)[0]

    # Clip to valid range
    return float(np.clip(prediction, 1, 9))
