"""
Data Generation Module
-----------------------
Generates synthetic sensory and consumer data with realistic correlations.
This simulates real R&I test data: panel evaluations of product prototypes.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional


# Default sensory attributes evaluated by trained panels
DEFAULT_ATTRIBUTES = [
    "sweetness",
    "acidity",
    "creaminess",
    "aroma",
    "texture",
    "freshness",
    "aftertaste"
]

# Default consumer segments (based on lifestyle/preferences)
DEFAULT_SEGMENTS = ["gourmand", "healthy", "sporty", "classic"]


def generate_synthetic_data(
    n_tests: int = 200,
    n_consumers_per_test: int = 4,
    prototypes: List[str] = ["A", "B", "C"],
    attributes: Optional[List[str]] = None,
    segments: Optional[List[str]] = None,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate synthetic sensory and consumer datasets.

    Business context:
    - Each test_id represents a unique product evaluation session
    - Sensory data comes from trained panel (objective measures)
    - Consumer data comes from naive consumers (subjective preferences)
    - Prototypes A/B/C are different product formulations being compared

    The liking model encodes realistic relationships:
    - Creaminess and aroma drive positive liking
    - Excessive acidity reduces liking
    - Texture contributes moderately

    Args:
        n_tests: Number of evaluation sessions
        n_consumers_per_test: Consumers per test session
        prototypes: List of prototype identifiers
        attributes: Sensory attributes to generate
        segments: Consumer segments
        seed: Random seed for reproducibility

    Returns:
        Tuple of (sensory_df_long, consumer_df)
    """
    np.random.seed(seed)

    if attributes is None:
        attributes = DEFAULT_ATTRIBUTES
    if segments is None:
        segments = DEFAULT_SEGMENTS

    # Generate test metadata
    test_ids = list(range(1, n_tests + 1))
    test_prototypes = np.random.choice(prototypes, size=n_tests)
    test_products = [f"PRD-{p}-{i:03d}" for i, p in enumerate(test_prototypes, 1)]

    # =========================================================================
    # SENSORY DATA (long format)
    # Each test has scores for all attributes (from trained panel)
    # =========================================================================
    sensory_records = []

    # Store wide format temporarily for consumer liking calculation
    sensory_wide = {}

    for idx, (test_id, prototype, product_id) in enumerate(zip(test_ids, test_prototypes, test_products)):
        # Generate base scores with prototype-specific profiles
        # Prototype A: balanced, Prototype B: sweeter/creamier, Prototype C: more acidic
        base_scores = {}

        for attr in attributes:
            if prototype == "A":
                mean = 5.0  # Balanced
            elif prototype == "B":
                # Prototype B: higher creaminess, sweetness, aroma
                mean = 6.0 if attr in ["creaminess", "sweetness", "aroma"] else 5.0
            else:  # C
                # Prototype C: higher acidity, lower creaminess
                mean = 6.5 if attr == "acidity" else (4.0 if attr == "creaminess" else 5.0)

            # Add realistic variation (trained panel has lower variance)
            score = np.clip(np.random.normal(mean, 1.2), 1, 9)
            base_scores[attr] = round(score, 1)

            sensory_records.append({
                "test_id": test_id,
                "product_id": product_id,
                "prototype": prototype,
                "attribute": attr,
                "score": base_scores[attr]
            })

        sensory_wide[test_id] = base_scores

    sensory_df = pd.DataFrame(sensory_records)

    # =========================================================================
    # CONSUMER DATA
    # Each test has multiple consumer evaluations
    # Liking is driven by sensory attributes with realistic coefficients
    # =========================================================================
    consumer_records = []
    consumer_id_counter = 1

    for test_id in test_ids:
        attrs = sensory_wide[test_id]

        for _ in range(n_consumers_per_test):
            # Compute base liking from sensory drivers
            # These coefficients reflect typical preference drivers in dairy/food products
            base_liking = (
                3.0  # Intercept
                + 0.35 * attrs.get("creaminess", 5)
                + 0.25 * attrs.get("aroma", 5)
                + 0.15 * attrs.get("sweetness", 5)
                + 0.10 * attrs.get("texture", 5)
                - 0.20 * attrs.get("acidity", 5)  # Negative driver
                + 0.05 * attrs.get("freshness", 5)
            )

            # Add consumer-level noise (higher variance than panel)
            segment = np.random.choice(segments)

            # Segment-specific preferences
            if segment == "gourmand":
                base_liking += 0.3 * (attrs.get("sweetness", 5) - 5)
            elif segment == "healthy":
                base_liking -= 0.2 * (attrs.get("sweetness", 5) - 5)
            elif segment == "sporty":
                base_liking += 0.2 * (attrs.get("freshness", 5) - 5)

            overall_liking = np.clip(base_liking + np.random.normal(0, 0.8), 1, 9)

            # Purchase intent (binary, correlated with liking)
            purchase_prob = 1 / (1 + np.exp(-(overall_liking - 5.5)))
            purchase_intent = int(np.random.random() < purchase_prob)

            consumer_records.append({
                "test_id": test_id,
                "consumer_id": f"C{consumer_id_counter:04d}",
                "overall_liking": round(overall_liking, 1),
                "purchase_intent": purchase_intent,
                "segment": segment
            })
            consumer_id_counter += 1

    consumer_df = pd.DataFrame(consumer_records)

    # Introduce some realistic data quality issues (5% of data)
    # This helps demonstrate the validation/cleaning pipeline
    n_issues = int(0.05 * len(sensory_df))
    if n_issues > 0:
        issue_indices = np.random.choice(sensory_df.index, size=n_issues, replace=False)
        # Some scores slightly out of typical range (will be clipped in cleaning)
        sensory_df.loc[issue_indices[:n_issues//2], "score"] = np.random.uniform(0.5, 1.0, n_issues//2)

    return sensory_df, consumer_df


def get_sample_data_info() -> dict:
    """Return metadata about synthetic data generation for documentation."""
    return {
        "attributes": DEFAULT_ATTRIBUTES,
        "segments": DEFAULT_SEGMENTS,
        "liking_drivers": {
            "creaminess": "+0.35 (positive)",
            "aroma": "+0.25 (positive)",
            "sweetness": "+0.15 (positive)",
            "texture": "+0.10 (positive)",
            "acidity": "-0.20 (negative)",
            "freshness": "+0.05 (weak positive)"
        },
        "prototype_profiles": {
            "A": "Balanced profile (reference)",
            "B": "Sweet/creamy variant (higher creaminess, sweetness, aroma)",
            "C": "Acidic variant (higher acidity, lower creaminess)"
        }
    }
