"""Fairness audit report generation."""

import numpy as np
from loguru import logger

from assignment3.fairness_metrics import (
    statistical_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    average_odds_difference,
    predictive_parity_difference,
    theil_index,
)


# Thresholds for flagging fairness violations
FAIR_THRESHOLDS = {
    "statistical_parity_difference": (-0.1, 0.1),
    "disparate_impact_ratio": (0.8, 1.25),
    "equal_opportunity_difference": (-0.1, 0.1),
    "average_odds_difference": (-0.1, 0.1),
    "predictive_parity_difference": (-0.1, 0.1),
    "theil_index": (0.0, 0.1),
}


def is_fair(metric_name, value):
    """Check whether a metric value falls within its fair range.

    Args:
        metric_name: Name of the metric (key in FAIR_THRESHOLDS).
        value: The computed metric value.

    Returns:
        bool: True if the value is within the fair range.
    """
    low, high = FAIR_THRESHOLDS[metric_name]
    return low <= value <= high


def run_audit(y_true, y_pred, protected_attributes):
    """Run a complete fairness audit and return structured results.

    Args:
        y_true: Array of true labels (0 or 1).
        y_pred: Array of predicted labels (0 or 1).
        protected_attributes: Dict mapping attribute names to arrays.
            e.g., {"sex": sex_array, "race": race_array}

    Returns:
        dict: Nested dictionary with the structure shown in the example below.

    Example return value::

        {
            "sex": {
                "statistical_parity_difference": {"value": -0.1963, "fair": False},
                "disparate_impact_ratio": {"value": 0.2715, "fair": False},
                "equal_opportunity_difference": {"value": -0.2044, "fair": False},
                "average_odds_difference": {"value": -0.1289, "fair": False},
                "predictive_parity_difference": {"value": 0.0512, "fair": True},
            },
            "race": {
                "statistical_parity_difference": {"value": -0.1102, "fair": False},
                ...
            },
            "theil_index": {"value": 0.1253, "fair": False},
        }

    Each protected attribute key maps to a dict of the 5 group fairness
    metrics.  The "theil_index" key sits at the top level because it is
    not specific to any single protected attribute.

    Each metric entry is a dict with two keys:
        "value" (float) — the computed metric value
        "fair"  (bool)  — True when the value falls within FAIR_THRESHOLDS

    TODO: Implement this function.
    1. For each protected attribute, compute all group fairness metrics
       (SPD, DI, EOD, AOD, PPD).
    2. Compute the Theil index once (it is not group-specific).
    3. For each metric, check whether it falls within its fair threshold
       using the is_fair() helper.
    4. Log the results using loguru.
    5. Return the results dictionary.
    """
    raise NotImplementedError("Implement run_audit")


if __name__ == "__main__":
    from assignment3.data import load_adult_dataset, preprocess, get_train_test_split
    from assignment3.model import train_baseline

    df = load_adult_dataset()
    X, y, protected = preprocess(df)
    X_train, X_test, y_train, y_test, _, protected_test = get_train_test_split(
        X, y, protected
    )

    model = train_baseline(X_train, y_train)
    y_pred = model.predict(X_test)

    results = run_audit(y_test, y_pred, protected_test)
    logger.info(results)
