"""Fairness metrics for binary classification.

Each function computes a fairness metric with respect to a protected attribute.
Protected attributes are arrays of string values (e.g., "Male"/"Female").
The first unique value (sorted alphabetically) is treated as the privileged group.

For example, if protected_attr contains "Female" and "Male":
    - privileged = "Female" (alphabetically first)
    - unprivileged = "Male"

To override this, use the privileged_value parameter.
"""

import numpy as np


def _split_by_group(arr, protected_attr, privileged_value=None):
    """Split an array into privileged and unprivileged groups.

    Args:
        arr: Array to split.
        protected_attr: Array of protected attribute values (same length as arr).
        privileged_value: Value indicating the privileged group.
            If None, uses the first unique value alphabetically.

    Returns:
        Tuple of (privileged_mask, unprivileged_mask) as boolean arrays.
    """
    unique_vals = sorted(np.unique(protected_attr))
    if privileged_value is None:
        privileged_value = unique_vals[0]
    privileged_mask = protected_attr == privileged_value
    unprivileged_mask = ~privileged_mask
    return privileged_mask, unprivileged_mask


def statistical_parity_difference(y_pred, protected_attr, privileged_value=None):
    """Compute Statistical Parity Difference (SPD).

    SPD = P(Y_hat=1 | unprivileged) - P(Y_hat=1 | privileged)

    Args:
        y_pred: Array of predicted labels (0 or 1).
        protected_attr: Array of protected attribute values.
        privileged_value: Value indicating the privileged group.

    Returns:
        float: SPD value. Range [-1, 1]. 0 = perfect parity.

    TODO: Implement this metric.
    """
    raise NotImplementedError("Implement statistical_parity_difference")


def disparate_impact_ratio(y_pred, protected_attr, privileged_value=None):
    """Compute Disparate Impact Ratio (DI).

    DI = P(Y_hat=1 | unprivileged) / P(Y_hat=1 | privileged)

    Args:
        y_pred: Array of predicted labels (0 or 1).
        protected_attr: Array of protected attribute values.
        privileged_value: Value indicating the privileged group.

    Returns:
        float: DI ratio. Range [0, inf). 1.0 = perfect parity.
            Legal threshold: [0.8, 1.25].
            Returns 0.0 if privileged group has no positive predictions.

    TODO: Implement this metric.
    """
    raise NotImplementedError("Implement disparate_impact_ratio")


def equal_opportunity_difference(y_true, y_pred, protected_attr, privileged_value=None):
    """Compute Equal Opportunity Difference (EOD).

    EOD = TPR_unprivileged - TPR_privileged

    where TPR = TP / (TP + FN) computed within each group.

    Args:
        y_true: Array of true labels (0 or 1).
        y_pred: Array of predicted labels (0 or 1).
        protected_attr: Array of protected attribute values.
        privileged_value: Value indicating the privileged group.

    Returns:
        float: EOD value. Range [-1, 1]. 0 = equal opportunity.
            Returns 0.0 if a group has no positive true labels.

    TODO: Implement this metric.
    """
    raise NotImplementedError("Implement equal_opportunity_difference")


def average_odds_difference(y_true, y_pred, protected_attr, privileged_value=None):
    """Compute Average Odds Difference (AOD).

    AOD = 0.5 * [(FPR_unpriv - FPR_priv) + (TPR_unpriv - TPR_priv)]

    where:
        TPR = TP / (TP + FN)
        FPR = FP / (FP + TN)

    Args:
        y_true: Array of true labels (0 or 1).
        y_pred: Array of predicted labels (0 or 1).
        protected_attr: Array of protected attribute values.
        privileged_value: Value indicating the privileged group.

    Returns:
        float: AOD value. Range [-1, 1]. 0 = equalized odds.
            Returns 0.0 if a group has no positive or no negative true labels.

    TODO: Implement this metric.
    """
    raise NotImplementedError("Implement average_odds_difference")


def predictive_parity_difference(y_true, y_pred, protected_attr, privileged_value=None):
    """Compute Predictive Parity Difference (PPD).

    PPD = Precision_unprivileged - Precision_privileged

    where Precision = TP / (TP + FP) computed within each group.

    Args:
        y_true: Array of true labels (0 or 1).
        y_pred: Array of predicted labels (0 or 1).
        protected_attr: Array of protected attribute values.
        privileged_value: Value indicating the privileged group.

    Returns:
        float: PPD value. Range [-1, 1]. 0 = predictive parity.
            Returns 0.0 if a group has no positive predictions.

    TODO: Implement this metric.
    """
    raise NotImplementedError("Implement predictive_parity_difference")


def theil_index(y_true, y_pred):
    """Compute Theil Index for individual fairness.

    Measures inequality in the distribution of correct predictions.

    benefit_i = 1 if y_pred_i == y_true_i else 0
    mu = mean(benefit)
    T = (1/N) * sum( (benefit_i / mu) * ln(benefit_i / mu) )

    Only individuals with benefit > 0 contribute to the sum
    (0 * ln(0) is defined as 0).

    Args:
        y_true: Array of true labels (0 or 1).
        y_pred: Array of predicted labels (0 or 1).

    Returns:
        float: Theil index. Range [0, inf). 0 = perfect individual fairness.
            Returns 0.0 if all predictions are correct or all are incorrect.

    TODO: Implement this metric.
    """
    raise NotImplementedError("Implement theil_index")
