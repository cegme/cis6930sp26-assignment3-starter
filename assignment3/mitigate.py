"""Bias mitigation techniques."""

import numpy as np
from loguru import logger

from assignment3.fairness_metrics import statistical_parity_difference


def mitigate_reweighing(X_train, y_train, protected_attr):
    """Compute sample weights to mitigate bias via reweighing.

    Reweighing assigns weights to each (group, label) combination so that
    the weighted dataset satisfies demographic parity.

    For each combination (group=g, label=y):
        weight = (P(group=g) * P(label=y)) / P(group=g AND label=y)

    Args:
        X_train: Training feature array.
        y_train: Training label array.
        protected_attr: Protected attribute array for training data.

    Returns:
        np.ndarray: Array of sample weights, same length as y_train.
    """
    n = len(y_train)
    groups = np.unique(protected_attr)
    labels = np.unique(y_train)
    weights = np.ones(n, dtype=float)

    for g in groups:
        for lab in labels:
            group_mask = protected_attr == g
            label_mask = y_train == lab
            joint_mask = group_mask & label_mask

            p_group = group_mask.sum() / n
            p_label = label_mask.sum() / n
            p_joint = joint_mask.sum() / n

            if p_joint > 0:
                weights[joint_mask] = (p_group * p_label) / p_joint

    return weights


def mitigate_threshold(y_scores, protected_attr, target_metric="statistical_parity"):
    """Find group-specific thresholds to equalize a fairness metric.

    Instead of using 0.5 as the threshold for all groups, find per-group
    thresholds that minimize the absolute value of statistical parity
    difference.

    Args:
        y_scores: Array of predicted probabilities (continuous, 0 to 1).
        protected_attr: Protected attribute array.
        target_metric: Which metric to equalize.
            Currently supports "statistical_parity".

    Returns:
        dict: Mapping from group value to optimal threshold.
            e.g., {"Male": 0.45, "Female": 0.52}
    """
    groups = sorted(np.unique(protected_attr))
    thresholds_to_try = np.arange(0.10, 0.91, 0.01)

    best_thresholds = {g: 0.5 for g in groups}
    best_score = float("inf")

    priv_group = groups[0]
    unpriv_group = groups[1]

    priv_mask = protected_attr == priv_group
    unpriv_mask = ~priv_mask

    for t_priv in thresholds_to_try:
        for t_unpriv in thresholds_to_try:
            y_pred = np.zeros(len(y_scores), dtype=int)
            y_pred[priv_mask] = (y_scores[priv_mask] >= t_priv).astype(int)
            y_pred[unpriv_mask] = (y_scores[unpriv_mask] >= t_unpriv).astype(int)

            spd = statistical_parity_difference(y_pred, protected_attr,
                                                privileged_value=priv_group)
            score = abs(spd)
            if score < best_score:
                best_score = score
                best_thresholds = {priv_group: round(t_priv, 2),
                                   unpriv_group: round(t_unpriv, 2)}

    return best_thresholds


if __name__ == "__main__":
    from assignment3.data import load_adult_dataset, preprocess, get_train_test_split
    from assignment3.model import train_baseline, evaluate_model
    from assignment3.audit import run_audit

    df = load_adult_dataset()
    X, y, protected = preprocess(df)
    X_train, X_test, y_train, y_test, prot_train, prot_test = get_train_test_split(
        X, y, protected
    )

    # Baseline
    logger.info("=== Baseline Model ===")
    model = train_baseline(X_train, y_train)
    y_pred = model.predict(X_test)
    baseline_results = run_audit(y_test, y_pred, prot_test)
    logger.info(baseline_results)

    # Mitigated via reweighing
    logger.info("=== Mitigated Model (Reweighing) ===")
    weights = mitigate_reweighing(X_train, y_train, prot_train["sex"])
    model_mitigated = train_baseline(X_train, y_train)
    model_mitigated.fit(X_train, y_train, sample_weight=weights)
    y_pred_mitigated = model_mitigated.predict(X_test)

    mitigated_results = run_audit(y_test, y_pred_mitigated, prot_test)
    logger.info(mitigated_results)
