"""Baseline model training and evaluation."""

import numpy as np
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def train_baseline(X_train, y_train):
    """Train a RandomForestClassifier on the Adult Income dataset.

    Args:
        X_train: Training feature array.
        y_train: Training label array.

    Returns:
        A trained RandomForestClassifier.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the model and return performance metrics.

    Args:
        model: Trained classifier.
        X_test: Test feature array.
        y_test: True test labels.

    Returns:
        dict with keys: "accuracy", "precision", "recall", "f1"
    """
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


if __name__ == "__main__":
    from assignment3.data import load_adult_dataset, preprocess, get_train_test_split

    df = load_adult_dataset()
    X, y, protected = preprocess(df)
    X_train, X_test, y_train, y_test, _, _ = get_train_test_split(X, y, protected)

    model = train_baseline(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    logger.info("Baseline Model Performance:")
    for name, value in metrics.items():
        logger.info(f"  {name}: {value:.4f}")
