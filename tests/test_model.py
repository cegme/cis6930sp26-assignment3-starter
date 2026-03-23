"""Auto-gradable tests for model training and evaluation."""

import numpy as np
import pytest

from assignment3.model import train_baseline, evaluate_model


class TestTrainBaseline:
    """Tests for train_baseline. (2 points)"""

    def test_returns_fitted_model(self):
        """Model should have a predict method after training."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = train_baseline(X, y)
        assert hasattr(model, "predict"), "Model must have a predict method"

    def test_predictions_are_binary(self):
        """Predictions should be 0 or 1."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = train_baseline(X, y)
        preds = model.predict(X)
        assert set(np.unique(preds)).issubset({0, 1}), "Predictions must be 0 or 1"


class TestEvaluateModel:
    """Tests for evaluate_model. (3 points)"""

    def test_returns_required_keys(self):
        """Result must contain accuracy, precision, recall, f1."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = train_baseline(X, y)
        result = evaluate_model(model, X, y)
        for key in ["accuracy", "precision", "recall", "f1"]:
            assert key in result, f"Missing key: {key}"

    def test_values_in_valid_range(self):
        """All metric values should be between 0 and 1."""
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = train_baseline(X, y)
        result = evaluate_model(model, X, y)
        for key, value in result.items():
            assert 0.0 <= value <= 1.0, f"{key} = {value} is out of range [0, 1]"

    def test_perfect_model(self):
        """A model trained on linearly separable data should have high accuracy."""
        rng = np.random.RandomState(42)
        X = np.vstack([rng.randn(50, 5) - 3, rng.randn(50, 5) + 3])
        y = np.array([0] * 50 + [1] * 50)
        model = train_baseline(X, y)
        result = evaluate_model(model, X, y)
        assert result["accuracy"] > 0.9, "Model should achieve >90% on separable data"
