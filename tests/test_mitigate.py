"""Auto-gradable tests for bias mitigation."""

import numpy as np
import pytest

from assignment3.mitigate import mitigate_reweighing


class TestMitigateReweighing:
    """Tests for mitigate_reweighing. (4 points)"""

    def test_returns_array(self):
        """Should return a numpy array of weights."""
        y_train = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        X_train = np.zeros((8, 3))  # features are unused by reweighing
        weights = mitigate_reweighing(X_train, y_train, prot)
        assert isinstance(weights, np.ndarray)
        assert len(weights) == len(y_train)

    def test_weights_positive(self):
        """All weights should be positive."""
        y_train = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        X_train = np.zeros((8, 3))
        weights = mitigate_reweighing(X_train, y_train, prot)
        assert np.all(weights > 0), "All weights must be positive"

    def test_balanced_data_uniform_weights(self):
        """Balanced data should produce approximately uniform weights."""
        # 2 positive, 2 negative in each group -> already balanced
        y_train = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        X_train = np.zeros((8, 3))
        weights = mitigate_reweighing(X_train, y_train, prot)
        assert np.allclose(weights, weights[0], atol=1e-6), \
            "Balanced data should have uniform weights"

    def test_imbalanced_upweights_minority(self):
        """Imbalanced data should upweight the underrepresented (group, label) combo."""
        # A: 3 positive, 1 negative (overrepresented positive)
        # B: 1 positive, 3 negative (underrepresented positive)
        y_train = np.array([1, 1, 1, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        X_train = np.zeros((8, 3))
        weights = mitigate_reweighing(X_train, y_train, prot)

        # B-positive (index 4) should have higher weight than A-positive (index 0)
        b_pos_weight = weights[4]  # B, label=1
        a_pos_weight = weights[0]  # A, label=1
        assert b_pos_weight > a_pos_weight, \
            "Underrepresented (group, label) should get higher weight"
