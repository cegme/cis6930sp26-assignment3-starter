"""Auto-gradable tests for the audit module."""

import numpy as np
import pytest

from assignment3.audit import run_audit, is_fair, FAIR_THRESHOLDS


class TestIsFair:
    """Tests for is_fair helper. (1 point)"""

    def test_spd_within_range(self):
        assert is_fair("statistical_parity_difference", 0.05) is True

    def test_spd_outside_range(self):
        assert is_fair("statistical_parity_difference", -0.3) is False

    def test_di_within_range(self):
        assert is_fair("disparate_impact_ratio", 0.9) is True

    def test_di_below_threshold(self):
        assert is_fair("disparate_impact_ratio", 0.5) is False

    def test_theil_within_range(self):
        assert is_fair("theil_index", 0.05) is True

    def test_theil_above_range(self):
        assert is_fair("theil_index", 0.5) is False


class TestRunAudit:
    """Tests for run_audit. (4 points)"""

    def test_returns_dict(self):
        """Audit should return a dictionary."""
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = {"group": np.array(["A", "A", "A", "A", "B", "B", "B", "B"])}
        result = run_audit(y_true, y_pred, prot)
        assert isinstance(result, dict)

    def test_contains_protected_attribute_key(self):
        """Result should contain a key for each protected attribute."""
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = {"sex": np.array(["M", "M", "M", "M", "F", "F", "F", "F"])}
        result = run_audit(y_true, y_pred, prot)
        assert "sex" in result

    def test_contains_all_group_metrics(self):
        """Each attribute should have all 5 group fairness metrics."""
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = {"sex": np.array(["M", "M", "M", "M", "F", "F", "F", "F"])}
        result = run_audit(y_true, y_pred, prot)
        expected_metrics = [
            "statistical_parity_difference",
            "disparate_impact_ratio",
            "equal_opportunity_difference",
            "average_odds_difference",
            "predictive_parity_difference",
        ]
        for metric in expected_metrics:
            assert metric in result["sex"], f"Missing metric: {metric}"

    def test_contains_theil_index(self):
        """Result should contain the Theil index (not per-group)."""
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = {"sex": np.array(["M", "M", "M", "M", "F", "F", "F", "F"])}
        result = run_audit(y_true, y_pred, prot)
        assert "theil_index" in result

    def test_metric_entries_have_value_and_fair(self):
        """Each metric entry should have 'value' and 'fair' keys."""
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = {"sex": np.array(["M", "M", "M", "M", "F", "F", "F", "F"])}
        result = run_audit(y_true, y_pred, prot)
        for metric_name, entry in result["sex"].items():
            assert "value" in entry, f"{metric_name} missing 'value'"
            assert "fair" in entry, f"{metric_name} missing 'fair'"

    def test_fair_flags_are_correct(self):
        """Fair flags should match the threshold check."""
        # Perfect parity: all metrics should be fair
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = {"sex": np.array(["A", "A", "A", "A", "B", "B", "B", "B"])}
        result = run_audit(y_true, y_pred, prot)
        spd_entry = result["sex"]["statistical_parity_difference"]
        assert spd_entry["fair"] == is_fair("statistical_parity_difference",
                                            spd_entry["value"])
