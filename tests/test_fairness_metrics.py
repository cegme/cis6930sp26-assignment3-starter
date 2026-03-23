"""Auto-gradable tests for fairness metrics.

Each test uses small, hand-calculated arrays with known expected outputs.
Points are allocated per test class.
"""

import numpy as np
import pytest

from assignment3.fairness_metrics import (
    statistical_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    average_odds_difference,
    predictive_parity_difference,
    theil_index,
)


# ---------------------------------------------------------------------------
# Statistical Parity Difference (4 points)
# ---------------------------------------------------------------------------
class TestStatisticalParityDifference:
    """Tests for statistical_parity_difference. (4 points)"""

    def test_perfect_parity(self):
        """Equal positive rates across groups -> SPD = 0."""
        # Group A: 2/4 positive, Group B: 2/4 positive
        y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = statistical_parity_difference(y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6

    def test_bias_against_unprivileged(self):
        """Unprivileged has lower positive rate -> SPD < 0."""
        # A (priv): 3/4 positive = 0.75, B (unpriv): 1/4 positive = 0.25
        # SPD = 0.25 - 0.75 = -0.5
        y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = statistical_parity_difference(y_pred, prot, privileged_value="A")
        assert abs(result - (-0.5)) < 1e-6

    def test_bias_against_privileged(self):
        """Privileged has lower positive rate -> SPD > 0."""
        # A (priv): 1/4 positive = 0.25, B (unpriv): 3/4 positive = 0.75
        # SPD = 0.75 - 0.25 = 0.5
        y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = statistical_parity_difference(y_pred, prot, privileged_value="A")
        assert abs(result - 0.5) < 1e-6

    def test_all_positive(self):
        """All predictions positive -> SPD = 0."""
        y_pred = np.array([1, 1, 1, 1, 1, 1])
        prot = np.array(["A", "A", "A", "B", "B", "B"])
        result = statistical_parity_difference(y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6


# ---------------------------------------------------------------------------
# Disparate Impact Ratio (4 points)
# ---------------------------------------------------------------------------
class TestDisparateImpactRatio:
    """Tests for disparate_impact_ratio. (4 points)"""

    def test_perfect_parity(self):
        """Equal rates -> DI = 1.0."""
        y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = disparate_impact_ratio(y_pred, prot, privileged_value="A")
        assert abs(result - 1.0) < 1e-6

    def test_below_legal_threshold(self):
        """DI below 0.8 -> legally unfair."""
        # A (priv): 4/5 = 0.80, B (unpriv): 1/5 = 0.20
        # DI = 0.20 / 0.80 = 0.25
        y_pred = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"])
        result = disparate_impact_ratio(y_pred, prot, privileged_value="A")
        assert abs(result - 0.25) < 1e-6

    def test_no_positive_privileged(self):
        """No positive predictions in privileged group -> DI = 0.0."""
        y_pred = np.array([0, 0, 0, 1, 1, 1])
        prot = np.array(["A", "A", "A", "B", "B", "B"])
        result = disparate_impact_ratio(y_pred, prot, privileged_value="A")
        assert result == 0.0

    def test_within_legal_range(self):
        """DI between 0.8 and 1.25 -> legally fair."""
        # A (priv): 3/4 = 0.75, B (unpriv): 3/4 = 0.75
        # DI = 0.75 / 0.75 = 1.0
        y_pred = np.array([1, 1, 1, 0, 1, 1, 1, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = disparate_impact_ratio(y_pred, prot, privileged_value="A")
        assert abs(result - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Equal Opportunity Difference (4 points)
# ---------------------------------------------------------------------------
class TestEqualOpportunityDifference:
    """Tests for equal_opportunity_difference. (4 points)"""

    def test_equal_tpr(self):
        """Same TPR in both groups -> EOD = 0."""
        # A: true=[1,1,0,0], pred=[1,0,0,0] -> TPR = 1/2
        # B: true=[1,1,0,0], pred=[1,0,0,0] -> TPR = 1/2
        # EOD = 0.5 - 0.5 = 0
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = equal_opportunity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6

    def test_unequal_tpr(self):
        """Different TPR -> nonzero EOD."""
        # A (priv): true=[1,1,0,0], pred=[1,1,0,0] -> TPR = 2/2 = 1.0
        # B (unpriv): true=[1,1,0,0], pred=[0,0,0,0] -> TPR = 0/2 = 0.0
        # EOD = 0.0 - 1.0 = -1.0
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 0, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = equal_opportunity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - (-1.0)) < 1e-6

    def test_no_positive_labels_in_group(self):
        """A group with no positive true labels -> EOD = 0.0."""
        y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = equal_opportunity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6

    def test_partial_tpr_difference(self):
        """Partial TPR difference."""
        # A (priv): true=[1,1,1,0], pred=[1,1,0,0] -> TPR = 2/3
        # B (unpriv): true=[1,1,1,0], pred=[1,0,0,0] -> TPR = 1/3
        # EOD = 1/3 - 2/3 = -1/3
        y_true = np.array([1, 1, 1, 0, 1, 1, 1, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = equal_opportunity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - (-1 / 3)) < 1e-6


# ---------------------------------------------------------------------------
# Average Odds Difference (4 points)
# ---------------------------------------------------------------------------
class TestAverageOddsDifference:
    """Tests for average_odds_difference. (4 points)"""

    def test_equalized_odds(self):
        """Same TPR and FPR in both groups -> AOD = 0."""
        # A: true=[1,1,0,0], pred=[1,0,1,0] -> TPR=1/2, FPR=1/2
        # B: true=[1,1,0,0], pred=[1,0,1,0] -> TPR=1/2, FPR=1/2
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = average_odds_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6

    def test_unequal_odds(self):
        """Different TPR and FPR -> nonzero AOD."""
        # A (priv): true=[1,1,0,0], pred=[1,1,0,0] -> TPR=1.0, FPR=0.0
        # B (unpriv): true=[1,1,0,0], pred=[0,0,1,1] -> TPR=0.0, FPR=1.0
        # AOD = 0.5 * [(1.0 - 0.0) + (0.0 - 1.0)] = 0.5 * [1.0 + (-1.0)] = 0.0
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 0, 0, 1, 1])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = average_odds_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6

    def test_asymmetric_difference(self):
        """Unequal TPR with equal FPR -> nonzero AOD."""
        # A (priv): true=[1,1,0,0], pred=[1,1,0,0] -> TPR=1.0, FPR=0.0
        # B (unpriv): true=[1,1,0,0], pred=[1,0,0,0] -> TPR=0.5, FPR=0.0
        # AOD = 0.5 * [(0.0 - 0.0) + (0.5 - 1.0)] = 0.5 * (-0.5) = -0.25
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = average_odds_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - (-0.25)) < 1e-6

    def test_no_negative_labels(self):
        """A group with no negative true labels -> handle gracefully."""
        y_true = np.array([1, 1, 1, 1, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        # Should not raise an error
        result = average_odds_difference(y_true, y_pred, prot, privileged_value="A")
        assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Predictive Parity Difference (4 points)
# ---------------------------------------------------------------------------
class TestPredictiveParityDifference:
    """Tests for predictive_parity_difference. (4 points)"""

    def test_equal_precision(self):
        """Same precision in both groups -> PPD = 0."""
        # A: pred=[1,1,0,0], true=[1,0,0,0] -> precision = 1/2
        # B: pred=[1,1,0,0], true=[1,0,0,0] -> precision = 1/2
        y_true = np.array([1, 0, 0, 0, 1, 0, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = predictive_parity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6

    def test_unequal_precision(self):
        """Different precision -> nonzero PPD."""
        # A (priv): pred=[1,1,0,0], true=[1,1,0,0] -> precision = 2/2 = 1.0
        # B (unpriv): pred=[1,1,0,0], true=[1,0,0,0] -> precision = 1/2 = 0.5
        # PPD = 0.5 - 1.0 = -0.5
        y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = predictive_parity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - (-0.5)) < 1e-6

    def test_no_positive_predictions_in_group(self):
        """No positive predictions in a group -> PPD = 0.0."""
        y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 0, 0, 0, 0])
        prot = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        result = predictive_parity_difference(y_true, y_pred, prot, privileged_value="A")
        assert abs(result - 0.0) < 1e-6


# ---------------------------------------------------------------------------
# Theil Index (4 points)
# ---------------------------------------------------------------------------
class TestTheilIndex:
    """Tests for theil_index. (4 points)"""

    def test_all_correct(self):
        """All predictions correct -> T = 0."""
        y_true = np.array([1, 0, 1, 0, 1])
        y_pred = np.array([1, 0, 1, 0, 1])
        result = theil_index(y_true, y_pred)
        assert abs(result - 0.0) < 1e-6

    def test_all_incorrect(self):
        """All predictions wrong -> T = 0 (all equal at 0)."""
        y_true = np.array([1, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0])
        result = theil_index(y_true, y_pred)
        assert abs(result - 0.0) < 1e-6

    def test_mixed_predictions(self):
        """Some correct, some wrong -> T > 0."""
        # benefit = [1, 0, 1, 0] -> mu = 0.5
        # T = (1/4) * [( (1/0.5)*ln(1/0.5) ) + 0 + ( (1/0.5)*ln(1/0.5) ) + 0]
        # T = (1/4) * [2*ln(2) + 2*ln(2)] = (1/4) * 4*ln(2) = ln(2) ≈ 0.6931
        y_true = np.array([1, 1, 0, 0])
        y_pred = np.array([1, 0, 0, 1])
        result = theil_index(y_true, y_pred)
        assert abs(result - np.log(2)) < 1e-4

    def test_mostly_correct(self):
        """Most predictions correct -> small T."""
        # benefit = [1, 1, 1, 0] -> mu = 0.75
        # Correct items: (1/0.75)*ln(1/0.75) = (4/3)*ln(4/3) each
        # T = (1/4) * [3 * (4/3)*ln(4/3) + 0]
        # T = (1/4) * 4*ln(4/3) = ln(4/3) ≈ 0.2877
        y_true = np.array([1, 0, 1, 0])
        y_pred = np.array([1, 0, 1, 1])
        result = theil_index(y_true, y_pred)
        assert abs(result - np.log(4 / 3)) < 1e-4

    def test_non_negative(self):
        """Theil index should always be non-negative."""
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 2, size=100)
        y_pred = rng.randint(0, 2, size=100)
        result = theil_index(y_true, y_pred)
        assert result >= 0.0


# ---------------------------------------------------------------------------
# Integration: default privileged_value behavior (bonus, 0 points)
# ---------------------------------------------------------------------------
class TestDefaultPrivilegedValue:
    """Test that alphabetical default for privileged_value works."""

    def test_alphabetical_default(self):
        """Without privileged_value, first alphabetically should be privileged."""
        # "Female" < "Male" alphabetically, so Female = privileged
        # Female: 2/3 positive, Male: 1/3 positive
        # SPD = 1/3 - 2/3 = -1/3
        y_pred = np.array([1, 1, 0, 1, 0, 0])
        prot = np.array(["Female", "Female", "Female", "Male", "Male", "Male"])
        result = statistical_parity_difference(y_pred, prot)
        assert abs(result - (-1 / 3)) < 1e-6

    def test_explicit_overrides_default(self):
        """Explicit privileged_value overrides alphabetical default."""
        y_pred = np.array([1, 1, 0, 1, 0, 0])
        prot = np.array(["Female", "Female", "Female", "Male", "Male", "Male"])
        # Now Male is privileged: Male rate = 1/3, Female (unpriv) rate = 2/3
        # SPD = 2/3 - 1/3 = 1/3
        result = statistical_parity_difference(y_pred, prot, privileged_value="Male")
        assert abs(result - (1 / 3)) < 1e-6
