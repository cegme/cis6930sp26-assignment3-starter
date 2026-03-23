# CIS 6930 Assignment 3 - Fairness Audit

**Due:** Monday, March 30, 2026 at 11:59 PM

## Setup

```bash
uv sync
```

## What You Need To Implement

The following files need your implementation. Complete them in order.

### Step 1: Fairness Metrics — `assignment3/fairness_metrics.py` (20 pts)

- [ ] `statistical_parity_difference`
- [ ] `disparate_impact_ratio`
- [ ] `equal_opportunity_difference`
- [ ] `average_odds_difference`
- [ ] `predictive_parity_difference`
- [ ] `theil_index`

Verify: `uv run pytest tests/test_fairness_metrics.py`

### Step 2: Audit Report — `assignment3/audit.py` (10 pts)

- [ ] `run_audit` — compute all metrics for each protected attribute and return structured dict

Verify: `uv run pytest tests/test_audit.py`

### Step 3: Fill In Results — `README.md`

- [ ] Fill in the audit results tables below with your numbers
- [ ] Fill in the mitigation comparison table

### Step 4: Reflection — `REFLECTION.md` (10 pts)

- [ ] Metric conflicts (3 pts) — show a trade-off from your audit
- [ ] Social context (4 pts) — discuss historical bias in the dataset, cite a class reading
- [ ] Metric selection (3 pts) — justify your preferred metric for a loan decision system

### Already Implemented (provided for you)

- `assignment3/data.py` — loads and preprocesses the Adult Income dataset
- `assignment3/model.py` — trains a RandomForestClassifier baseline
- `assignment3/mitigate.py` — reweighing and threshold adjustment
- `assignment3/main.py` — runs the full pipeline

## Running

```bash
# Run all tests
uv run pytest

# Train baseline and view accuracy
uv run python -m assignment3.model

# Run fairness audit
uv run python -m assignment3.audit

# Apply mitigation and compare
uv run python -m assignment3.mitigate

# Run all steps
uv run python -m assignment3.main
```

## Audit Results

<!-- TODO: Fill in your results after running the audit -->

### Protected Attribute: Sex

| Metric | Value | Fair? |
|--------|-------|-------|
| Statistical Parity Difference | | |
| Disparate Impact Ratio | | |
| Equal Opportunity Difference | | |
| Average Odds Difference | | |
| Predictive Parity Difference | | |
| Theil Index | | |

### Protected Attribute: Race

| Metric | Value | Fair? |
|--------|-------|-------|
| Statistical Parity Difference | | |
| Disparate Impact Ratio | | |
| Equal Opportunity Difference | | |
| Average Odds Difference | | |
| Predictive Parity Difference | | |
| Theil Index | | |

## Mitigation Results

**Method used:**

| Metric | Before | After | Improved? |
|--------|--------|-------|-----------|
| Statistical Parity Difference | | | |
| Disparate Impact Ratio | | | |
| Equal Opportunity Difference | | | |
| Average Odds Difference | | | |
| Predictive Parity Difference | | | |

## Key Findings

<!-- TODO: Summarize your findings in 2-3 paragraphs -->
