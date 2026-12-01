"""Simple classification and outreach benchmarks for customer churn."""

from numbers import Integral

import numpy as np
import pandas as pd

from src.outreach import _budget_fraction, rank_customers


def _validate_count(count: int, name: str) -> None:
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


def majority_class_baseline(customer_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return no-churn predictions and zero positive-class scores."""
    _validate_count(customer_count, "Customer count")
    return np.zeros(customer_count, dtype=int), np.zeros(customer_count)


def random_outreach_scores(customer_count: int) -> np.ndarray:
    """Return equal scores so the shared tie rule gives a random ranking."""
    _validate_count(customer_count, "Customer count")
    return np.zeros(customer_count)


def contract_outreach_scores(features: pd.DataFrame) -> pd.Series:
    """Score exact Month-to-month contracts as 1 and all others as 0.

    Missing contracts receive 0. Keep the row index for outreach_metrics().
    These scores express priority and carry no probability interpretation.
    """
    if not isinstance(features, pd.DataFrame):
        raise ValueError("Features must be a DataFrame with a Contract column.")
    contracts = features.get("Contract")
    if not isinstance(contracts, pd.Series):
        raise ValueError("Features must contain exactly one Contract column.")
    return contracts.eq("Month-to-month").fillna(False).astype(int)


def select_outreach_customers(scores, *, budget: float = 0.20,
                              seed: int = 42) -> np.ndarray:
    """Select row positions for either outreach baseline without labels.

    Pass the same scores, budget, and seed to outreach_metrics() to measure
    realized performance once outcomes are available.
    """
    budget_fraction = _budget_fraction(budget)
    ranked = rank_customers(scores, seed=seed)
    return ranked[:int(budget_fraction * len(ranked))]


def expected_random_outreach(customer_count: int, churner_count: int, *,
                             budget: float = 0.20) -> dict[str, int | float]:
    """Return theoretical means for uniform selection without replacement.

    Counts can be fractional expectations. Undefined ratios are zero, as
    in outreach_metrics(). The result is independent of any realized draw.
    """
    _validate_count(customer_count, "Customer count")
    _validate_count(churner_count, "Churner count")
    customer_count, churner_count = int(customer_count), int(churner_count)
    if churner_count > customer_count:
        raise ValueError("Churner count cannot exceed customer count.")

    selected = int(_budget_fraction(budget) * customer_count)
    contacted = selected / customer_count if customer_count else 0.0
    return {
        "customers_selected": selected,
        "expected_churners_identified": churner_count * contacted,
        "expected_non_churners_selected": (customer_count - churner_count) * contacted,
        "expected_recall": contacted if churner_count else 0.0,
        "expected_precision": churner_count / customer_count if selected else 0.0,
        "contacted_fraction": contacted,
        "expected_lift": 1.0 if selected and churner_count else 0.0,
    }
