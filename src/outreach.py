"""Rank customers and score churn recall under a fixed outreach budget."""

from fractions import Fraction
from functools import partial
from numbers import Real

import numpy as np
import pandas as pd


def rank_customers(probabilities, *, seed: int = 42) -> np.ndarray:
    """Return row positions in descending probability order, with seeded ties."""
    scores = np.asarray(probabilities)
    if scores.ndim != 1 or np.iscomplexobj(scores):
        raise ValueError("Probabilities must be a one-dimensional array of real numbers.")
    try:
        if scores.dtype.kind != "f":
            scores = scores.astype(float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Probabilities must be finite numbers between 0 and 1.") from error
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Probabilities must be finite numbers between 0 and 1.")

    # A stable sort preserves the same seeded row order within every tie.
    tie_order = np.random.default_rng(seed).permutation(len(scores))
    return tie_order[np.argsort(-scores[tie_order], kind="stable")]


def _budget_fraction(budget: float) -> Fraction:
    if isinstance(budget, bool) or not isinstance(budget, Real) or not 0 <= budget <= 1:
        raise ValueError("Budget must be a finite number between 0 and 1.")
    # Use the supplied decimal value so, for example, 0.58 of 50 selects 29.
    return Fraction(str(budget))


def outreach_metrics(labels, probabilities, *, budget: float = 0.20,
                     seed: int = 42) -> dict[str, int | float]:
    """Score the top floor(budget * N) rows, reporting undefined ratios as 0.

    Two Series are matched by index, with probability order defining row
    positions for ties. If either input is an array, matching is positional.
    Lift is recall divided by the actual contacted fraction.
    """
    budget_fraction = _budget_fraction(budget)
    ranking = rank_customers(probabilities, seed=seed)
    if isinstance(labels, pd.Series) and isinstance(probabilities, pd.Series):
        if not labels.index.equals(probabilities.index):
            if (not labels.index.is_unique or not probabilities.index.is_unique
                    or len(labels) != len(probabilities)
                    or not probabilities.index.isin(labels.index).all()):
                raise ValueError("Label and probability Series must have matching indexes.")
            labels = labels.reindex(probabilities.index)

    outcomes = np.asarray(labels)
    if outcomes.ndim != 1 or len(outcomes) != len(ranking):
        raise ValueError("Labels must be one-dimensional and match the probability count.")
    if not pd.Series(outcomes).isin([0, 1]).all():
        raise ValueError("Labels must be binary (0 or 1).")

    customers = len(ranking)
    selected = int(budget_fraction * customers)
    churners = int(np.count_nonzero(outcomes == 1))
    identified = int(np.count_nonzero(outcomes[ranking[:selected]] == 1))
    recall = identified / churners if churners else 0.0
    contacted = selected / customers if customers else 0.0
    return {
        "customers_selected": selected,
        "churners_identified": identified,
        "non_churners_selected": selected - identified,
        "recall": recall,
        "precision": identified / selected if selected else 0.0,
        "contacted_fraction": contacted,
        "lift": recall / contacted if contacted else 0.0,
    }


def _score_recall(estimator, X, y, *, budget: float, seed: int) -> float:
    positive_column = np.flatnonzero(np.asarray(estimator.classes_) == 1)
    if positive_column.size != 1:
        raise ValueError("Estimator classes must contain positive label 1 exactly once.")
    probabilities = np.asarray(estimator.predict_proba(X))[:, positive_column[0]]
    return outreach_metrics(y, probabilities, budget=budget, seed=seed)["recall"]


def make_outreach_recall_scorer(*, budget: float = 0.20, seed: int = 42):
    """Return a GridSearchCV scorer that applies the budget per validation fold."""
    _budget_fraction(budget)
    return partial(_score_recall, budget=budget, seed=seed)
