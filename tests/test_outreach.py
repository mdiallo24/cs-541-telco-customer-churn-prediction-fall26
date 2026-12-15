from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.outreach import make_outreach_recall_scorer, outreach_metrics, rank_customers


def test_ranking_is_descending_and_does_not_modify_scores():
    scores = np.array([0.2, 1.0, 0.0, 0.8])
    np.testing.assert_array_equal(rank_customers(scores), [1, 3, 0, 2])
    np.testing.assert_array_equal(scores, [0.2, 1.0, 0.0, 0.8])


def test_metrics_use_rounded_contact_fraction_for_lift():
    scores = np.arange(12, 0, -1) / 12
    labels = [1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    assert outreach_metrics(labels, scores) == pytest.approx({
        "customers_selected": 2,
        "churners_identified": 1,
        "non_churners_selected": 1,
        "recall": 1 / 3,
        "precision": 0.5,
        "contacted_fraction": 2 / 12,
        "lift": 2,
    })
    assert outreach_metrics([1] * 50, [0.5] * 50, budget=0.58)["customers_selected"] == 29


def test_ties_use_same_seeded_row_order_across_models_and_calls():
    scores = np.array([0.3, 0.8, 0.3, 0.8, 0.8, 0.1])
    other_scores = np.array([0.4, 0.9, 0.1, 0.9, 0.9, 0.2])
    tie_order = np.random.default_rng(42).permutation(len(scores))
    expected = np.concatenate([
        tie_order[scores[tie_order] == score] for score in [0.8, 0.3, 0.1]
    ])
    np.testing.assert_array_equal(rank_customers(scores), expected)
    np.testing.assert_array_equal(rank_customers(scores, seed=42), expected)
    np.testing.assert_array_equal(rank_customers(other_scores)[:3], expected[:3])


def test_all_equal_scores_select_same_rows_regardless_of_labels():
    scores = np.full(10, 0.5)
    seed = 7
    expected = np.random.default_rng(seed).permutation(len(scores))
    np.testing.assert_array_equal(rank_customers(scores, seed=seed), expected)
    np.testing.assert_array_equal(rank_customers(scores, seed=seed)[:2], expected[:2])
    # Move a single positive through every position to reveal the selected set.
    identified = [
        outreach_metrics(labels, scores, seed=seed)["churners_identified"]
        for labels in np.eye(len(scores), dtype=int)
    ]
    assert set(np.flatnonzero(identified)) == set(expected[:2])


def test_series_align_by_label_and_mixed_inputs_remain_positional():
    scores = pd.Series([0.9, 0.1], index=["a", "b"])
    labels = pd.Series([0, 1], index=["b", "a"])
    assert outreach_metrics(labels, scores, budget=0.5)["recall"] == 1
    assert outreach_metrics(labels, scores.to_numpy(), budget=0.5)["recall"] == 0
    assert labels.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("labels", "scores", "budget", "selected", "recall", "precision", "fraction", "lift"),
    [
        ([1, 0], [0.9, 0.1], 0, 0, 0, 0, 0, 0),
        ([1, 0], [0.9, 0.1], 0.2, 0, 0, 0, 0, 0),
        ([1, 0], [0.9, 0.1], 1, 2, 1, 0.5, 1, 1),
        ([0, 0], [0.9, 0.1], 0.5, 1, 0, 0, 0.5, 0),
        ([], [], 1, 0, 0, 0, 0, 0),
    ],
)
def test_edge_budgets(labels, scores, budget, selected, recall, precision, fraction, lift):
    result = outreach_metrics(labels, scores, budget=budget)
    assert result == pytest.approx({
        "customers_selected": selected,
        "churners_identified": int(recall),
        "non_churners_selected": selected - int(recall),
        "recall": recall,
        "precision": precision,
        "contacted_fraction": fraction,
        "lift": lift,
    })


@pytest.mark.parametrize("scores", [[[0.5]], [np.nan], [np.inf], [-0.1], [1.1], [0.5j], ["bad"]])
def test_invalid_probabilities(scores):
    with pytest.raises(ValueError, match="Probabilities"):
        rank_customers(scores)


@pytest.mark.parametrize("labels", [[], [[1]], [2], [np.nan], [pd.NA], ["1"]])
def test_invalid_labels(labels):
    with pytest.raises(ValueError, match="Labels"):
        outreach_metrics(labels, [0.5])


@pytest.mark.parametrize("budget", [-0.1, 1.1, np.nan, np.inf, "0.2", True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="Budget"):
        outreach_metrics([1], [0.5], budget=budget)
    with pytest.raises(ValueError, match="Budget"):
        make_outreach_recall_scorer(budget=budget)


def test_mismatched_series_indexes_are_rejected():
    with pytest.raises(ValueError, match="matching indexes"):
        outreach_metrics(pd.Series([1], index=["a"]), pd.Series([0.5], index=["b"]))


def test_scorer_looks_up_positive_probability_by_class_label():
    estimator = SimpleNamespace(
        classes_=[1, 0],
        predict_proba=lambda X: [[0.9, 0.1], [0.2, 0.8]],
    )
    assert make_outreach_recall_scorer(budget=0.5)(estimator, None, [1, 0]) == 1
    estimator.classes_ = [0]
    with pytest.raises(ValueError, match="positive label 1"):
        make_outreach_recall_scorer()(estimator, None, [1, 0])


def test_grid_search_applies_default_budget_to_each_validation_fold():
    labels = np.tile([0, 0, 0, 1], 4)
    features = labels.reshape(-1, 1)
    search = GridSearchCV(
        make_pipeline(DecisionTreeClassifier(random_state=42)),
        {"decisiontreeclassifier__max_depth": [1, 2]},
        scoring=make_outreach_recall_scorer(),
        cv=StratifiedKFold(n_splits=2),
        error_score="raise",
    ).fit(features, labels)

    # Each fold has eight rows and two positives, with room for one contact.
    for fold in range(2):
        np.testing.assert_array_equal(search.cv_results_[f"split{fold}_test_score"], [0.5, 0.5])
    assert search.best_score_ == 0.5
