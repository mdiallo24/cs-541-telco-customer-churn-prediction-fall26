import numpy as np
import pandas as pd
import pytest

from src.baselines import (
    contract_outreach_scores,
    expected_random_outreach,
    majority_class_baseline,
    random_outreach_scores,
    select_outreach_customers,
)
from src.outreach import outreach_metrics, rank_customers


def test_majority_class_always_predicts_no_churn():
    predictions, scores = majority_class_baseline(6)
    np.testing.assert_array_equal(predictions, np.zeros(6, dtype=int))
    np.testing.assert_array_equal(scores, np.zeros(6))
    assert np.issubdtype(predictions.dtype, np.integer)


def test_random_selection_reuses_shared_order_and_exact_budget():
    scores = random_outreach_scores(12)
    np.testing.assert_array_equal(scores, np.zeros(12))
    selected = select_outreach_customers(scores)
    assert len(selected) == 2
    np.testing.assert_array_equal(selected, rank_customers(scores, seed=42)[:2])
    np.testing.assert_array_equal(selected, select_outreach_customers(scores))

    labels = np.zeros(12, dtype=int)
    labels[selected] = 1
    realized = outreach_metrics(labels, scores)
    assert realized["customers_selected"] == 2
    assert realized["churners_identified"] == 2
    assert expected_random_outreach(12, 2)["expected_churners_identified"] == pytest.approx(1 / 3)


def test_random_expectation_uses_contact_fraction_after_rounding():
    assert expected_random_outreach(12, 3) == pytest.approx({
        "customers_selected": 2,
        "expected_churners_identified": 0.5,
        "expected_non_churners_selected": 1.5,
        "expected_recall": 1 / 6,
        "expected_precision": 0.25,
        "contacted_fraction": 1 / 6,
        "expected_lift": 1,
    })
    assert expected_random_outreach(np.int64(50), 10, budget=0.58)["customers_selected"] == 29
    assert len(select_outreach_customers(random_outreach_scores(50), budget=0.58)) == 29


@pytest.mark.parametrize("reverse", [False, True])
def test_contract_rule_prioritizes_monthly_contracts_with_shared_ties(reverse):
    features = pd.DataFrame({
        "Contract": ["Two year", "Month-to-month", "One year", "Month-to-month", "Month-to-month"],
        "Churn": [1, 0, 0, 0, 1],
    }, index=[10, 40, 20, 50, 30])
    if reverse:
        features = features.iloc[::-1]
    scores = contract_outreach_scores(features)
    assert scores.index.equals(features.index)
    tie_order = rank_customers(np.zeros(len(scores)), seed=7)
    expected = [i for i in tie_order if features["Contract"].iloc[i] == "Month-to-month"][:2]
    selected = select_outreach_customers(scores, budget=0.4, seed=7)
    np.testing.assert_array_equal(selected, expected)
    pd.testing.assert_series_equal(scores, contract_outreach_scores(features.assign(Churn=1 - features["Churn"])))
    # Moving the only positive through all positions reveals the exact selected set.
    found = [outreach_metrics(labels, scores, budget=0.4, seed=7)["churners_identified"]
             for labels in np.eye(len(scores), dtype=int)]
    assert set(np.flatnonzero(found)) == set(expected)


def test_contract_rule_fills_remaining_slots_including_missing_contracts():
    features = pd.DataFrame({"Contract": pd.Series(
        [None, "Two year", "Month-to-month", pd.NA, "One year"], dtype="string"
    )})
    scores = contract_outreach_scores(features)
    assert scores.tolist() == [0, 0, 1, 0, 0]
    tie_order = rank_customers(np.zeros(len(scores)))
    expected = [2, *[i for i in tie_order if i != 2][:2]]
    np.testing.assert_array_equal(select_outreach_customers(scores, budget=0.6), expected)

    labels = pd.Series(0, index=scores.index).iloc[::-1]
    labels.loc[2] = 1
    realized = outreach_metrics(labels, scores, budget=0.6)
    assert realized["churners_identified"] == 1
    assert realized["non_churners_selected"] == 2


@pytest.mark.parametrize(("count", "churners", "budget"), [(0, 0, 1), (6, 2, 0), (6, 0, 0.5), (6, 2, 1)])
def test_random_expectation_matches_shared_edge_conventions(count, churners, budget):
    expected = expected_random_outreach(count, churners, budget=budget)
    scores = random_outreach_scores(count)
    realized = outreach_metrics([1] * churners + [0] * (count - churners), scores, budget=budget)
    assert expected == pytest.approx({
        "customers_selected": realized["customers_selected"],
        "expected_churners_identified": realized["churners_identified"],
        "expected_non_churners_selected": realized["non_churners_selected"],
        "expected_recall": realized["recall"],
        "expected_precision": realized["precision"],
        "contacted_fraction": realized["contacted_fraction"],
        "expected_lift": realized["lift"],
    })


def test_empty_baseline_inputs():
    assert all(result.size == 0 for result in majority_class_baseline(0))
    assert select_outreach_customers(random_outreach_scores(0)).size == 0
    assert contract_outreach_scores(pd.DataFrame({"Contract": []})).empty


@pytest.mark.parametrize("count", [-1, 2.5, True, "2"])
def test_invalid_customer_counts(count):
    for baseline in (majority_class_baseline, random_outreach_scores):
        with pytest.raises(ValueError, match="Customer count"):
            baseline(count)
    with pytest.raises(ValueError, match="Customer count"):
        expected_random_outreach(count, 0)


@pytest.mark.parametrize("churners", [-1, 3, 0.5, True])
def test_invalid_churner_counts(churners):
    with pytest.raises(ValueError, match="Churner count"):
        expected_random_outreach(2, churners)


@pytest.mark.parametrize("budget", [-0.1, 1.1, np.nan, "0.2"])
def test_invalid_budgets(budget):
    with pytest.raises(ValueError, match="Budget"):
        select_outreach_customers([0], budget=budget)
    with pytest.raises(ValueError, match="Budget"):
        expected_random_outreach(1, 0, budget=budget)


@pytest.mark.parametrize("features", [[], pd.DataFrame(), pd.DataFrame([[1, 2]], columns=["Contract", "Contract"])])
def test_invalid_contract_features(features):
    with pytest.raises(ValueError, match="Contract column"):
        contract_outreach_scores(features)
