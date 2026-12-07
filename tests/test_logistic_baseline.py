"""Verify logistic fit boundaries and the raw probability contract."""

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.configuration import validate_configuration
from src.presets import apply_preset, load_preset
from src.utilities.logistic_baseline import (
    comparison_cohort,
    fit_logistic,
    log_softmax,
    logistic_log_probabilities,
    score_arm,
)
from src.utilities.preprocessing import RawDataset


def test_configuration():
    """Accept legacy settings and reject an incompatible or invalid flag."""
    params = apply_preset(load_preset("quick_demo")).configuration
    assert params["evaluate"]["logistic_baseline"] is True
    incompatible = deepcopy(params)
    incompatible["default_model"] = "gat"
    for setting in (True, "true", 1, None):
        incompatible["evaluate"]["logistic_baseline"] = setting
        assert any(
            issue.path == "evaluate.logistic_baseline" and issue.severity == "error"
            for issue in validate_configuration(incompatible).issues
        )
    incompatible["evaluate"]["logistic_baseline"] = False
    assert validate_configuration(incompatible).is_valid
    incompatible["evaluate"].pop("logistic_baseline")
    assert validate_configuration(incompatible).is_valid


@pytest.mark.parametrize("classes", [2, 3])
def test_logistic_fit_and_cohort(classes, monkeypatch):
    """Fit only the transformed development features and retain test order."""
    labels = np.tile(np.arange(classes), 3)
    features = np.arange(len(labels) * 2, dtype=np.float64).reshape(-1, 2)
    raw = RawDataset(
        features,
        np.zeros((len(labels), 3)),
        ("x", "y"),
        tuple(f"class {i}" for i in range(classes)),
        tuple(str(i) for i in range(len(labels))),
        labels,
    )
    indices = np.arange(classes)
    test_rows = np.arange(3 * classes - 1, 2 * classes - 1, -1)
    test_ids = tuple(raw.sample_ids[index] for index in test_rows)
    state = Mock()
    state.transform.side_effect = lambda values, names: values * 2
    original_fit = LogisticRegression.fit
    expected_y = labels[indices]

    def fit(estimator, values, labels_in):
        np.testing.assert_array_equal(values, features[indices] * 2)
        np.testing.assert_array_equal(labels_in, expected_y)
        return original_fit(estimator, values, labels_in)

    monkeypatch.setattr(LogisticRegression, "fit", fit)
    fitted = fit_logistic(raw, state, indices, 42)
    np.testing.assert_array_equal(state.transform.call_args.args[0], features[indices])
    assert state.transform.call_args.args[1] == raw.feature_names
    scores = logistic_log_probabilities(fitted, state, raw, test_rows)
    np.testing.assert_allclose(
        np.exp(scores), fitted.predict_proba(features[test_rows] * 2)
    )
    cohort = comparison_cohort(raw, test_rows, test_ids)
    assert cohort["true_labels"] == labels[test_rows].tolist()
    assert cohort["status"] == "complete"
    assert (
        comparison_cohort(raw, test_rows[:1], test_ids[:1])["status"] == "unavailable"
    )
    with pytest.raises(ValueError, match="ordered split"):
        comparison_cohort(raw, test_rows, test_ids[::-1])
    with pytest.raises(ValueError, match="ordered split"):
        comparison_cohort(raw, np.repeat(test_rows[0], 2), test_ids[:1] * 2)
    with pytest.raises(ValueError, match="every class"):
        fit_logistic(raw, state, indices[:-1], 42)

    monkeypatch.setattr(LogisticRegression, "fit", Mock(side_effect=ConvergenceWarning))
    with pytest.raises(ValueError, match="did not converge"):
        fit_logistic(raw, state, indices, 42)


def test_scoring_preserves_ties_and_extreme_finite_log_probabilities():
    """Use canonical ties and compute log loss without probability underflow."""
    labels, support = np.array([0, 1]), np.array([1, 1])
    scores = log_softmax(np.array([[1e300, 1e300], [1e300, -1e300]]))
    result = score_arm(scores, labels, support)
    assert result["predicted_labels"] == [0, 0]
    assert result["balanced_accuracy"] == 0.5
    assert result["log_loss"] == pytest.approx(1e300)
    with pytest.raises(ValueError, match="Invalid"):
        score_arm(np.zeros((2, 2)), labels, support)
    with pytest.raises(ValueError, match="Invalid"):
        score_arm(np.full((2, 2), np.nan), labels, support)
