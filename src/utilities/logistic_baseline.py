"""Fit and score the feature-only synthetic final-test reference."""

import json
import warnings
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from src.utilities.model_bundle import CALIBRATION_BINDING
from src.utilities.preprocessing import FittedPreprocessing, RawDataset
from src.utilities.reproducibility import DEFAULT_SEED, derive_seed, validate_seed

COMPARISON_FILE = "baseline_comparison.json"
LOGISTIC_SETTINGS = {
    "penalty": "l2",
    "solver": "lbfgs",
    "C": 1.0,
    "fit_intercept": True,
    "class_weight": "balanced",
    "max_iter": 1000,
    "tol": 0.0001,
}
ARMS = ("gcn", "logistic")


def logistic_seed(params: dict, cycle: int) -> int | None:
    """Use the same seed convention as the deployed model refit."""
    seed = validate_seed(params["train"].get("seed", DEFAULT_SEED), "train.seed")
    return derive_seed(seed, "train", cycle, "final_refit")


def fit_logistic(
    raw: RawDataset,
    state: FittedPreprocessing,
    rows: NDArray[np.int64],
    seed: int | None,
) -> LogisticRegression:
    """Fit the reference on the verified development rows in float64."""
    if raw.labels is None:
        raise ValueError("Logistic regression requires development labels.")
    labels = raw.labels[rows]
    classes = np.arange(len(raw.class_names))
    if not np.array_equal(np.unique(labels), classes):
        raise ValueError("Logistic regression requires every class in development.")
    model = LogisticRegression(**LOGISTIC_SETTINGS, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        try:
            model.fit(state.transform(raw.features[rows], raw.feature_names), labels)
        except ConvergenceWarning as error:
            raise ValueError("Logistic regression did not converge.") from error
    if (
        not np.array_equal(model.classes_, classes)
        or not np.isfinite(model.coef_).all()
        or not np.isfinite(model.intercept_).all()
        or np.any(model.n_iter_ >= LOGISTIC_SETTINGS["max_iter"])
    ):
        raise ValueError("Invalid logistic fit or exhausted iteration budget.")
    return model


def log_softmax(logits: NDArray) -> NDArray[np.float64]:
    """Normalize logits while retaining small probabilities in log space."""
    values = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Final-test logits must be finite.")
    shifted = values - values.max(axis=1, keepdims=True)
    return shifted - logsumexp(shifted, axis=1, keepdims=True)


def logistic_log_probabilities(
    model: LogisticRegression,
    state: FittedPreprocessing,
    raw: RawDataset,
    rows: NDArray,
) -> NDArray[np.float64]:
    """Score focal features with canonical binary or multiclass probabilities."""
    logits = model.decision_function(
        state.transform(raw.features[rows], raw.feature_names)
    )
    if logits.ndim == 1:
        logits = np.column_stack((np.zeros(len(rows)), logits))
    return log_softmax(logits)


def score_arm(log_probs: NDArray, labels: NDArray, support: NDArray) -> dict:
    """Check retained probabilities and calculate equally weighted row log loss."""
    if (
        log_probs.shape != (len(labels), len(support))
        or not np.isfinite(log_probs).all()
        or not np.allclose(logsumexp(log_probs, axis=1), 0, rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid final-test log probabilities.")
    predicted = log_probs.argmax(axis=1)
    correct = np.bincount(labels[predicted == labels], minlength=len(support))
    recalls = correct / support
    selected = log_probs[np.arange(len(labels)), labels]
    # Divide before summing so large finite log losses do not overflow.
    loss = -float(np.sum(selected / len(labels)))
    return {
        "predicted_labels": predicted.tolist(),
        "log_probabilities": log_probs.tolist(),
        "balanced_accuracy": float(recalls.mean()),
        "recall": recalls.tolist(),
        "log_loss": loss,
    }


def comparison_metadata(
    directory: Path,
    cycle: int,
    raw: RawDataset,
    split_digest: str,
    bundle: dict,
    partition_digest: str,
    seed: int | None,
) -> dict:
    """Bind the comparison to the exact cohort, model and evaluation outputs."""
    return {
        "version": 1,
        "cycle": cycle,
        "producer": f"evaluate_cycle_{cycle}",
        "model": "gcn",
        "dataset_sha256": raw.dataset_sha256,
        "test_split_sha256": split_digest,
        "development_partition_sha256": partition_digest,
        "weights_sha256": bundle["weights_sha256"],
        "preprocessing_sha256": bundle["preprocessing_sha256"],
        "evaluation_sha256": {
            name: sha256((directory / name).read_bytes()).hexdigest()
            for name in ("metrics.json", CALIBRATION_BINDING)
        },
        "feature_names": list(raw.feature_names),
        "class_names": list(raw.class_names),
        "logistic_settings": {**LOGISTIC_SETTINGS, "random_state": seed},
        "probabilities": "before_calibration",
    }


def comparison_cohort(raw: RawDataset, test_rows: NDArray, sample_ids: tuple) -> dict:
    """Check ordered final-test identity and determine canonical class coverage."""
    ids = [raw.sample_ids[row] for row in test_rows]
    if tuple(ids) != tuple(sample_ids) or len(set(ids)) != len(ids):
        raise ValueError("Final-test score IDs differ from the verified ordered split.")
    if raw.labels is None:
        raise ValueError("Final-test labels are required.")
    labels = raw.labels[test_rows]
    support = np.bincount(labels, minlength=len(raw.class_names))
    missing = [
        name for name, count in zip(raw.class_names, support, strict=True) if not count
    ]
    return {
        "status": "unavailable" if missing else "complete",
        "sample_ids": ids,
        "true_labels": labels.tolist(),
        "support": support.tolist(),
        "missing_classes": missing,
    }


def write_comparison(
    directory: Path, metadata: dict, cohort: dict, fit: LogisticRegression, scores: dict
) -> None:
    """Stage a data-only companion, retaining raw scores when all classes occur."""
    arms = {}
    if cohort["status"] == "complete":
        labels = np.asarray(cohort["true_labels"])
        support = np.asarray(cohort["support"])
        arms = {name: score_arm(scores[name], labels, support) for name in ARMS}
    record = {
        **metadata,
        **cohort,
        "iterations": fit.n_iter_.tolist(),
        "arms": arms,
    }
    (directory / COMPARISON_FILE).write_text(
        json.dumps(record, allow_nan=False) + "\n", encoding="utf-8"
    )
