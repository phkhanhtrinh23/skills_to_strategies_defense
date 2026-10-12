from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def detection_metrics(
    labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray | None = None
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    negatives = labels == 0
    false_positive_rate = float(predictions[negatives].mean()) if negatives.any() else 0.0
    result = {
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "fpr": false_positive_rate,
    }
    if scores is not None and len(np.unique(labels)) == 2:
        result["auc"] = float(roc_auc_score(labels, scores))
    return result


def threshold_at_fpr(clean_scores: np.ndarray, cap: float) -> float:
    if not 0 < cap < 1:
        raise ValueError("FPR cap must lie strictly between zero and one")
    return float(np.quantile(np.asarray(clean_scores), 1 - cap, method="higher"))


def hit_rate_at_k(recommendations: np.ndarray, targets: list[int], k: int) -> float:
    if not targets or len(recommendations) == 0:
        return 0.0
    target_set = set(targets)
    hits = [bool(target_set.intersection(row[:k].tolist())) for row in recommendations]
    return float(np.mean(hits))


def bootstrap_ci(values: list[float], samples: int = 2000, seed: int = 0) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if len(array) < 2:
        value = float(array[0]) if len(array) else float("nan")
        return value, value
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(array, size=(samples, len(array)), replace=True), axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_bootstrap(
    treatment: list[float], control: list[float], samples: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap over episodes (App. F).

    Episodes are resampled jointly for the two defenders scored on the same attack
    trace. Returns the mean difference, its 95% percentile interval, and the
    one-sided p-value: the fraction of resamples with a difference <= 0.
    """
    difference = np.asarray(treatment, dtype=float) - np.asarray(control, dtype=float)
    if len(difference) == 0:
        return {"diff": float("nan"), "low": float("nan"), "high": float("nan"), "p": float("nan")}
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(difference), size=(samples, len(difference)))
    means = difference[index].mean(axis=1)
    return {
        "diff": float(difference.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "p": float((means <= 0).mean()),
    }
