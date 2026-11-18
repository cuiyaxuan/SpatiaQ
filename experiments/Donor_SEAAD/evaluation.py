"""Comprehensive test-set metrics for classifier and spatially refined labels."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    completeness_score,
    f1_score,
    fowlkes_mallows_score,
    homogeneity_score,
    matthews_corrcoef,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)


METRIC_NAMES = (
    "ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity",
    "Accuracy", "Precision", "Recall", "F1", "MCC", "PR-AUC",
)


def _macro_pr_auc(y_true, scores, classes):
    """Macro one-vs-rest average precision over classes present in y_true."""
    if scores is None or not len(y_true):
        return np.nan
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(y_true), len(classes)):
        raise ValueError(
            f"score matrix has shape {scores.shape}; expected {(len(y_true), len(classes))}"
        )
    values = []
    for index, label in enumerate(classes):
        binary = (y_true == label).astype(np.int8)
        if binary.any():
            values.append(average_precision_score(binary, scores[:, index]))
    return float(np.mean(values)) if values else np.nan


def _metric_set(y_true, y_pred, scores, classes):
    if not len(y_true):
        return {name: np.nan for name in METRIC_NAMES}
    return {
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "AMI": float(adjusted_mutual_info_score(y_true, y_pred)),
        "FMI": float(fowlkes_mallows_score(y_true, y_pred)),
        "Completeness": float(completeness_score(y_true, y_pred)),
        "Homogeneity": float(homogeneity_score(y_true, y_pred)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "PR-AUC": _macro_pr_auc(y_true, scores, classes),
    }


def comparison_metrics(y_true, final_pred, refined_pred, classes, final_scores):
    """Return the exact ``test_final_*`` and ``test_refined_*`` output schema.

    ``final`` is the neural classifier output. ``refined`` is the QUBO/QAOA
    label. Since refinement produces hard labels rather than posterior scores,
    refined PR-AUC is computed from one-hot refined predictions.
    """
    y_true = np.asarray(y_true, dtype=object).astype(str)
    final_pred = np.asarray(final_pred, dtype=object).astype(str)
    refined_pred = np.asarray(refined_pred, dtype=object).astype(str)
    classes = [str(value) for value in classes]
    final_scores = np.asarray(final_scores, dtype=np.float64)
    class_index = {label: index for index, label in enumerate(classes)}
    refined_scores = np.zeros((len(refined_pred), len(classes)), dtype=np.float64)
    for row, label in enumerate(refined_pred):
        if label in class_index:
            refined_scores[row, class_index[label]] = 1.0
    result = {"n_test": int(len(y_true))}
    for prefix, predicted, scores in (
        ("test_final", final_pred, final_scores),
        ("test_refined", refined_pred, refined_scores),
    ):
        values = _metric_set(y_true, predicted, scores, classes)
        result.update({f"{prefix}_{name}": value for name, value in values.items()})
    return result
