"""Classification, calibration, selective-prediction, and boundary metrics."""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import (
    accuracy_score, adjusted_mutual_info_score, adjusted_rand_score,
    average_precision_score, completeness_score, f1_score,
    fowlkes_mallows_score, homogeneity_score, log_loss, matthews_corrcoef,
    normalized_mutual_info_score, precision_recall_fscore_support,
    precision_score, recall_score, roc_auc_score,
)


METRIC_NAMES = (
    "ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity",
    "Accuracy", "Precision", "Recall", "F1", "MCC", "PR-AUC",
)


def _normalise_probabilities(scores):
    value = np.asarray(scores, dtype=np.float64)
    value = np.clip(value, 1e-12, None)
    return value / value.sum(axis=1, keepdims=True)


def _macro_pr_auc(y_true, scores, classes):
    if scores is None or not len(y_true):
        return np.nan
    scores = _normalise_probabilities(scores)
    values = []
    for index, label in enumerate(classes):
        binary = (y_true == label).astype(np.int8)
        if binary.any():
            values.append(average_precision_score(binary, scores[:, index]))
    return float(np.mean(values)) if values else np.nan


def metric_set(y_true, y_pred, scores, classes):
    y_true = np.asarray(y_true, dtype=object).astype(str)
    y_pred = np.asarray(y_pred, dtype=object).astype(str)
    classes = [str(item) for item in classes]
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


def comparison_metrics(y_true, classifier_pred, refined_pred, classes, probabilities):
    y_true = np.asarray(y_true, dtype=object).astype(str)
    classifier_pred = np.asarray(classifier_pred, dtype=object).astype(str)
    refined_pred = np.asarray(refined_pred, dtype=object).astype(str)
    class_index = {label: index for index, label in enumerate(classes)}
    refined_scores = np.zeros((len(refined_pred), len(classes)), dtype=np.float64)
    for row, label in enumerate(refined_pred):
        if label in class_index:
            refined_scores[row, class_index[label]] = 1.0
    result = {"n_test": int(len(y_true))}
    method_values = {}
    for prefix, predicted, scores in (
        ("classifier", classifier_pred, probabilities),
        ("refined", refined_pred, refined_scores),
    ):
        method_values[prefix] = metric_set(y_true, predicted, scores, classes)
        result.update({
            f"{prefix}_{key}": value
            for key, value in method_values[prefix].items()
        })
    result.update({
        f"refined_minus_classifier_{key}": (
            method_values["refined"][key] - method_values["classifier"][key]
        )
        for key in METRIC_NAMES
    })
    return result


def per_class_metrics(y_true, classifier_pred, refined_pred, classes, base):
    rows = []
    for method, predicted in (
        ("classifier", classifier_pred), ("refined", refined_pred)
    ):
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, predicted, labels=classes, zero_division=0
        )
        for index, label in enumerate(classes):
            rows.append({
                **base, "method": method, "layer": label,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]), "f1": float(f1[index]),
            })
    return rows


def expected_calibration_error(y_true, probabilities, classes, n_bins=10):
    probabilities = _normalise_probabilities(probabilities)
    index = {label: i for i, label in enumerate(classes)}
    truth = np.asarray([index[str(label)] for label in y_true], dtype=np.int64)
    predicted = probabilities.argmax(1)
    confidence = probabilities.max(1)
    correct = predicted == truth
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece, rows = 0.0, []
    for bin_index in range(len(edges) - 1):
        lower, upper = edges[bin_index], edges[bin_index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if bin_index == len(edges) - 2 else confidence < upper
        )
        if not mask.any():
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        fraction = float(mask.mean())
        ece += fraction * abs(accuracy - mean_confidence)
        rows.append({
            "bin": bin_index, "lower": lower, "upper": upper,
            "n": int(mask.sum()), "accuracy": accuracy,
            "mean_confidence": mean_confidence,
        })
    return float(ece), rows


def probability_metrics(y_true, probabilities, classes, n_bins=10):
    y_true = np.asarray(y_true, dtype=object).astype(str)
    if not len(y_true):
        empty = {
            "log_loss": np.nan, "brier": np.nan, "ece": np.nan,
            "error_detection_AUROC": np.nan,
            "error_detection_AUPRC": np.nan,
        }
        return empty, []
    probabilities = _normalise_probabilities(probabilities)
    class_index = {label: index for index, label in enumerate(classes)}
    truth_index = np.asarray([class_index[label] for label in y_true], dtype=np.int64)
    one_hot = np.eye(len(classes), dtype=np.float64)[truth_index]
    ece, bins = expected_calibration_error(y_true, probabilities, classes, n_bins)
    predicted = probabilities.argmax(1)
    error = (predicted != truth_index).astype(np.int8)
    uncertainty = 1.0 - probabilities.max(1)
    if len(np.unique(error)) == 2:
        error_auroc = float(roc_auc_score(error, uncertainty))
        error_auprc = float(average_precision_score(error, uncertainty))
    else:
        error_auroc = error_auprc = np.nan
    return {
        "log_loss": float(log_loss(y_true, probabilities, labels=classes)),
        "brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "ece": ece,
        "error_detection_AUROC": error_auroc,
        "error_detection_AUPRC": error_auprc,
    }, bins


def uncertainty_columns(probabilities):
    probabilities = _normalise_probabilities(probabilities)
    ordered = np.sort(probabilities, axis=1)
    maximum = ordered[:, -1]
    second = ordered[:, -2] if probabilities.shape[1] > 1 else np.zeros(len(maximum))
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1)
    entropy_normalised = entropy / max(np.log(probabilities.shape[1]), 1e-12)
    return {
        "max_probability": maximum.astype(np.float32),
        "second_probability": second.astype(np.float32),
        "probability_margin": (maximum - second).astype(np.float32),
        "predictive_entropy": entropy.astype(np.float32),
        "predictive_entropy_normalised": entropy_normalised.astype(np.float32),
    }


def selective_prediction_rows(
    y_true, classifier_pred, refined_pred, classifier_confidence,
    refined_confidence, coverages, base,
):
    y_true = np.asarray(y_true, dtype=object).astype(str)
    if not len(y_true):
        return []
    rows = []
    for method, predicted, confidence in (
        ("classifier", classifier_pred, classifier_confidence),
        ("refined", refined_pred, refined_confidence),
    ):
        predicted = np.asarray(predicted, dtype=object).astype(str)
        confidence = np.asarray(confidence, dtype=float)
        order = np.argsort(-confidence, kind="stable")
        for coverage in coverages:
            count = max(1, int(np.ceil(float(coverage) * len(order))))
            keep = order[:count]
            accuracy = float(accuracy_score(y_true[keep], predicted[keep]))
            rows.append({
                **base, "method": method, "coverage": float(coverage),
                "n_retained": int(count), "accuracy": accuracy,
                "risk": float(1.0 - accuracy),
                "macro_f1": float(f1_score(
                    y_true[keep], predicted[keep], average="macro", zero_division=0
                )),
                "mean_confidence": float(confidence[keep].mean()),
            })
    return rows


def boundary_statistics(coords, truth, entropy, confidence, k=6):
    coords = np.asarray(coords, dtype=float)[:, :2]
    truth = np.asarray(truth, dtype=object)
    labelled = np.asarray([item is not None and str(item) != "nan" for item in truth])
    boundary = np.zeros(len(truth), dtype=bool)
    if labelled.sum() > 1:
        query_k = min(int(k) + 1, int(labelled.sum()))
        labelled_index = np.flatnonzero(labelled)
        _, local = cKDTree(coords[labelled]).query(coords[labelled], k=query_k)
        if np.asarray(local).ndim == 1:
            local = np.asarray(local)[:, None]
        neighbor_global = labelled_index[np.asarray(local)[:, 1:]]
        labels = truth.astype(str)
        boundary[labelled_index] = np.any(
            labels[neighbor_global] != labels[labelled_index, None], axis=1
        )
    distance = np.full(len(truth), np.nan, dtype=np.float32)
    if boundary.any():
        distance[labelled] = cKDTree(coords[boundary]).query(coords[labelled], k=1)[0]
    valid = labelled
    entropy = np.asarray(entropy, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    target = boundary[valid].astype(np.int8)
    if len(np.unique(target)) == 2:
        auroc = float(roc_auc_score(target, entropy[valid]))
        auprc = float(average_precision_score(target, entropy[valid]))
    else:
        auroc = auprc = np.nan
    row = {
        "n_labelled": int(valid.sum()), "n_boundary": int(boundary[valid].sum()),
        "boundary_entropy_mean": float(np.mean(entropy[valid & boundary])) if (valid & boundary).any() else np.nan,
        "interior_entropy_mean": float(np.mean(entropy[valid & ~boundary])) if (valid & ~boundary).any() else np.nan,
        "boundary_confidence_mean": float(np.mean(confidence[valid & boundary])) if (valid & boundary).any() else np.nan,
        "interior_confidence_mean": float(np.mean(confidence[valid & ~boundary])) if (valid & ~boundary).any() else np.nan,
        "boundary_detection_AUROC": auroc,
        "boundary_detection_AUPRC": auprc,
    }
    return boundary, distance, row
