"""Requested wide metrics and Scanpy spatial figures for final vs QAOA-refined labels."""

from pathlib import Path

import numpy as np
import pandas as pd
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
from sklearn.preprocessing import label_binarize


METRIC_NAMES = (
    "ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity",
    "Accuracy", "Precision", "Recall", "F1", "MCC", "PR-AUC",
)


def metric_bundle(truth, prediction, probabilities, classes):
    """Return the 12 requested metrics; classification averages are weighted."""
    truth = np.asarray(truth, dtype=str)
    prediction = np.asarray(prediction, dtype=str)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    classes = np.asarray(classes, dtype=str)
    if len(truth) == 0:
        return {name: np.nan for name in METRIC_NAMES}
    result = {
        "ARI": adjusted_rand_score(truth, prediction),
        "NMI": normalized_mutual_info_score(truth, prediction),
        "AMI": adjusted_mutual_info_score(truth, prediction),
        "FMI": fowlkes_mallows_score(truth, prediction),
        "Completeness": completeness_score(truth, prediction),
        "Homogeneity": homogeneity_score(truth, prediction),
        "Accuracy": accuracy_score(truth, prediction),
        "Precision": precision_score(truth, prediction, average="weighted", zero_division=0),
        "Recall": recall_score(truth, prediction, average="weighted", zero_division=0),
        "F1": f1_score(truth, prediction, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(truth, prediction),
        "PR-AUC": np.nan,
    }
    seen = np.isin(truth, classes)
    if seen.any() and len(classes) > 1:
        seen_truth = truth[seen]
        seen_probability = probabilities[seen]
        encoded = label_binarize(seen_truth, classes=classes)
        try:
            if len(classes) == 2:
                result["PR-AUC"] = average_precision_score(
                    encoded.ravel(), seen_probability[:, 1]
                )
            else:
                result["PR-AUC"] = average_precision_score(
                    encoded, seen_probability, average="macro"
                )
        except ValueError:
            result["PR-AUC"] = np.nan
    return {key: float(value) for key, value in result.items()}


def comparison_row(
    subset, label_key, seed, scope, truth,
    final_prediction, final_probability,
    refined_prediction, refined_probability, classes,
):
    row = {
        "subset": subset, "label_key": label_key, "seed": int(seed),
        "scope": scope, "n_test": int(len(truth)),
    }
    for prefix, prediction, probability in (
        ("test_final", final_prediction, final_probability),
        ("test_refined", refined_prediction, refined_probability),
    ):
        values = metric_bundle(truth, prediction, probability, classes)
        row.update({f"{prefix}_{key}": value for key, value in values.items()})
    return row


def save_spatial_png(
    path, coordinates, truth, final_prediction, refined_prediction,
    label_key, subset, seed, mask=None,
):
    """Render truth/final/refined side-by-side using ``sc.pl.spatial``."""
    import anndata
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scanpy as sc
    from scipy.sparse import csr_matrix

    coordinates = np.asarray(coordinates)
    truth = np.asarray(truth, dtype=str)
    final_prediction = np.asarray(final_prediction, dtype=str)
    refined_prediction = np.asarray(refined_prediction, dtype=str)
    if mask is None:
        mask = np.ones(len(truth), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    categories = sorted(
        set(truth[mask]) | set(final_prediction[mask]) | set(refined_prediction[mask]),
        key=str,
    )
    obs = pd.DataFrame(
        {
            f"truth_{label_key}": pd.Categorical(truth[mask], categories=categories),
            "test_final": pd.Categorical(final_prediction[mask], categories=categories),
            "test_refined": pd.Categorical(refined_prediction[mask], categories=categories),
        },
        index=[f"test_cell_{index}" for index in np.flatnonzero(mask)],
    )
    plot_data = anndata.AnnData(
        X=csr_matrix((int(mask.sum()), 1), dtype=np.float32), obs=obs,
    )
    plot_data.obsm["spatial"] = coordinates[mask, :2]
    titles = [
        f"Truth: {label_key}",
        "test_final: spatial_q_hybrid",
        "test_refined: QUBO + QAOA",
    ]
    plot_kwargs = dict(
        color=[f"truth_{label_key}", "test_final", "test_refined"],
        title=titles, spot_size=20, size=0.55, ncols=3,
        frameon=False, show=False,
    )
    try:
        figure = sc.pl.spatial(plot_data, return_fig=True, **plot_kwargs)
    except TypeError:  # compatibility with older Scanpy releases
        figure = sc.pl.spatial(plot_data, **plot_kwargs)
    if not hasattr(figure, "savefig"):
        axes = np.ravel(figure)
        figure = axes[0].figure
    figure.suptitle(f"{subset} | {label_key} | seed {seed}", y=1.01)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)
