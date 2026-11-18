"""Full held-out-slice labels, probabilities, uncertainty, and H3 diagnostics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc


LAYER_COLORS = {
    "Layer_1": "#1f77b4", "Layer_2": "#ff7f0e", "Layer_3": "#2ca02c",
    "Layer_4": "#d62728", "Layer_5": "#9467bd", "Layer_6": "#8c564b",
    "WM": "#e377c2",
}


def _palette(adata, key, preferred):
    values = adata.obs[key].astype("string")
    present = set(values.dropna().astype(str))
    categories = [item for item in preferred if item in present]
    categories.extend(sorted(present - set(categories)))
    adata.obs[key] = pd.Categorical(values, categories=categories)
    fallback = ("#17becf", "#bcbd22", "#7f7f7f", "#aec7e8")
    adata.uns[f"{key}_colors"] = np.asarray([
        preferred.get(item, fallback[index % len(fallback)])
        for index, item in enumerate(categories)
    ], dtype=object)


def _spot_size(coords):
    if len(coords) < 2:
        return 20.0
    span = np.ptp(np.asarray(coords, dtype=float), axis=0)
    positive = span[span > 0]
    return max(float(positive.min()) / max(np.sqrt(len(coords)), 1.0), 1.0)


def _axes(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(np.asarray(value, dtype=object).flat)
    return [value]


def _spatial(adata, colors, titles, path, spatial_key="spatial", cmap=None, dpi=220):
    colors = [colors] if isinstance(colors, str) else list(colors)
    kwargs = {
        "color": colors, "basis": spatial_key, "ncols": min(len(colors), 4),
        "frameon": True, "legend_loc": "right margin", "legend_fontsize": 8,
        "na_color": "#d9d9d9", "title": titles, "show": False,
    }
    if cmap is not None:
        kwargs["cmap"] = cmap
    spatial = adata.uns.get("spatial", {})
    if isinstance(spatial, dict) and spatial:
        kwargs["library_id"] = next(iter(spatial))
    else:
        kwargs["img"] = None
        kwargs["spot_size"] = _spot_size(adata.obsm[spatial_key])
    with plt.rc_context({"figure.figsize": (5.7 * min(len(colors), 4), 5.7)}):
        axes = _axes(sc.pl.spatial(adata, **kwargs))
    for axis in axes:
        axis.set_facecolor("white")
        axis.set_xlabel("spatial1")
        axis.set_ylabel("spatial2")
    figure = axes[0].figure
    figure.patch.set_facecolor("white")
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def save_fold_figures(adata, fold_id, output_dir, classes, reliability, selective, cfg):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in (
        cfg.label_key, "loso_consensus_classifier_label", "loso_consensus_qaoa_label"
    ):
        _palette(adata, key, LAYER_COLORS)
    _palette(adata, "loso_region", {
        "original_diag10": "#ff7f0e", "outside_original_diag10": "#1f77b4"
    })
    _palette(adata, "loso_qaoa_changed", {
        "unchanged": "#bdbdbd", "changed": "#d62728"
    })
    _spatial(
        adata,
        [cfg.label_key, "loso_consensus_classifier_label", "loso_consensus_qaoa_label"],
        ["Ground truth", "Classifier consensus", "Refined QAOA consensus"],
        output_dir / "01_labels.png", cfg.spatial_key,
    )
    _spatial(
        adata, "loso_region", ["Original diag10 region (not used for training)"],
        output_dir / "02_test_regions.png", cfg.spatial_key,
    )
    _spatial(
        adata,
        ["loso_max_probability", "loso_predictive_entropy_normalised", "loso_probability_margin"],
        ["Maximum calibrated probability", "Normalised predictive entropy", "Top-1 minus top-2 margin"],
        output_dir / "03_uncertainty.png", cfg.spatial_key, cmap="viridis",
    )
    probability_keys = [f"loso_probability_{label}" for label in classes]
    _spatial(
        adata, probability_keys, [f"P({label})" for label in classes],
        output_dir / "04_layer_probabilities.png", cfg.spatial_key, cmap="viridis",
    )
    _spatial(
        adata, "loso_qaoa_changed", ["QAOA changed classifier label"],
        output_dir / "05_qaoa_changes.png", cfg.spatial_key,
    )
    _spatial(
        adata, ["loso_classifier_seed_disagreement", "loso_qaoa_vote_disagreement"],
        ["Classifier seed disagreement", "QAOA vote disagreement"],
        output_dir / "06_seed_disagreement.png", cfg.spatial_key, cmap="magma",
    )

    rel = reliability[
        (reliability["scope"] == "test_full")
        & (reliability["probability_type"] == "calibrated")
    ]
    figure, axis = plt.subplots(figsize=(5.4, 5.0))
    axis.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1)
    if not rel.empty:
        axis.plot(rel["mean_confidence"], rel["accuracy"], "o-", color="#1f77b4")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean calibrated confidence", ylabel="Observed accuracy", title=f"{fold_id} reliability")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "07_reliability.png", dpi=220, facecolor="white")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5.8, 4.8))
    selected = selective[selective["scope"] == "test_full"]
    for method, frame in selected.groupby("method"):
        frame = frame.sort_values("coverage")
        axis.plot(frame["coverage"], frame["accuracy"], "o-", label=method)
    axis.set(xlabel="Coverage retained", ylabel="Accuracy", title=f"{fold_id} selective prediction")
    axis.set_xlim(0.45, 1.02)
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_dir / "08_risk_coverage.png", dpi=220, facecolor="white")
    plt.close(figure)
