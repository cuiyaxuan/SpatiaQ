#!/usr/bin/env python3
"""Render BreastXenium truth, predictions, errors and confidence with sc.pl.spatial."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors


def label_palette(n):
    cmap = plt.get_cmap("tab20", max(n, 1))
    return [matplotlib.colors.to_hex(cmap(index)) for index in range(n)]


def automatic_spot_size(adata):
    coords = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    query = coords[np.linspace(0, len(coords) - 1, min(10000, len(coords)), dtype=int)]
    distances = NearestNeighbors(n_neighbors=min(2, len(coords))).fit(coords).kneighbors(query)[0]
    nearest = distances[:, -1]
    positive = nearest[np.isfinite(nearest) & (nearest > 0)]
    return float(1.5 * np.median(positive)) if len(positive) else 1.0


def save_spatial(adata, colors, path, spot_size, palette=None, ncols=3):
    sc.pl.spatial(
        adata, color=colors, spot_size=spot_size, size=1.0, ncols=ncols,
        palette=palette, show=False, frameon=False,
    )
    figure = plt.gcf()
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def visualize(path, output_dir, spot_size):
    adata = sc.read_h5ad(path)
    if "spatial" not in adata.obsm:
        raise KeyError(f"{path}: obsm['spatial'] is missing")
    metadata = adata.uns.get("breastxenium_quantum_model", {})
    dataset = str(metadata.get("dataset", Path(path).stem.split("_full_")[0]))
    classes = [str(value) for value in metadata.get("classes", [])]
    if not classes:
        raise ValueError(f"{path}: model class metadata is missing")
    test = np.asarray(adata.obs["quantum_model_split"].astype(str) == "test_full_minus_diag20")
    view = adata[test].copy()
    if spot_size <= 0:
        spot_size = automatic_spot_size(view)
    print(f"{dataset}: test cells={view.n_obs}, spot_size={spot_size:.3g}", flush=True)
    truth = view.obs["Annotation"].astype(str).to_numpy()
    classifier = view.obs["pred_classifier_ensemble"].astype(str).to_numpy()
    refined = view.obs["pred_qaoa_consensus"].astype(str).to_numpy()
    categories = classes + sorted(set(truth) - set(classes))
    view.obs["truth_Annotation"] = pd.Categorical(truth, categories=categories)
    view.obs["test_final_classifier"] = pd.Categorical(classifier, categories=categories)
    view.obs["test_refined_QAOA"] = pd.Categorical(refined, categories=categories)
    view.obs["final_correct"] = pd.Categorical(
        np.where(classifier == truth, "correct", "incorrect"), categories=["correct", "incorrect"]
    )
    view.obs["refined_correct"] = pd.Categorical(
        np.where(refined == truth, "correct", "incorrect"), categories=["correct", "incorrect"]
    )
    view.obs["changed_by_refinement"] = pd.Categorical(
        np.where(refined == classifier, "unchanged", "changed"), categories=["unchanged", "changed"]
    )
    view.obs["confidence_final"] = pd.to_numeric(
        view.obs["conf_classifier_ensemble"], errors="coerce"
    ).to_numpy()
    view.obs["confidence_refined"] = pd.to_numeric(
        view.obs["conf_qaoa_consensus"], errors="coerce"
    ).to_numpy()
    view.obs["seed_agreement_refined"] = pd.to_numeric(
        view.obs["agreement_qaoa_consensus"], errors="coerce"
    ).to_numpy()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = label_palette(len(categories))
    save_spatial(
        view, ["truth_Annotation", "test_final_classifier", "test_refined_QAOA"],
        output_dir / f"{dataset}_labels_spatial.png", spot_size, palette=palette, ncols=3,
    )
    save_spatial(
        view, ["final_correct", "refined_correct", "changed_by_refinement"],
        output_dir / f"{dataset}_errors_spatial.png", spot_size,
        palette=["#d9d9d9", "#d62728"], ncols=3,
    )
    save_spatial(
        view, ["confidence_final", "confidence_refined", "seed_agreement_refined"],
        output_dir / f"{dataset}_confidence_spatial.png", spot_size, ncols=3,
    )
    seed_columns = []
    for seed in (42, 43, 44):
        raw_key, refined_key = f"pred_classifier_s{seed}", f"pred_qaoa_s{seed}"
        view.obs[f"final_s{seed}"] = pd.Categorical(view.obs[raw_key].astype(str), categories=categories)
        view.obs[f"refined_s{seed}"] = pd.Categorical(view.obs[refined_key].astype(str), categories=categories)
        seed_columns.extend([f"final_s{seed}", f"refined_s{seed}"])
    save_spatial(
        view, seed_columns, output_dir / f"{dataset}_all_seeds_spatial.png",
        spot_size, palette=palette, ncols=2,
    )
    print(f"{dataset}: wrote 4 PNG files to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad-dir", default="results/final/h5ad")
    parser.add_argument("--output-dir", default="results/final/spatial_png")
    parser.add_argument("--spot-size", type=float, default=0.0,
                        help="physical spot diameter; 0 estimates it from nearest-neighbour spacing")
    args = parser.parse_args()
    files = sorted(Path(args.h5ad_dir).glob("*_full_quantum_qaoa_predictions.h5ad"))
    if not files:
        raise SystemExit(f"No result h5ad files in {args.h5ad_dir}")
    for path in files:
        visualize(path, args.output_dir, args.spot_size)


if __name__ == "__main__":
    main()
