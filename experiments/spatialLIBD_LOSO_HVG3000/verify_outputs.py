#!/usr/bin/env python3
"""Fail fast if a collected LOSO result is incomplete or malformed."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from config import Config
from data import ORIGINAL_DIAG_KEY, PROJECT_KEY


def require(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/final")
    parser.add_argument("--expected-folds", type=int, default=12)
    args = parser.parse_args()
    root = Path(args.root)
    filenames = [
        "fold_metrics.csv", "fold_metrics_summary.csv", "final_metrics.csv",
        "final_per_section.csv", "final_per_layer.csv",
        "pooled_and_donor_metrics.csv", "fold_per_layer_metrics.csv",
        "pooled_and_donor_per_layer.csv", "calibration_metrics.csv",
        "reliability_bins.csv", "selective_prediction.csv",
        "boundary_uncertainty.csv", "spatial_continuity.csv",
        "all_spot_probabilities.csv.gz", "expression_reproducibility.csv",
        "expression_reproducibility_summary.csv", "independent_expression_genes.csv",
        "hypothesis_definitions.json", "hypothesis_tests.csv",
        "QuantumReuploadST_spatialLIBD_LOSO_HVG3000_OOF.h5ad",
    ]
    for filename in filenames:
        require(root / filename)
    metrics = pd.read_csv(root / "fold_metrics.csv")
    required_columns = {
        "fold_id", "donor", "test_section", "scope", "n_test",
        "classifier_ARI", "classifier_F1", "refined_ARI", "refined_F1",
        "majority_F1", "refined_minus_classifier_ARI",
    }
    missing = sorted(required_columns - set(metrics.columns))
    if missing:
        raise RuntimeError(f"fold_metrics.csv lacks {missing}")
    scopes = {"test_full", "test_outside_original_diag10"}
    if set(metrics["scope"]) != scopes:
        raise RuntimeError(f"unexpected scopes: {sorted(set(metrics['scope']))}")
    if metrics["fold_id"].nunique() != args.expected_folds:
        raise RuntimeError(
            f"expected {args.expected_folds} folds, found {metrics['fold_id'].nunique()}"
        )
    if (metrics["n_test"] <= 0).any():
        raise RuntimeError("at least one evaluation scope is empty")
    fold_dirs = list((root / "folds").glob("*"))
    if len(fold_dirs) != args.expected_folds:
        raise RuntimeError(f"expected {args.expected_folds} fold result directories")
    for directory in fold_dirs:
        require(directory / "predictions.h5ad")
        require(directory / "spot_probabilities.csv.gz")
        pngs = list((directory / "figures").glob("*.png"))
        if len(pngs) != 8:
            raise RuntimeError(f"{directory}: expected 8 figures, found {len(pngs)}")
    h5ad_path = root / "QuantumReuploadST_spatialLIBD_LOSO_HVG3000_OOF.h5ad"
    value = ad.read_h5ad(h5ad_path, backed="r")
    for key in (
        ORIGINAL_DIAG_KEY, "loso_consensus_classifier_label",
        "loso_consensus_qaoa_label", "loso_max_probability",
        "loso_predictive_entropy_normalised",
    ):
        if key not in value.obs:
            raise RuntimeError(f"OOF h5ad lacks obs[{key!r}]")
    probability = np.asarray(value.obsm["loso_consensus_calibrated_probabilities"])
    if probability.shape != (value.n_obs, len(Config().ordinal_labels)):
        raise RuntimeError(f"unexpected probability matrix shape {probability.shape}")
    if not np.isfinite(probability).all():
        raise RuntimeError("probabilities contain non-finite values")
    error = float(np.max(np.abs(probability.sum(axis=1) - 1.0)))
    if error > 1e-5:
        raise RuntimeError(f"probability row-sum error {error}")
    if PROJECT_KEY not in value.uns:
        raise RuntimeError("OOF h5ad lacks project metadata")
    spots = value.n_obs
    value.file.close()
    print(
        f"OUTPUT_VALIDATION_OK folds={args.expected_folds} spots={spots} "
        f"probability_row_sum_error={error:.3g}"
    )


if __name__ == "__main__":
    main()

