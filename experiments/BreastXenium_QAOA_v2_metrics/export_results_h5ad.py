#!/usr/bin/env python3
"""Merge classifier/QAOA labels and probabilities into one full h5ad per dataset."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


DATASETS = ("Replicate1", "Replicate2", "Situ")
SEEDS = (42, 43, 44)


def exactly_one(root, pattern):
    matches = sorted(Path(root).glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {pattern!r} below {root}, found {matches}")
    return matches[0]


def categorical(values, classes):
    return pd.Categorical(values, categories=list(classes))


def row_normalize(probabilities):
    result = np.asarray(probabilities, dtype=np.float32)
    total = result.sum(axis=1, keepdims=True)
    return np.divide(result, total, out=np.zeros_like(result), where=total > 0)


def mean_on_test(arrays):
    return np.mean(np.stack(arrays, axis=0), axis=0, dtype=np.float64).astype(np.float32)


def qaoa_consensus(votes, mean_smoothed, classes):
    class_index = {label: index for index, label in enumerate(classes)}
    encoded = np.array([[class_index[str(value)] for value in row] for row in votes], dtype=np.int16)
    counts = np.zeros((len(votes), len(classes)), dtype=np.int8)
    for seed_index in range(encoded.shape[1]):
        counts[np.arange(len(votes)), encoded[:, seed_index]] += 1
    maximum = counts.max(axis=1, keepdims=True)
    tied = counts == maximum
    tie_scores = np.where(tied, mean_smoothed, -np.inf)
    final_index = tie_scores.argmax(axis=1)
    agreement = counts[np.arange(len(votes)), final_index] / encoded.shape[1]
    return np.asarray(classes, dtype=str)[final_index], agreement.astype(np.float32), final_index


def export_dataset(dataset, input_path, qaoa_root, train_root, final_root, output_dir):
    print(f"Loading {dataset}: {input_path}", flush=True)
    adata = ad.read_h5ad(input_path)
    if not adata.obs_names.is_unique:
        raise ValueError(f"{dataset}: full h5ad obs_names are not unique")
    full_position = pd.Index(adata.obs_names.astype(str))
    seed_data = []
    reference_cells = reference_classes = reference_order = None

    for seed in SEEDS:
        run_dir = Path(qaoa_root) / dataset / f"seed{seed}"
        probability_path = run_dir / "probabilities.npz"
        prediction_path = run_dir / "predictions.csv.gz"
        if not probability_path.exists() or not prediction_path.exists():
            raise FileNotFoundError(f"Incomplete QAOA result: {run_dir}")
        saved = np.load(probability_path, allow_pickle=False)
        cells = saved["cells"].astype(str)
        classes = saved["classes"].astype(str).tolist()
        order = saved["ordinal_order"].astype(str).tolist()
        frame = pd.read_csv(prediction_path, dtype={"cell": str})
        if not np.array_equal(frame["cell"].astype(str).to_numpy(), cells):
            raise ValueError(f"{dataset} seed{seed}: predictions and probabilities cell order differs")
        if reference_cells is None:
            reference_cells, reference_classes, reference_order = cells, classes, order
        elif not np.array_equal(reference_cells, cells) or reference_classes != classes:
            raise ValueError(f"{dataset}: seeds do not share the same cells/classes")
        if reference_order != order:
            raise ValueError(f"{dataset}: seeds do not share the same ordinal order")
        rows = full_position.get_indexer(cells)
        if (rows < 0).any():
            raise ValueError(f"{dataset} seed{seed}: {int((rows < 0).sum())} cells absent from full h5ad")
        classifier_prob = row_normalize(saved["probability_classifier"])
        smoothed_prob = row_normalize(np.exp(saved["log_probability_smoothed"].astype(np.float64)))
        qaoa_prob = row_normalize(saved["probability_qaoa"])
        seed_data.append({
            "seed": seed, "rows": rows, "cells": cells, "frame": frame,
            "classifier_prob": classifier_prob, "smoothed_prob": smoothed_prob,
            "qaoa_prob": qaoa_prob,
        })

    test_rows = seed_data[0]["rows"]
    split = np.full(adata.n_obs, "train_diag20", dtype=object)
    split[test_rows] = "test_full_minus_diag20"
    adata.obs["quantum_model_split"] = pd.Categorical(
        split, categories=["train_diag20", "test_full_minus_diag20"]
    )
    adata.obs["quantum_model_evaluated"] = split == "test_full_minus_diag20"

    classifier_arrays, smoothed_arrays, qaoa_arrays, qaoa_votes = [], [], [], []
    for item in seed_data:
        seed, rows, frame = item["seed"], item["rows"], item["frame"]
        for name, matrix in (
            (f"prob_classifier_s{seed}", item["classifier_prob"]),
            (f"prob_smoothed_s{seed}", item["smoothed_prob"]),
            (f"prob_qaoa_measure_s{seed}", item["qaoa_prob"]),
        ):
            full_matrix = np.full((adata.n_obs, len(reference_classes)), np.nan, dtype=np.float32)
            full_matrix[rows] = matrix
            adata.obsm[name] = full_matrix

        classifier_label = frame["classifier"].astype(str).to_numpy()
        qaoa_label = frame["qaoa"].astype(str).to_numpy()
        classifier_full = np.full(adata.n_obs, None, dtype=object)
        qaoa_full = np.full(adata.n_obs, None, dtype=object)
        classifier_full[rows], qaoa_full[rows] = classifier_label, qaoa_label
        adata.obs[f"pred_classifier_s{seed}"] = categorical(classifier_full, reference_classes)
        adata.obs[f"pred_qaoa_s{seed}"] = categorical(qaoa_full, reference_classes)
        changed = np.full(adata.n_obs, np.nan, dtype=np.float32)
        changed[rows] = (classifier_label != qaoa_label).astype(np.float32)
        adata.obs[f"changed_by_qaoa_s{seed}"] = changed

        class_index = {label: index for index, label in enumerate(reference_classes)}
        classifier_index = np.array([class_index[label] for label in classifier_label])
        qaoa_index = np.array([class_index[label] for label in qaoa_label])
        for prefix, matrix, index in (
            ("classifier", item["classifier_prob"], classifier_index),
            ("smoothed", item["smoothed_prob"], qaoa_index),
            ("qaoa_measure", item["qaoa_prob"], qaoa_index),
        ):
            confidence = np.full(adata.n_obs, np.nan, dtype=np.float32)
            confidence[rows] = matrix[np.arange(len(rows)), index]
            adata.obs[f"conf_{prefix}_s{seed}"] = confidence
        classifier_arrays.append(item["classifier_prob"])
        smoothed_arrays.append(item["smoothed_prob"])
        qaoa_arrays.append(item["qaoa_prob"])
        qaoa_votes.append(qaoa_label)

    classifier_mean = mean_on_test(classifier_arrays)
    smoothed_mean = mean_on_test(smoothed_arrays)
    qaoa_mean = mean_on_test(qaoa_arrays)
    for name, matrix in (
        ("prob_classifier_mean", classifier_mean),
        ("prob_smoothed_mean", smoothed_mean),
        ("prob_qaoa_measure_mean", qaoa_mean),
    ):
        full_matrix = np.full((adata.n_obs, len(reference_classes)), np.nan, dtype=np.float32)
        full_matrix[test_rows] = matrix
        adata.obsm[name] = full_matrix

    classifier_index = classifier_mean.argmax(axis=1)
    classifier_ensemble = np.asarray(reference_classes, dtype=str)[classifier_index]
    classifier_full = np.full(adata.n_obs, None, dtype=object)
    classifier_full[test_rows] = classifier_ensemble
    adata.obs["pred_classifier_ensemble"] = categorical(classifier_full, reference_classes)
    classifier_conf = np.full(adata.n_obs, np.nan, dtype=np.float32)
    classifier_conf[test_rows] = classifier_mean[np.arange(len(test_rows)), classifier_index]
    adata.obs["conf_classifier_ensemble"] = classifier_conf

    votes = np.stack(qaoa_votes, axis=1)
    consensus, agreement, consensus_index = qaoa_consensus(
        votes, smoothed_mean, reference_classes
    )
    consensus_full = np.full(adata.n_obs, None, dtype=object)
    consensus_full[test_rows] = consensus
    adata.obs["pred_qaoa_consensus"] = categorical(consensus_full, reference_classes)
    agreement_full = np.full(adata.n_obs, np.nan, dtype=np.float32)
    agreement_full[test_rows] = agreement
    adata.obs["agreement_qaoa_consensus"] = agreement_full
    consensus_conf = np.full(adata.n_obs, np.nan, dtype=np.float32)
    consensus_conf[test_rows] = smoothed_mean[np.arange(len(test_rows)), consensus_index]
    adata.obs["conf_qaoa_consensus"] = consensus_conf

    per_seed_path = Path(final_root) / "per_dataset_per_seed.csv"
    summary_path = Path(final_root) / "summary_by_dataset.csv"
    lambda_path = Path(final_root) / "lambda_selection.csv"
    metadata = {
        "model": "spatial_q_hybrid -> ordinal QUBO k=50 -> QAOA",
        "dataset": dataset,
        "classes": reference_classes,
        "probability_columns": reference_classes,
        "ordinal_order": reference_order,
        "seeds": list(SEEDS),
        "n_full": int(adata.n_obs),
        "n_train_diag20": int(adata.n_obs - len(test_rows)),
        "n_test_full_minus_diag20": int(len(test_rows)),
        "test_cell_mapping": "obs_names",
        "consensus": "majority vote across seeds; ties use highest mean smoothed probability",
        "prob_smoothed": "exp(log_probability_smoothed), normalized per cell; uncalibrated T=1",
    }
    if per_seed_path.exists():
        metadata["per_seed_metrics_json"] = pd.read_csv(per_seed_path).query("dataset == @dataset").to_json(orient="records")
    if summary_path.exists():
        metadata["summary_json"] = pd.read_csv(summary_path).query("dataset == @dataset").to_json(orient="records")
    if lambda_path.exists():
        metadata["lambda_selection_json"] = pd.read_csv(lambda_path).query("dataset == @dataset").to_json(orient="records")
    adata.uns["breastxenium_quantum_model"] = metadata

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset}_full_quantum_qaoa_predictions.h5ad"
    temporary = output_path.with_suffix(".h5ad.tmp")
    print(f"Writing {output_path}", flush=True)
    adata.write_h5ad(temporary, compression="gzip")
    temporary.replace(output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="BreastXenium")
    parser.add_argument("--qaoa-root", default="results/qaoa")
    parser.add_argument("--train-root", default="results/train")
    parser.add_argument("--final-root", default="results/final")
    parser.add_argument("--output-dir", default="results/final/h5ad")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = parser.parse_args()
    for dataset in args.datasets:
        input_path = exactly_one(args.data_root, f"{dataset}*_full.h5ad")
        path = export_dataset(
            dataset, input_path, args.qaoa_root, args.train_root,
            args.final_root, args.output_dir,
        )
        print(f"DONE {path}", flush=True)


if __name__ == "__main__":
    main()
