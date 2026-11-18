#!/usr/bin/env python3
"""Merge completed PRAD classifier/QUBO/QAOA outputs into result h5ad files."""

import argparse
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prad_io import LABEL_KEYS, SEEDS, TRAINING_SUBSETS, experiment_dir


def categorical_values(values, positions, total, categories):
    output = np.full(total, None, dtype=object)
    output[positions] = np.asarray(values, dtype=str)
    return pd.Categorical(output, categories=categories)


def probability_matrix(values, run_classes, global_classes, positions, total):
    values = np.asarray(values, dtype=np.float32)
    output = np.full((total, len(global_classes)), np.nan, dtype=np.float32)
    class_index = {str(label): index for index, label in enumerate(global_classes)}
    for source, label in enumerate(np.asarray(run_classes, dtype=str)):
        if label not in class_index:
            raise ValueError(f"run probability class {label!r} is absent from the full-data order")
        output[positions, class_index[label]] = values[:, source]
    return output


def label_categories(adata, label_key):
    series = adata.obs[label_key]
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [str(value) for value in series.cat.categories]
    return sorted(series.dropna().astype(str).unique().tolist())


def export_subset(args, subset):
    import anndata

    full_path = Path(args.data_root) / "preprocessed_PRAD.h5ad"
    print(f"loading {full_path}", flush=True)
    adata = anndata.read_h5ad(full_path)
    full_names = adata.obs_names.astype(str)
    audit = {
        "description": "spatial_q_hybrid -> ordinal QUBO(k=50) -> QAOA",
        "training_subset": subset,
        "source_h5ad": str(full_path.resolve()),
    }
    run_audit = []
    probability_classes = {}
    metric_frames = []

    for label_key in LABEL_KEYS:
        global_classes = label_categories(adata, label_key)
        for seed in SEEDS:
            directory = experiment_dir(args.qaoa_results, subset, label_key, seed)
            required = (
                directory / "complete.json", directory / "qaoa_predictions.csv.gz",
                directory / "probabilities.npz", directory / "comparison_metrics.csv",
            )
            missing = [str(path) for path in required if not path.exists()]
            if missing:
                raise FileNotFoundError(f"incomplete QAOA run; missing={missing}")

            predictions = pd.read_csv(directory / "qaoa_predictions.csv.gz")
            cells = predictions["cell_id"].astype(str).to_numpy()
            positions = full_names.get_indexer(cells)
            if np.any(positions < 0) or len(np.unique(positions)) != len(positions):
                raise ValueError(f"invalid or duplicate cells in {directory}")
            # These NPZ files are produced by this pipeline.  Their string arrays
            # were saved with dtype=object, so NumPy requires pickle-enabled
            # loading even though the numerical probability matrices themselves
            # are ordinary float arrays.
            tag = f"{label_key}_s{seed}"
            probability_keys = {
                f"probability_final_{tag}": "probability_classifier",
                f"probability_refined_{tag}": "probability_smoothed",
                f"probability_qaoa_measurement_{tag}": "probability_qaoa",
            }
            with np.load(directory / "probabilities.npz", allow_pickle=True) as arrays:
                if not np.array_equal(arrays["cells"].astype(str), cells):
                    raise ValueError(f"prediction and probability cell order differs in {directory}")
                run_classes = arrays["classes"].astype(str).tolist()
                for obsm_key, npz_key in probability_keys.items():
                    adata.obsm[obsm_key] = probability_matrix(
                        arrays[npz_key], run_classes, global_classes, positions, adata.n_obs
                    )
                    probability_classes[obsm_key] = global_classes

            adata.obs[f"evaluation_role_{tag}"] = categorical_values(
                predictions["evaluation_role"], positions, adata.n_obs,
                ["calibration", "evaluation"],
            )
            adata.obs[f"test_final_{tag}"] = categorical_values(
                predictions["prediction_classifier"], positions, adata.n_obs, global_classes
            )
            adata.obs[f"test_refined_{tag}"] = categorical_values(
                predictions["prediction_qaoa"], positions, adata.n_obs, global_classes
            )
            changed = np.full(adata.n_obs, np.nan, dtype=np.float32)
            changed[positions] = predictions["changed_by_qaoa"].astype(float).to_numpy()
            adata.obs[f"changed_by_qaoa_{tag}"] = changed

            complete = json.loads((directory / "complete.json").read_text())
            metrics = pd.read_csv(directory / "comparison_metrics.csv")
            metrics.insert(0, "training_subset", subset)
            metric_frames.append(metrics)
            run_audit.append({
                "label_key": label_key, "seed": seed, "n_test": int(len(cells)),
                "result_directory": str(directory.resolve()),
                "ordinal_order": complete.get("ordinal_order", []),
                "ordinal_order_source": complete.get("ordinal_order_source"),
                "qaoa": complete.get("qaoa", {}),
            })
            print(f"merged {subset}/{label_key}/seed{seed}: {len(cells)} test cells", flush=True)

    metrics = pd.concat(metric_frames, ignore_index=True)
    # Store complex provenance as JSON strings.  This is portable across
    # anndata/h5py versions; a list of nested Python dictionaries is not.
    audit["runs_json"] = json.dumps(run_audit, ensure_ascii=False)
    audit["probability_classes_json"] = json.dumps(probability_classes, ensure_ascii=False)
    audit["comparison_metrics_json"] = metrics.to_json(orient="records")
    audit["field_meanings_json"] = json.dumps({
        "test_final": "raw spatial_q_hybrid classifier prediction",
        "test_refined": "ordinal QUBO(k=50) spatial smoothing solved by QAOA",
        "probability_final": "spatial_q_hybrid softmax probabilities",
        "probability_refined": "temperature-calibrated conditional QUBO posterior",
        "probability_qaoa_measurement": "QAOA circuit measurement marginals",
    }, ensure_ascii=False)
    adata.uns["prad_qaoa_results"] = audit

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    output_path = out / f"PRAD_{subset}_QAOA_results.h5ad"
    temporary = output_path.with_name(output_path.stem + ".tmp.h5ad")
    adata.write_h5ad(temporary, compression="gzip")
    temporary.replace(output_path)
    metrics.to_csv(out / f"PRAD_{subset}_metrics.csv", index=False)
    print(f"wrote {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=os.environ.get("DATA_ROOT", ""),
    )
    parser.add_argument("--qaoa-results", default="results/qaoa")
    parser.add_argument("--out", default="results/final")
    parser.add_argument("--subset", choices=TRAINING_SUBSETS, default=None)
    args = parser.parse_args()
    subsets = [args.subset] if args.subset else list(TRAINING_SUBSETS)
    for subset in subsets:
        export_subset(args, subset)


if __name__ == "__main__":
    main()
