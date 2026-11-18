#!/usr/bin/env python3
"""Add the v2 requested metrics to existing completed v1/v2 QAOA results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from step3_qaoa import requested_metrics


def boolean_values(series):
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    return series.astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy()


def normalized_exp(log_probability):
    values = np.asarray(log_probability, dtype=np.float64)
    values -= values.max(axis=1, keepdims=True)
    result = np.exp(values)
    result /= result.sum(axis=1, keepdims=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qaoa-root", default="results/qaoa")
    parser.add_argument("--datasets", nargs="+", default=["Replicate1", "Replicate2", "Situ"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    root = Path(args.qaoa_root)
    by_seed = {seed: [] for seed in args.seeds}
    for dataset in args.datasets:
        for seed in args.seeds:
            run = root / dataset / f"seed{seed}"
            prediction_path = run / "predictions.csv.gz"
            probability_path = run / "probabilities.npz"
            metrics_path = run / "metrics.csv"
            if not all(path.exists() for path in (prediction_path, probability_path, metrics_path)):
                raise FileNotFoundError(f"Incomplete QAOA result: {run}")
            frame = pd.read_csv(prediction_path, dtype={"cell": str})
            saved = np.load(probability_path, allow_pickle=True)
            cells = saved["cells"].astype(str)
            if not np.array_equal(frame["cell"].astype(str).to_numpy(), cells):
                raise ValueError(f"{dataset} seed{seed}: prediction/probability cells differ")
            keep = boolean_values(frame["labeled"])
            classes = saved["classes"].astype(str).tolist()
            truth = frame.loc[keep, "Annotation"].astype(str).to_numpy()
            final = frame.loc[keep, "classifier"].astype(str).to_numpy()
            refined = frame.loc[keep, "qaoa"].astype(str).to_numpy()
            probability_final = np.asarray(saved["probability_classifier"], dtype=float)[keep]
            probability_refined = normalized_exp(saved["log_probability_smoothed"])[keep]
            metrics = pd.read_csv(metrics_path).iloc[0].to_dict()
            metrics.update(requested_metrics(
                truth, final, probability_final, classes, "test_final"
            ))
            metrics.update(requested_metrics(
                truth, refined, probability_refined, classes, "test_refined"
            ))
            updated = pd.DataFrame([metrics])
            updated.to_csv(metrics_path, index=False)
            by_seed[seed].append(metrics)
            print(f"updated {dataset} seed{seed}", flush=True)
    for seed, rows in by_seed.items():
        pd.DataFrame(rows).to_csv(root / f"per_dataset_seed{seed}.csv", index=False)


if __name__ == "__main__":
    main()
