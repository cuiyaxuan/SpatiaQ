#!/usr/bin/env python3
"""Validate and summarize all 18 PRAD classifier -> QUBO -> QAOA experiments."""

import argparse
from pathlib import Path

import pandas as pd

from prad_io import LABEL_KEYS, SEEDS, TRAINING_SUBSETS, experiment_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/qaoa")
    parser.add_argument("--output", default="results/final")
    args = parser.parse_args()
    frames, comparison_frames, plot_rows, missing = [], [], [], []
    for subset in TRAINING_SUBSETS:
        for label_key in LABEL_KEYS:
            for seed in SEEDS:
                directory = experiment_dir(args.results, subset, label_key, seed)
                metrics = directory / "metrics.csv"
                comparison = directory / "comparison_metrics.csv"
                complete = directory / "complete.json"
                all_plot = directory / "spatial_all_test.png"
                evaluation_plot = directory / "spatial_evaluation.png"
                if not all(path.exists() for path in (
                    metrics, comparison, complete, all_plot, evaluation_plot,
                )):
                    missing.append(f"{subset}/{label_key}/seed{seed}")
                    continue
                frames.append(pd.read_csv(metrics))
                comparison_frames.append(pd.read_csv(comparison))
                plot_rows.extend([
                    {
                        "subset": subset, "label_key": label_key, "seed": seed,
                        "scope": "all_test", "png": str(all_plot.resolve()),
                    },
                    {
                        "subset": subset, "label_key": label_key, "seed": seed,
                        "scope": "evaluation", "png": str(evaluation_plot.resolve()),
                    },
                ])
    if missing:
        raise SystemExit(f"QAOA results are incomplete; missing={missing}")
    all_metrics = pd.concat(frames, ignore_index=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_metrics.to_csv(out / "all_metrics.csv", index=False)
    comparison_metrics = pd.concat(comparison_frames, ignore_index=True)
    comparison_metrics.to_csv(out / "test_final_vs_refined_metrics_per_seed.csv", index=False)
    comparison_id = {"subset", "label_key", "seed", "scope", "n_test"}
    requested = [column for column in comparison_metrics.columns if column not in comparison_id]
    comparison_summary = comparison_metrics.groupby(["subset", "label_key"])[requested].agg(
        ["mean", "std"]
    )
    comparison_summary.columns = [
        f"{metric}_{stat}" for metric, stat in comparison_summary.columns
    ]
    comparison_summary = comparison_summary.reset_index()
    comparison_summary["n_seeds"] = comparison_metrics.groupby(
        ["subset", "label_key"]
    ).size().to_numpy()
    comparison_summary.to_csv(
        out / "test_final_vs_refined_metrics_summary.csv", index=False
    )
    pd.DataFrame(plot_rows).to_csv(out / "spatial_plot_manifest.csv", index=False)
    evaluation = all_metrics[all_metrics["scope"] == "evaluation"].copy()
    evaluation.to_csv(out / "evaluation_metrics_per_seed.csv", index=False)
    ids = {"seed", "k"}
    numeric = [column for column in evaluation.select_dtypes("number") if column not in ids]
    keys = ["subset", "label_key", "method"]
    summary = evaluation.groupby(keys)[numeric].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["n_seeds"] = evaluation.groupby(keys).size().to_numpy()
    summary.to_csv(out / "summary_evaluation.csv", index=False)

    pivot = evaluation.pivot_table(
        index=["subset", "label_key", "seed"], columns="method", values="Accuracy"
    ).reset_index()
    if {"classifier", "qaoa"}.issubset(pivot.columns):
        pivot["qaoa_minus_classifier_accuracy"] = pivot["qaoa"] - pivot["classifier"]
    pivot.to_csv(out / "paired_accuracy.csv", index=False)
    print(summary.to_string(index=False))
    print(comparison_summary.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
