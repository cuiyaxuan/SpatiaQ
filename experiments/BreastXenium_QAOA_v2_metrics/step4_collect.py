#!/usr/bin/env python3
"""Collect BreastXenium classifier-versus-QAOA metrics across three seeds."""

from pathlib import Path
import pandas as pd


METRICS = [
    "ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity", "Accuracy",
    "Precision", "Recall", "F1", "MCC", "PR-AUC",
]
REQUESTED_COLUMNS = [f"test_{stage}_{metric}" for stage in ("final", "refined") for metric in METRICS]


files = sorted(Path("results/qaoa").glob("per_dataset_seed*.csv"))
if not files:
    raise SystemExit("No results/qaoa/per_dataset_seed*.csv files")
out = Path("results/final")
out.mkdir(parents=True, exist_ok=True)
frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
frame.to_csv(out / "per_dataset_per_seed.csv", index=False)
missing = [column for column in REQUESTED_COLUMNS if column not in frame]
if missing:
    raise SystemExit(f"QAOA metrics are missing required columns: {missing}")
requested = frame[["dataset", "seed", "n_cells", *REQUESTED_COLUMNS]].copy()
requested.to_csv(out / "requested_metrics_per_seed.csv", index=False)
requested_summary = requested.groupby("dataset")[REQUESTED_COLUMNS].agg(["mean", "std"])
requested_summary.columns = [f"{metric}_{stat}" for metric, stat in requested_summary.columns]
requested_summary = requested_summary.reset_index()
requested_summary["n_seeds"] = requested.groupby("dataset").size().to_numpy()
requested_summary.to_csv(out / "requested_metrics_summary.csv", index=False)
comparison = requested[["dataset", "seed"]].copy()
for metric in METRICS:
    comparison[f"delta_refined_minus_final_{metric}"] = (
        requested[f"test_refined_{metric}"] - requested[f"test_final_{metric}"]
    )
comparison.to_csv(out / "requested_metrics_comparison.csv", index=False)
comparison.groupby("dataset")[[c for c in comparison if c.startswith("delta_")]].agg(["mean", "std"]) \
    .to_csv(out / "requested_metrics_comparison_summary.csv")
numeric = [column for column in frame.select_dtypes("number") if column != "seed"]
summary = frame.groupby("dataset")[numeric].agg(["mean", "std"])
summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
summary = summary.reset_index()
summary["n_seeds"] = frame.groupby("dataset").size().to_numpy()
summary.to_csv(out / "summary_by_dataset.csv", index=False)
lambda_files = sorted(Path("results/lambda").glob("lambda_selection_seed*.csv"))
if lambda_files:
    pd.concat([pd.read_csv(path) for path in lambda_files], ignore_index=True).to_csv(
        out / "lambda_selection.csv", index=False
    )
print(summary.to_string(index=False))
