#!/usr/bin/env python3
"""Fail loudly unless the smoke run produced the complete v11 deliverables."""

from pathlib import Path

import anndata as ad
import pandas as pd

from evaluation import METRIC_NAMES


def main():
    root = Path("results/smoke/final")
    metrics_path = root / "final_metrics.csv"
    h5ad_path = root / "QuantumReuploadST_v11_consensus.h5ad"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not h5ad_path.is_file():
        raise FileNotFoundError(h5ad_path)

    frame = pd.read_csv(metrics_path)
    required = {
        *(f"test_final_{name}" for name in METRIC_NAMES),
        *(f"test_refined_{name}" for name in METRIC_NAMES),
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RuntimeError(f"final_metrics.csv lacks columns: {missing}")
    if len(frame) != 1 or float(frame.iloc[0]["train_fraction"]) != 0.5:
        raise RuntimeError("smoke metrics must contain exactly the train50 result")
    if int(frame.iloc[0]["n_test"]) <= 0:
        raise RuntimeError("smoke test set is empty")

    adata = ad.read_h5ad(h5ad_path, backed="r")
    for key in (
        "v11_consensus_split_train50",
        "v11_consensus_spatial_q_hybrid_label_train50",
        "v11_consensus_qaoa_label_train50",
    ):
        if key not in adata.obs:
            raise RuntimeError(f"consensus h5ad lacks obs[{key!r}]")
    adata.file.close()

    figure_dir = root / "spatial_png" / "train50"
    for suffix in ("__original.png", "__train_test.png", "__classified.png"):
        files = list(figure_dir.glob(f"*{suffix}"))
        if not files:
            raise RuntimeError(f"no smoke PNG matching *{suffix}")
        if any(path.stat().st_size == 0 for path in files):
            raise RuntimeError(f"empty smoke PNG matching *{suffix}")

    print(
        f"V11_SMOKE_OUTPUTS_OK rows={len(frame)} n_test={int(frame.iloc[0]['n_test'])} "
        f"png={len(list(figure_dir.glob('*.png')))}"
    )


if __name__ == "__main__":
    main()
