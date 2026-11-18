#!/usr/bin/env python3
"""Select ordinal-QUBO weights by leave-one-BreastXenium-dataset-out accuracy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from spatiaq.qubo import anneal, knn_graph, ordinal_penalty


def load_run(root, dataset, seed):
    path = Path(root) / dataset / f"seed{seed}" / "classifier_output.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    # classifier_output.npz is produced locally by step 1.  Older files may
    # contain pandas-derived object string arrays, so keep backward-compatible
    # loading; new step-1 outputs are written as fixed-width Unicode arrays.
    z = np.load(path, allow_pickle=True)
    return {key: z[key] for key in z.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default="results/train")
    parser.add_argument("--out", default="results/lambda")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--datasets", nargs="+", default=["Replicate1", "Replicate2", "Situ"])
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 1, 2, 4, 8])
    parser.add_argument("--w2s", nargs="+", type=float, default=[1, 3])
    parser.add_argument("--sweeps", type=int, default=40)
    args = parser.parse_args()
    if len(args.datasets) < 2:
        raise SystemExit("At least two datasets are required for cross-dataset lambda selection")

    rows = []
    for dataset in args.datasets:
        item = load_run(args.train_dir, dataset, args.seed)
        graph = knn_graph(item["coordinates"], args.k)
        unary = -np.log(np.clip(item["probabilities"].astype(float), 1e-9, 1.0))
        classes = item["classes"].astype(str).tolist()
        order = item["ordinal_order"].astype(str).tolist()
        truth = item["truth"].astype(str)
        labeled = item["labeled"].astype(bool)
        names = np.asarray(classes, dtype=str)
        for w2 in args.w2s:
            weights = ordinal_penalty(classes, order, 1.0, w2)
            for lam in args.lams:
                lam_eff = lam * 8.0 / args.k
                pred = names[anneal(unary, graph, weights, lam_eff, sweeps=args.sweeps, seed=args.seed)]
                rows.append({
                    "seed": args.seed, "dataset": dataset, "lam": lam, "w2": w2,
                    "lam_eff": lam_eff, "n_test": int(labeled.sum()),
                    "n_correct": int(np.sum(pred[labeled] == truth[labeled])),
                })
        print(f"{dataset}: evaluated {len(args.lams) * len(args.w2s)} settings", flush=True)

    grid = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out / f"lambda_grid_seed{args.seed}.csv", index=False)
    selected = []
    for target in args.datasets:
        tune = grid[grid["dataset"] != target]
        totals = tune.groupby(["lam", "w2", "lam_eff"], as_index=False)[["n_correct", "n_test"]].sum()
        totals["accuracy"] = totals["n_correct"] / totals["n_test"].clip(lower=1)
        best = totals.sort_values(["accuracy", "lam", "w2"], ascending=[False, True, True]).iloc[0]
        selected.append({
            "seed": args.seed, "dataset": target, "lam": best.lam, "w2": best.w2,
            "lam_eff": best.lam_eff, "k": args.k, "tuned_on": ",".join(d for d in args.datasets if d != target),
            "tune_accuracy": best.accuracy,
        })
    table = pd.DataFrame(selected)
    table.to_csv(out / f"lambda_selection_seed{args.seed}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
