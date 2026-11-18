#!/usr/bin/env python3
"""Step 2: choose the QUBO weights (lambda, w2) for every Section by cross-donor selection.

For each Section and each grid point (lambda x w2) the QUBO is minimised with classical
simulated annealing (used here ONLY as a fast surrogate solver for hyperparameter selection;
the reported smoothing is done by QAOA in step 3).  The donors are split into two folds
(sorted donor ids, alternating); the Sections of one fold get the (lambda, w2) with the best
pooled test accuracy on the OTHER fold, so no Section is tuned on its own labels.

lambda is given per 8 neighbours: the effective weight is lambda * 8 / k (k = 50 -> 0.16 lambda).

  python step2_select_lambda.py --seed 42 --out results/lambda                 # all train fractions
  python step2_select_lambda.py --seed 42 --ratios 0.3 --out results/lambda    # one fraction (Slurm array)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatiaq.predictions_io import discover_runs, iter_sections, ratio_dirs, read_run_config
from spatiaq.qubo import DEFAULT_ORDER, anneal, knn_graph, ordinal_penalty, score, section_coordinates


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", default="results/train")
    parser.add_argument("--config", default="spatial_q_hybrid")
    parser.add_argument("--seed", type=int, required=True, help="training seed of the run")
    parser.add_argument("--ratios", nargs="*", type=float, default=None, help="train fractions (default: all)")
    parser.add_argument("--adata", default=None)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--w2s", nargs="+", type=float, default=[1.0, 3.0])
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--anneal-seed", type=int, default=0)
    parser.add_argument("--out", default="results/lambda")
    return parser.parse_args()


def run_suffix(ratios):
    """'' for all train fractions, '_t10' / '_t10_t30' when a job handles only some of them."""
    return "".join(f"_t{int(round(100 * r))}" for r in sorted(ratios)) if ratios else ""


def grid_name(lam, w2):
    return f"lam{lam:g}_w2{w2:g}"


def select(grid, k):
    """Cross-donor choice; grid has one row per (train_fraction, Section, donor, setting)."""
    donors = sorted(grid["donor"].astype(str).unique())
    fold_of = {d: i % 2 for i, d in enumerate(donors)}
    grid = grid.copy()
    grid["fold"] = grid["donor"].astype(str).map(fold_of)
    rows = []
    for fraction, block in grid.groupby("train_fraction"):
        for fold in sorted(block["fold"].unique()):
            tune = block[block["fold"] != fold]
            if tune.empty:  # a single donor (smoke test): tune on everything
                tune = block
            totals = tune.groupby("setting")[["n_correct", "n_test"]].sum()
            best = (totals["n_correct"] / totals["n_test"]).idxmax()
            chosen = block[(block["fold"] == fold) & (block["setting"] == best)]
            for _, row in chosen.iterrows():
                rows.append({"train_fraction": fraction, "Section": row["Section"], "donor": row["donor"],
                             "fold": fold, "selected": best, "lam": row["lam"], "w2": row["w2"], "k": k,
                             "lam_eff": row["lam"] * 8.0 / k,
                             "tune_accuracy": float(totals.loc[best, "n_correct"] / totals.loc[best, "n_test"])})
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = list(discover_runs([args.train_dir], [args.config], [args.seed]))
    if not runs:
        raise SystemExit(f"{args.config}_seed{args.seed} not found in {args.train_dir}")
    config, seed, run_dir = runs[0]
    suffix = run_suffix(args.ratios)
    cfg = read_run_config(run_dir)
    order = cfg.get("ordinal_labels", DEFAULT_ORDER)
    ranks_of = {str(label): i for i, label in enumerate(order)}
    import anndata

    adata = anndata.read_h5ad(args.adata or cfg["resolved_adata_path"])
    rows = []
    for tag, fraction, directory in ratio_dirs(run_dir, args.ratios):
        for item in iter_sections(directory, cfg.get("label_key", "Layer annotation")):
            started = time.time()
            classes = item["classes"]
            coords, donor = section_coordinates(adata, cfg, item["section"], item["cells"])
            graph = knn_graph(coords, args.k)
            unary = -np.log(np.clip(item["probabilities"], 1e-9, 1.0))
            test = np.flatnonzero(item["split"] == "test")
            truth = item["truth"][test].astype(object)
            names = np.array(classes, dtype=object)
            for w2 in args.w2s:
                weights = ordinal_penalty(classes, order, 1.0, w2)
                for lam in args.lams:
                    labels = anneal(unary, graph, weights, lam * 8.0 / args.k, sweeps=args.sweeps,
                                    seed=args.anneal_seed)
                    row = {"train_fraction": fraction, "Section": item["section"], "donor": donor,
                           "setting": grid_name(lam, w2), "lam": lam, "w2": w2}
                    row.update(score(truth, names[labels][test], ranks_of))
                    rows.append(row)
            print(f"{config}_seed{seed} {tag} {item['section']}: {len(args.lams) * len(args.w2s)} settings "
                  f"{time.time() - started:.0f}s", flush=True)
    grid = pd.DataFrame(rows)
    if grid.empty:
        raise SystemExit(f"no finished Sections for {config}_seed{seed} {args.ratios or ''}")
    grid.to_csv(out / f"lambda_grid_{config}_seed{seed}{suffix}.csv", index=False)
    table = select(grid, args.k)
    table.to_csv(out / f"lambda_selection_{config}_seed{seed}{suffix}.csv", index=False)
    print(table.groupby(["train_fraction", "fold"])["selected"].first().to_string())
    print(f"wrote {out}/lambda_selection_{config}_seed{seed}{suffix}.csv")


if __name__ == "__main__":
    main()
