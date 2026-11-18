#!/usr/bin/env python3
"""Select ordinal-QUBO weights on a held-out calibration subset, never evaluation labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from prad_io import (
    calibration_mask, coordinates_for_cells, load_classifier_result, resolve_order,
)
from spatiaq.qubo import anneal, knn_graph, ordinal_penalty


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-results", default="results/train")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--label-key", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--lams", nargs="+", type=float, default=[0.25, 0.5, 1, 2, 4, 8])
    parser.add_argument("--w2s", nargs="+", type=float, default=[1, 3])
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--order-file", default="label_orders.json")
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _, metadata, frame, classes, probabilities = load_classifier_result(
        args.train_results, args.subset, args.label_key, args.seed
    )
    cells = frame["cell_id"].astype(str).to_numpy()
    truth = frame[args.label_key].astype(str).to_numpy()
    coordinates, adata = coordinates_for_cells(metadata["full_path"], cells, metadata["spatial_key"])
    order, order_source = resolve_order(adata, args.label_key, classes, args.order_file)
    calibrate = calibration_mask(truth, args.seed, args.calibration_fraction)
    graph = knn_graph(coordinates, args.k)
    unary = -np.log(np.clip(probabilities, 1e-9, 1.0))
    names = np.asarray(classes, dtype=object)
    rows = []
    for w2 in args.w2s:
        weights = ordinal_penalty(classes, order, 1.0, w2)
        for lam in args.lams:
            lam_eff = float(lam) * 8.0 / args.k
            labels = anneal(
                unary, graph, weights, lam_eff, sweeps=args.sweeps,
                seed=args.seed + int(round(lam * 100)) + int(round(w2 * 1000)),
            )
            predicted = names[labels]
            rows.append({
                "subset": args.subset, "label_key": args.label_key, "seed": args.seed,
                "lam": float(lam), "lam_eff": lam_eff, "w2": float(w2), "k": args.k,
                "calibration_accuracy": accuracy_score(truth[calibrate], predicted[calibrate]),
                "calibration_macro_f1": f1_score(
                    truth[calibrate], predicted[calibrate], average="macro", zero_division=0
                ),
            })
    grid = pd.DataFrame(rows).sort_values(
        ["calibration_accuracy", "calibration_macro_f1", "lam", "w2"],
        ascending=[False, False, True, True], kind="mergesort",
    )
    best = grid.iloc[0].to_dict()
    grid.to_csv(out / "lambda_grid.csv", index=False)
    pd.DataFrame([best]).to_csv(out / "lambda_selection.csv", index=False)
    split = pd.DataFrame({
        "cell_id": cells, "truth": truth,
        "evaluation_role": np.where(calibrate, "calibration", "evaluation"),
    })
    split.to_csv(out / "evaluation_split.csv.gz", index=False, compression="gzip")
    audit = {
        "subset": args.subset, "label_key": args.label_key, "seed": args.seed,
        "classes": classes, "ordinal_order": order, "ordinal_order_source": order_source,
        "n_test": int(len(cells)), "n_calibration": int(calibrate.sum()),
        "n_evaluation": int((~calibrate).sum()), "calibration_fraction": args.calibration_fraction,
        "selection_uses_evaluation_labels": False,
        "selection_solver": "classical simulated annealing; final reported labels use QAOA",
        "selected": best,
    }
    (out / "selection_metadata.json").write_text(json.dumps(audit, indent=2))
    print(pd.DataFrame([best]).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
