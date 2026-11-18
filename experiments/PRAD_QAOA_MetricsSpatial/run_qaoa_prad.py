#!/usr/bin/env python3
"""Solve PRAD ordinal-QUBO spatial smoothing with the v10 QAOA implementation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, balanced_accuracy_score, f1_score,
    matthews_corrcoef,
)

from evaluation_outputs import comparison_row, save_spatial_png
from prad_io import coordinates_for_cells, load_classifier_result
from spatiaq.qaoa_solver import (
    angles_to_json, partition, probability_scores, qaoa_descent,
    qaoa_marginals, smoothed_log_probabilities, tempered_probabilities, train_angles,
)
from spatiaq.qubo import (
    anneal, choose_patches, energy, knn_graph, ordinal_penalty, patch_costs, path_mixer,
)


TEMPERATURES = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


class PRADProblem:
    def __init__(self, classes, probabilities, coordinates, order, k, lam, w2, seed):
        self.classes = list(classes)
        self.key = tuple(self.classes)
        self.unary = -np.log(np.clip(probabilities, 1e-9, 1.0))
        self.graph = knn_graph(coordinates, k)
        self.weights = ordinal_penalty(self.classes, order, 1.0, w2)
        self.mixer = path_mixer(self.classes, order)
        self.lam = float(lam)
        self.start = self.unary.argmin(axis=1)
        self._late = None
        self.seed = int(seed)

    @property
    def late(self):
        if self._late is None:
            self._late = anneal(
                self.unary, self.graph, self.weights, self.lam, sweeps=6, seed=self.seed
            )
        return self._late

    def blocks(self, size, count, rng):
        return [
            patch_costs(cells, self.unary, self.graph, self.weights, self.lam, context)
            for context in (self.start, self.late)
            for cells in choose_patches(self.graph, context, size, count, rng)
        ]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-results", default="results/train")
    parser.add_argument("--selection", required=True)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--label-key", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument(
        "--max-state-size", type=int, default=512,
        help="cap classes**block_size for tractable exact statevector simulation",
    )
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--sweeps", type=int, default=3)
    parser.add_argument("--angle-blocks", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def metric_row(scope, method, truth, prediction, classes, probabilities, order):
    truth = np.asarray(truth, dtype=str)
    prediction = np.asarray(prediction, dtype=str)
    ranks = {str(label): rank for rank, label in enumerate(order)}
    distance = np.asarray([
        abs(ranks.get(t, np.nan) - ranks.get(p, np.nan))
        for t, p in zip(truth, prediction)
    ])
    result = {
        "scope": scope, "method": method, "n": int(len(truth)),
        "Accuracy": accuracy_score(truth, prediction),
        "Balanced_Accuracy": balanced_accuracy_score(truth, prediction),
        "F1_macro": f1_score(truth, prediction, average="macro", zero_division=0),
        "F1_weighted": f1_score(truth, prediction, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(truth, prediction),
        "ARI": adjusted_rand_score(truth, prediction),
        "cross_order_error_rate": float(np.nanmean(distance >= 2)),
    }
    if probabilities is not None:
        result.update(probability_scores(truth, classes, probabilities))
    return result


def choose_temperature(logp, truth, classes, calibration):
    rows = []
    for temperature in TEMPERATURES:
        probabilities = tempered_probabilities(logp, temperature)
        score = probability_scores(truth[calibration], classes, probabilities[calibration])
        rows.append({"temperature": temperature, **score})
    table = pd.DataFrame(rows).sort_values(
        ["log_loss", "temperature"], ascending=[True, True], kind="mergesort"
    )
    return float(table.iloc[0]["temperature"]), table


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "complete.json"
    required = (
        out / "metrics.csv", out / "comparison_metrics.csv",
        out / "comparison_metrics_by_scope.csv", out / "qaoa_predictions.csv.gz",
        out / "probabilities.npz", out / "spatial_all_test.png",
        out / "spatial_evaluation.png",
    )
    if args.resume and complete.exists() and all(path.exists() for path in required):
        print(f"complete QAOA result exists in {out}; skipping")
        return

    _, metadata, frame, classes, probabilities = load_classifier_result(
        args.train_results, args.subset, args.label_key, args.seed
    )
    selection_dir = Path(args.selection)
    selected = pd.read_csv(selection_dir / "lambda_selection.csv").iloc[0]
    selection_meta = json.loads((selection_dir / "selection_metadata.json").read_text())
    roles = pd.read_csv(selection_dir / "evaluation_split.csv.gz").set_index("cell_id")
    cells = frame["cell_id"].astype(str).to_numpy()
    roles = roles.reindex(cells)
    if roles["evaluation_role"].isna().any():
        raise ValueError("QUBO selection split does not match classifier prediction cells")
    calibration = roles["evaluation_role"].to_numpy() == "calibration"
    evaluation = ~calibration
    truth = frame[args.label_key].astype(str).to_numpy()
    coordinates, _ = coordinates_for_cells(metadata["full_path"], cells, metadata["spatial_key"])
    order = selection_meta["ordinal_order"]
    problem = PRADProblem(
        classes, probabilities, coordinates, order, args.k,
        float(selected["lam_eff"]), float(selected["w2"]), args.seed,
    )

    effective_block_size = int(args.block_size)
    while effective_block_size > 1 and len(classes) ** effective_block_size > args.max_state_size:
        effective_block_size -= 1
    print(
        f"QAOA classes={len(classes)} requested_block_size={args.block_size} "
        f"effective_block_size={effective_block_size} "
        f"state_size={len(classes) ** effective_block_size}", flush=True,
    )

    rng = np.random.default_rng(args.seed + 991)
    item = {"section": f"{args.subset}:{args.label_key}", "classes": classes}
    angles, angle_log = train_angles(
        [item], lambda _: problem, effective_block_size, args.depth, args.shots, rng,
        angle_sections=1, val_sections=0, blocks_per_section=args.angle_blocks,
    )
    (out / "qaoa_angles.json").write_text(json.dumps(angles_to_json(angles, angle_log), indent=2))
    blocks = partition(problem.graph, effective_block_size, rng)
    final, hit_rate, hit_sizes = qaoa_descent(
        problem.start, blocks, problem, angles, args.sweeps, args.shots, rng
    )
    logp = smoothed_log_probabilities(problem, final)
    temperature, temperature_table = choose_temperature(logp, truth, classes, calibration)
    prob_smoothed = tempered_probabilities(logp, temperature)
    prob_qaoa = qaoa_marginals(problem, final, blocks, angles)
    names = np.asarray(classes, dtype=object)
    classifier_prediction = names[problem.start]
    qaoa_prediction = names[final]

    rows = []
    for scope, mask in (("calibration", calibration), ("evaluation", evaluation), ("all_test", np.ones(len(cells), bool))):
        rows.append(metric_row(scope, "classifier", truth[mask], classifier_prediction[mask],
                               classes, probabilities[mask], order))
        rows.append(metric_row(scope, "qaoa", truth[mask], qaoa_prediction[mask],
                               classes, prob_smoothed[mask], order))
        rows.append(metric_row(scope, "qaoa_measurement", truth[mask], qaoa_prediction[mask],
                               classes, prob_qaoa[mask], order))
    metrics = pd.DataFrame(rows)
    for key, value in {
        "subset": args.subset, "label_key": args.label_key, "seed": args.seed,
        "k": args.k, "lam": float(selected["lam"]), "lam_eff": problem.lam,
        "w2": float(selected["w2"]), "temperature": temperature,
        "qaoa_optimum_hit_rate": hit_rate,
        "energy_classifier": energy(problem.unary, problem.graph, problem.weights, problem.lam, problem.start),
        "energy_qaoa": energy(problem.unary, problem.graph, problem.weights, problem.lam, final),
        "changed_cells": int(np.sum(final != problem.start)),
    }.items():
        metrics[key] = value
    for size, value in hit_sizes.items():
        metrics[f"hit_rate_block_size{size}"] = value
    metrics.to_csv(out / "metrics.csv", index=False)

    comparison_rows = []
    for scope, mask in (
        ("calibration", calibration),
        ("evaluation", evaluation),
        ("all_test", np.ones(len(cells), dtype=bool)),
    ):
        comparison_rows.append(comparison_row(
            args.subset, args.label_key, args.seed, scope, truth[mask],
            classifier_prediction[mask], probabilities[mask],
            qaoa_prediction[mask], prob_smoothed[mask], classes,
        ))
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(out / "comparison_metrics_by_scope.csv", index=False)
    comparison[comparison["scope"] == "evaluation"].to_csv(
        out / "comparison_metrics.csv", index=False
    )
    temperature_table.to_csv(out / "temperature_selection.csv", index=False)
    predictions = pd.DataFrame({
        "cell_id": cells, args.label_key: truth,
        "evaluation_role": np.where(calibration, "calibration", "evaluation"),
        "prediction_classifier": classifier_prediction,
        "prediction_qaoa": qaoa_prediction,
        "changed_by_qaoa": final != problem.start,
    })
    predictions.to_csv(out / "qaoa_predictions.csv.gz", index=False, compression="gzip")
    np.savez_compressed(
        out / "probabilities.npz", cells=cells, classes=np.asarray(classes, dtype=str),
        probability_classifier=probabilities.astype(np.float32),
        probability_smoothed=prob_smoothed, probability_qaoa=prob_qaoa,
    )
    save_spatial_png(
        out / "spatial_all_test.png", coordinates, truth,
        classifier_prediction, qaoa_prediction,
        args.label_key, args.subset, args.seed,
    )
    save_spatial_png(
        out / "spatial_evaluation.png", coordinates, truth,
        classifier_prediction, qaoa_prediction,
        args.label_key, args.subset, args.seed, mask=evaluation,
    )
    completion = {
        "subset": args.subset, "label_key": args.label_key, "seed": args.seed,
        "model": "spatial_q_hybrid -> ordinal QUBO k=50 -> QAOA",
        "ordinal_order": order, "ordinal_order_source": selection_meta["ordinal_order_source"],
        "selection_uses_evaluation_labels": False,
        "metric_names": {
            "test_final": "raw spatial_q_hybrid classifier prediction",
            "test_refined": "ordinal QUBO spatial smoothing solved by QAOA",
            "primary_scope": "evaluation",
        },
        "spatial_png": ["spatial_all_test.png", "spatial_evaluation.png"],
        "qaoa": {"requested_block_size": args.block_size,
                 "effective_block_size": effective_block_size,
                 "max_state_size": args.max_state_size, "depth": args.depth,
                 "shots": args.shots, "sweeps": args.sweeps},
    }
    complete.write_text(json.dumps(completion, indent=2))
    print(metrics[metrics["scope"] == "evaluation"].to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
