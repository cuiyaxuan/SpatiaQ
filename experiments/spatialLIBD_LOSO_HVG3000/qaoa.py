#!/usr/bin/env python3
"""Tune QUBO on training-section calibration spots, then refine one held-out slice."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from config import Config
from data import ORIGINAL_DIAG_KEY, PROJECT_KEY, ROLE_KEY
from evaluation import METRIC_NAMES, comparison_metrics, per_class_metrics
from spatiaq.hybrid.qaoa_core import (
    anneal, choose_patches, energy, knn_graph, ordinal_penalty, partition,
    patch_costs, path_mixer, qaoa_descent, train_angles,
)
from utils import atomic_csv, atomic_h5ad, atomic_json, safe_name


def records_from_training(adata, cfg, classes):
    probabilities_all = np.asarray(
        adata.obsm["loso_calibrated_probabilities"], dtype=np.float64
    )
    records = []
    sections = adata.obs[cfg.section_key].astype(str).to_numpy()
    for section in pd.unique(sections):
        positions = np.flatnonzero(sections == section)
        probabilities = probabilities_all[positions]
        probabilities /= np.maximum(probabilities.sum(1, keepdims=True), 1e-12)
        obs = adata.obs.iloc[positions]
        records.append({
            "section": str(section), "positions": positions,
            "coords": np.asarray(adata.obsm[cfg.spatial_key])[positions, :2],
            "probabilities": probabilities,
            "unary": -np.log(np.clip(probabilities, 1e-9, 1.0)),
            "truth": obs[cfg.label_key].astype(object).to_numpy(),
            "validation": obs[ROLE_KEY].astype(str).to_numpy() == "calibration",
            "classes": classes,
        })
    return records


def record_from_test(adata, cfg, classes):
    probabilities = np.asarray(
        adata.obsm["loso_calibrated_probabilities"], dtype=np.float64
    )
    probabilities /= np.maximum(probabilities.sum(1, keepdims=True), 1e-12)
    return {
        "section": str(adata.obs[cfg.section_key].astype(str).iloc[0]),
        "positions": np.arange(adata.n_obs, dtype=np.int64),
        "coords": np.asarray(adata.obsm[cfg.spatial_key])[:, :2],
        "probabilities": probabilities,
        "unary": -np.log(np.clip(probabilities, 1e-9, 1.0)),
        "truth": adata.obs[cfg.label_key].astype(object).to_numpy(),
        "classes": classes,
    }


def tune_qubo(training_records, cfg, seed, output_dir):
    rows = []
    class_to_index = {label: index for index, label in enumerate(training_records[0]["classes"])}
    for record in training_records:
        graph = knn_graph(record["coords"], cfg.qubo_k)
        validation = np.flatnonzero(record["validation"] & pd.notna(record["truth"]))
        truth = np.asarray(
            [class_to_index.get(str(item), -1) for item in record["truth"]], dtype=np.int64
        )[validation]
        valid = truth >= 0
        if not valid.any():
            raise ValueError(f"{record['section']}: calibration subset is empty")
        for w2 in cfg.qubo_w2s:
            weights = ordinal_penalty(record["classes"], cfg.ordinal_labels, w2)
            for nominal in cfg.qubo_lams:
                lam = nominal * 8.0 / cfg.qubo_k
                labels = anneal(
                    record["unary"], graph, weights, lam,
                    seed=seed + int(record["section"]),
                )
                rows.append({
                    "seed": seed, "validation_section": record["section"],
                    "lam_nominal": nominal, "lam_effective": lam, "w2": w2,
                    "n_validation": int(valid.sum()),
                    "n_correct": int(np.sum(labels[validation][valid] == truth[valid])),
                })
        print(f"QUBO calibration tuning {record['section']} done", flush=True)
    tuning = pd.DataFrame(rows)
    atomic_csv(tuning, output_dir / "qubo_tuning.csv")
    totals = tuning.groupby(["lam_nominal", "lam_effective", "w2"])[
        ["n_correct", "n_validation"]
    ].sum()
    score = totals.n_correct / totals.n_validation
    best = score.idxmax()
    selection = {
        "seed": int(seed), "lam_nominal": float(best[0]),
        "lam_effective": float(best[1]), "w2": float(best[2]),
        "calibration_accuracy": float(score.loc[best]),
        "selection_source": "calibration spots from the three training diag10 sections only",
    }
    atomic_json(selection, output_dir / "qubo_selection.json")
    return selection


def prepare_problem(record, selected, cfg, seed):
    graph = knn_graph(record["coords"], cfg.qubo_k)
    weights = ordinal_penalty(record["classes"], cfg.ordinal_labels, selected["w2"])
    start = record["unary"].argmin(1)
    late = anneal(
        record["unary"], graph, weights, selected["lam_effective"],
        seed=seed, sweeps=6,
    )
    return {
        **record, "graph": graph, "weights": weights, "start": start,
        "late": late, "lam": selected["lam_effective"], "w2": selected["w2"],
    }


def fit_angles(training_problems, cfg, seed, output_dir):
    path = output_dir / "qaoa_angles.json"
    if path.exists():
        stored = json.loads(path.read_text())
        return {
            int(size): np.asarray(value, dtype=float)
            for size, value in stored["angles"].items()
        }, stored
    rng = np.random.default_rng([seed, 2301])
    problems = list(training_problems)
    validation_problems = problems[:1]
    fitting_problems = problems[1:] or problems
    mixer = path_mixer(problems[0]["classes"], cfg.ordinal_labels)
    angles, details = {}, {}
    for size in range(1, cfg.qaoa_block_size + 1):
        train_costs, validation_costs = [], []
        for destination, items in (
            (train_costs, fitting_problems), (validation_costs, validation_problems)
        ):
            for problem in items:
                for context in (problem["start"], problem["late"]):
                    patches = choose_patches(problem["graph"], context, size, 16, rng)
                    destination.extend([
                        patch_costs(
                            cells, problem["unary"], problem["graph"],
                            problem["weights"], problem["lam"], context,
                        )
                        for cells in patches
                    ])
        if not train_costs:
            raise RuntimeError(f"no QAOA training blocks of size {size}")
        angles[size], details[str(size)] = train_angles(
            train_costs, validation_costs, mixer,
            cfg.qaoa_depth, cfg.qaoa_shots, rng,
        )
        print(f"QAOA angles size={size}: {details[str(size)]}", flush=True)
    stored = {
        "seed": int(seed),
        "angles": {str(key): [float(x) for x in value] for key, value in angles.items()},
        "details": details,
        "trained_on": [item["section"] for item in fitting_problems],
        "validated_on": [item["section"] for item in validation_problems],
        "test_section_used": False,
    }
    atomic_json(stored, path)
    return angles, stored


def run(calibration_path, test_path, output_path, cfg):
    calibration = ad.read_h5ad(calibration_path)
    test = ad.read_h5ad(test_path)
    metadata = test.uns[PROJECT_KEY]
    calibration_metadata = calibration.uns[PROJECT_KEY]
    if metadata["fold"]["fold_id"] != calibration_metadata["fold"]["fold_id"]:
        raise ValueError("calibration and test artifacts belong to different folds")
    seed = int(metadata["seed"])
    fold = metadata["fold"]
    classes = [str(item) for item in metadata["schema"]["classes"]]
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = output_dir / "qaoa_sections"
    artifact_dir.mkdir(exist_ok=True)

    training_records = records_from_training(calibration, cfg, classes)
    selected = tune_qubo(training_records, cfg, seed, output_dir)
    training_problems = [
        prepare_problem(record, selected, cfg, seed + index)
        for index, record in enumerate(training_records)
    ]
    angles, angle_info = fit_angles(training_problems, cfg, seed, output_dir)
    test_record = record_from_test(test, cfg, classes)
    problem = prepare_problem(test_record, selected, cfg, seed + 1009)
    mixer = path_mixer(classes, cfg.ordinal_labels)
    artifact = artifact_dir / f"{safe_name(problem['section'])}.npz"
    if artifact.exists():
        saved = np.load(artifact)
        labels = saved["labels"]
        hit_rate = float(saved["hit_rate"])
        hit_by_size = json.loads(str(saved["hit_by_size"]))
    else:
        rng = np.random.default_rng([seed, 2903, int(problem["section"])])
        blocks = partition(problem["graph"], cfg.qaoa_block_size, rng)
        labels, hit_rate, hit_by_size = qaoa_descent(
            problem["start"], blocks, problem["unary"], problem["graph"],
            problem["weights"], problem["lam"], angles, mixer,
            cfg.qaoa_shots, cfg.qaoa_sweeps, rng,
        )
        np.savez_compressed(
            artifact, labels=labels, hit_rate=hit_rate,
            hit_by_size=json.dumps({str(key): float(value) for key, value in hit_by_size.items()}),
        )
    classifier = np.asarray(classes, dtype=object)[problem["start"]]
    refined = np.asarray(classes, dtype=object)[labels]
    probabilities = problem["probabilities"]
    support = probabilities[np.arange(len(labels)), labels]
    test.obs["loso_qaoa_label"] = pd.Categorical(refined, categories=classes)
    test.obs["loso_qaoa_classifier_support"] = support.astype(np.float32)
    test.obs["loso_qaoa_changed_label"] = refined != classifier

    truth = problem["truth"]
    labelled = pd.notna(truth)
    outside = labelled & ~test.obs[ORIGINAL_DIAG_KEY].to_numpy(dtype=bool)
    metric_rows, layer_rows = [], []
    for scope, mask in (("test_full", labelled), ("test_outside_original_diag10", outside)):
        base = {
            "seed": seed, "fold_id": fold["fold_id"], "donor": fold["donor"],
            "test_section": fold["test_section"], "scope": scope,
        }
        metric_rows.append({
            **base,
            **comparison_metrics(
                truth[mask].astype(str), classifier[mask], refined[mask],
                classes, probabilities[mask],
            ),
            "qubo_energy": energy(
                problem["unary"], problem["graph"], problem["weights"],
                problem["lam"], labels,
            ),
            "lam_effective": problem["lam"], "w2": problem["w2"],
            "qaoa_hit_rate": hit_rate,
            **{f"qaoa_hit_rate_size{key}": float(value) for key, value in hit_by_size.items()},
        })
        layer_rows.extend(per_class_metrics(
            truth[mask].astype(str), classifier[mask], refined[mask], classes, base
        ))
    metadata["stage"] = "qaoa_complete"
    metadata["schema"].update({
        "qaoa_label_obs_key": "loso_qaoa_label",
        "qaoa_classifier_support_obs_key": "loso_qaoa_classifier_support",
        "qaoa_changed_obs_key": "loso_qaoa_changed_label",
        "qaoa_probability_semantics": (
            "QAOA returns a hard label. loso_qaoa_classifier_support is the calibrated "
            "classifier probability assigned to that label, not a QAOA posterior."
        ),
    })
    metadata["qubo_selection"] = selected
    metadata["qaoa_angle_training"] = angle_info
    metadata["test_labels_used_for_qaoa_selection"] = False
    test.uns[PROJECT_KEY] = metadata
    metric_frame = pd.DataFrame(metric_rows)
    # The same 24 metrics under the names used by the other SpatiaQ experiments
    # (test_final_* = classifier, test_refined_* = QAOA); the original columns are kept
    # because collect.py and verify_outputs.py read them.
    for prefix, source in (("test_final", "classifier"), ("test_refined", "refined")):
        for name in METRIC_NAMES:
            metric_frame[f"{prefix}_{name}"] = metric_frame[f"{source}_{name}"]
    atomic_csv(metric_frame, output_dir / "qaoa_metrics.csv")
    atomic_csv(pd.DataFrame(layer_rows), output_dir / "qaoa_per_layer.csv")
    atomic_h5ad(test, output_path, cfg.h5ad_compression)
    print(
        f"QAOA fold={fold['fold_id']} seed={seed} hit={hit_rate:.3f} "
        f"changed={int((refined != classifier).sum())}", flush=True,
    )
    print(f"wrote {output_path}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.calibration, arguments.test, arguments.output, Config())
