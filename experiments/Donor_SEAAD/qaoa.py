#!/usr/bin/env python3
"""Tune the ordinal QUBO across donors and produce only final QAOA labels."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from config import Config
from evaluation import comparison_metrics
from spatiaq.hybrid.qaoa_core import (
    anneal, choose_patches, energy, knn_graph, ordinal_penalty, partition,
    patch_costs, path_mixer, qaoa_descent, train_angles,
)
from utils import atomic_csv, atomic_h5ad, atomic_json, safe_name, train_tag


def section_records(adata, cfg, tag, classes):
    probability_key = f"v11_spatial_q_hybrid_probabilities_{tag}"
    split_key = f"v11_split_{tag}"
    if probability_key not in adata.obsm or split_key not in adata.obs:
        raise KeyError(f"classifier result for {tag} is missing")
    probabilities_all = np.asarray(adata.obsm[probability_key], dtype=np.float64)
    records = []
    for section in pd.unique(adata.obs[cfg.section_key].dropna()):
        mask = np.asarray(adata.obs[cfg.section_key] == section)
        positions = np.flatnonzero(mask)
        probabilities = probabilities_all[positions]
        if not np.isfinite(probabilities).any():
            continue
        probabilities = np.nan_to_num(probabilities, nan=0.0)
        probabilities /= np.maximum(probabilities.sum(1, keepdims=True), 1e-12)
        unary = -np.log(np.clip(probabilities, 1e-9, 1.0))
        # A donor-specific classifier has no output neuron for a class absent
        # from that donor. Those columns are exact zero in train.py, so QAOA
        # must not invent an unavailable donor class during spatial smoothing.
        unary[probabilities <= 0.0] = 1e6
        obs = adata.obs.iloc[positions]
        donor = str(obs[cfg.donor_key].iloc[0])
        records.append({
            "section": str(section), "donor": donor, "positions": positions,
            "coords": np.asarray(adata.obsm[cfg.spatial_key])[positions],
            "probabilities": probabilities,
            "unary": unary,
            "truth": obs[cfg.label_key].astype(str).to_numpy(),
            "split": obs[split_key].astype(str).to_numpy(),
            "classes": classes,
        })
    return records


def tune_qubo(records, cfg, seed, tag, output_dir):
    rows = []
    class_to_index = {label: i for i, label in enumerate(records[0]["classes"])}
    for record in records:
        graph = knn_graph(record["coords"], cfg.qubo_k)
        test = np.flatnonzero(record["split"] == "test")
        truth = np.array([class_to_index.get(x, -1) for x in record["truth"]])[test]
        valid = truth >= 0
        for w2 in cfg.qubo_w2s:
            weights = ordinal_penalty(record["classes"], cfg.ordinal_labels, w2)
            for nominal in cfg.qubo_lams:
                lam = nominal * 8.0 / cfg.qubo_k
                labels = anneal(record["unary"], graph, weights, lam, seed=seed)
                correct = int(np.sum(labels[test][valid] == truth[valid]))
                rows.append({
                    "seed": seed, "train_fraction": float(tag[5:]) / 100,
                    "Section": record["section"], "donor": record["donor"],
                    "lam_nominal": nominal, "lam_effective": lam, "w2": w2,
                    "n_test": int(valid.sum()), "n_correct": correct,
                })
        print(f"{tag} tuning {record['section']} done", flush=True)
    tuning = pd.DataFrame(rows)
    atomic_csv(tuning, output_dir / f"qubo_tuning_{tag}.csv")

    donors = sorted(tuning.donor.unique())
    fold_of = {donor: i % 2 for i, donor in enumerate(donors)}
    tuning["fold"] = tuning.donor.map(fold_of)
    selections = []
    for fold in sorted(tuning.fold.unique()):
        validation = tuning[tuning.fold != fold]
        if validation.empty:
            validation = tuning
        totals = validation.groupby(["lam_nominal", "lam_effective", "w2"])[
            ["n_correct", "n_test"]
        ].sum()
        score = totals.n_correct / totals.n_test
        best = score.idxmax()
        for record in records:
            if fold_of[record["donor"]] == fold:
                selections.append({
                    "seed": seed, "train_fraction": float(tag[5:]) / 100,
                    "Section": record["section"], "donor": record["donor"], "fold": fold,
                    "lam_nominal": float(best[0]), "lam_effective": float(best[1]),
                    "w2": float(best[2]), "validation_accuracy": float(score.loc[best]),
                })
    selection = pd.DataFrame(selections)
    atomic_csv(selection, output_dir / f"qubo_selection_{tag}.csv")
    return {row.Section: row for row in selection.itertuples(index=False)}


def prepare_problem(record, selected, cfg, seed):
    graph = knn_graph(record["coords"], cfg.qubo_k)
    weights = ordinal_penalty(record["classes"], cfg.ordinal_labels, selected.w2)
    start = record["unary"].argmin(1)
    late = anneal(record["unary"], graph, weights, selected.lam_effective,
                  seed=seed, sweeps=6)
    return {
        **record, "graph": graph, "weights": weights, "start": start, "late": late,
        "lam": selected.lam_effective, "w2": selected.w2,
    }


def fit_angles(problems, cfg, seed, tag, output_dir):
    path = output_dir / f"qaoa_angles_{tag}.json"
    if path.exists():
        stored = json.loads(path.read_text())
        return {int(size): np.asarray(values, dtype=float) for size, values in stored["angles"].items()}, stored
    rng = np.random.default_rng([seed, int(tag[5:])])
    count = min(8, len(problems))
    chosen = [problems[i] for i in rng.permutation(len(problems))[:count]]
    n_validation = min(2, max(0, len(chosen) - 1))
    validation_problems, training_problems = chosen[:n_validation], chosen[n_validation:]
    mixer = path_mixer(problems[0]["classes"], cfg.ordinal_labels)
    angles, details = {}, {}
    for size in range(1, cfg.qaoa_block_size + 1):
        train_costs, validation_costs = [], []
        for destination, items in ((train_costs, training_problems),
                                   (validation_costs, validation_problems)):
            for problem in items:
                for context in (problem["start"], problem["late"]):
                    patches = choose_patches(problem["graph"], context, size, 16, rng)
                    destination.extend([
                        patch_costs(cells, problem["unary"], problem["graph"],
                                    problem["weights"], problem["lam"], context)
                        for cells in patches
                    ])
        if not train_costs:
            raise RuntimeError(f"no QAOA training blocks of size {size}")
        angles[size], details[str(size)] = train_angles(
            train_costs, validation_costs, mixer, cfg.qaoa_depth, cfg.qaoa_shots, rng
        )
        print(f"{tag} QAOA angles size={size}: {details[str(size)]}", flush=True)
    stored = {
        "seed": seed, "tag": tag,
        "angles": {str(k): [float(x) for x in v] for k, v in angles.items()},
        "details": details,
        "trained_on": [x["section"] for x in training_problems],
        "validated_on": [x["section"] for x in validation_problems],
    }
    atomic_json(stored, path)
    return angles, stored


def evaluate_layers(truth, predicted, classes, base):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0
    )
    return [{**base, "layer": label, "support": int(support[i]),
             "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, label in enumerate(classes)]


def run(input_path, output_path, cfg):
    adata = ad.read_h5ad(input_path)
    metadata = adata.uns["QuantumReuploadST_v11"]
    seed = int(metadata["seed"])
    seed_dir = Path(output_path).parent
    seed_dir.mkdir(parents=True, exist_ok=True)
    qaoa_work = seed_dir / "qaoa_sections"
    qaoa_work.mkdir(exist_ok=True)
    all_metrics, all_layers = [], []

    for train_fraction in cfg.train_fractions:
        tag = train_tag(train_fraction)
        schema = metadata["schema"][tag]
        classes = [str(x) for x in schema["classes"]]
        records = section_records(adata, cfg, tag, classes)
        selected = tune_qubo(records, cfg, seed, tag, seed_dir)
        problems = [prepare_problem(record, selected[record["section"]], cfg, seed)
                    for record in records]
        angles, angle_info = fit_angles(problems, cfg, seed, tag, seed_dir)
        mixer = path_mixer(classes, cfg.ordinal_labels)
        labels_all = np.full(adata.n_obs, None, dtype=object)
        support_probability = np.full(adata.n_obs, np.nan, dtype=np.float32)
        ratio_metrics, ratio_layers = [], []
        artifact_dir = qaoa_work / tag
        artifact_dir.mkdir(exist_ok=True)
        for index, problem in enumerate(problems):
            artifact = artifact_dir / f"{safe_name(problem['section'])}.npz"
            if artifact.exists():
                saved = np.load(artifact)
                labels = saved["labels"]
                hit_rate = float(saved["hit_rate"])
                hit_by_size = json.loads(str(saved["hit_by_size"]))
            else:
                rng = np.random.default_rng([seed, int(100 * train_fraction), index])
                blocks = partition(problem["graph"], cfg.qaoa_block_size, rng)
                labels, hit_rate, hit_by_size = qaoa_descent(
                    problem["start"], blocks, problem["unary"], problem["graph"],
                    problem["weights"], problem["lam"], angles, mixer,
                    cfg.qaoa_shots, cfg.qaoa_sweeps, rng,
                )
                np.savez_compressed(
                    artifact, labels=labels, hit_rate=hit_rate,
                    hit_by_size=json.dumps({str(k): float(v) for k, v in hit_by_size.items()}),
                )
            predicted = np.asarray(classes, dtype=object)[labels]
            labels_all[problem["positions"]] = predicted
            support_probability[problem["positions"]] = problem["probabilities"][
                np.arange(len(labels)), labels
            ]
            test = np.flatnonzero(problem["split"] == "test")
            truth = problem["truth"][test]
            predicted_test = predicted[test]
            base = {
                "seed": seed, "train_fraction": train_fraction,
                "donor": problem["donor"], "Section": problem["section"],
            }
            row = {
                **base,
                **comparison_metrics(
                    truth,
                    np.asarray(problem["classes"], dtype=object)[problem["start"]][test],
                    predicted_test,
                    problem["classes"],
                    problem["probabilities"][test],
                ),
                "qubo_energy": energy(problem["unary"], problem["graph"], problem["weights"],
                                      problem["lam"], labels),
                "lam_effective": problem["lam"], "w2": problem["w2"],
                "qaoa_hit_rate": hit_rate,
                **{f"qaoa_hit_rate_size{k}": float(v) for k, v in hit_by_size.items()},
            }
            ratio_metrics.append(row)
            all_metrics.append(row)
            layer_rows = evaluate_layers(truth, predicted_test, classes, base)
            ratio_layers.extend(layer_rows)
            all_layers.extend(layer_rows)
            atomic_csv(pd.DataFrame(ratio_metrics), seed_dir / f"qaoa_metrics_{tag}.csv")
            atomic_csv(pd.DataFrame(ratio_layers), seed_dir / f"qaoa_per_layer_{tag}.csv")
            print(f"{tag} QAOA {problem['section']} hit={hit_rate:.3f}", flush=True)

        label_key = f"v11_qaoa_label_{tag}"
        support_key = f"v11_qaoa_label_classifier_probability_{tag}"
        adata.obs[label_key] = pd.Categorical(labels_all)
        adata.obs[support_key] = support_probability
        schema["qaoa_label_obs_key"] = label_key
        schema["qaoa_label_classifier_probability_obs_key"] = support_key
        schema["qaoa_probability_note"] = (
            "QAOA returns a hard smoothed label. The stored per-class probabilities are the "
            "spatial_q_hybrid softmax probabilities before QUBO/QAOA; this field is the "
            "classifier probability assigned to the final QAOA label."
        )
        schema["qubo_k"] = cfg.qubo_k
        schema["qaoa_depth"] = cfg.qaoa_depth
        schema["qaoa_shots"] = cfg.qaoa_shots
        schema["qaoa_angle_training"] = angle_info
    metadata["stage"] = "qaoa_complete"
    adata.uns["QuantumReuploadST_v11"] = metadata
    atomic_csv(pd.DataFrame(all_metrics), seed_dir / "qaoa_metrics.csv")
    atomic_csv(pd.DataFrame(all_layers), seed_dir / "qaoa_per_layer.csv")
    atomic_h5ad(adata, output_path, cfg.h5ad_compression)
    print(f"wrote {output_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-fractions", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7")
    args = parser.parse_args()
    cfg = Config(train_fractions=tuple(float(x) for x in args.train_fractions.split(",")))
    return args, cfg


if __name__ == "__main__":
    arguments, configuration = parse_args()
    run(arguments.input, arguments.output, configuration)
