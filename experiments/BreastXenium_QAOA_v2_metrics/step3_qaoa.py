#!/usr/bin/env python3
"""Solve each BreastXenium k=50 ordinal QUBO using transferred-angle QAOA."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, adjusted_mutual_info_score, adjusted_rand_score,
                             average_precision_score,
                             balanced_accuracy_score, cohen_kappa_score, completeness_score,
                             f1_score, fowlkes_mallows_score, homogeneity_score,
                             matthews_corrcoef, normalized_mutual_info_score, precision_score,
                             recall_score)
from sklearn.preprocessing import label_binarize

from spatiaq.qaoa_solver import (angles_to_json, partition, probability_scores, qaoa_descent,
                         qaoa_marginals, smoothed_log_probabilities,
                         tempered_probabilities, train_angles)
from spatiaq.qubo import (anneal, choose_patches, energy, knn_graph, ordinal_penalty, patch_costs,
                  path_mixer)


class BreastData:
    def __init__(self, dataset, item, lam, w2, k, seed):
        self.dataset = dataset
        self.item = {"section": dataset}
        self.classes = item["classes"].astype(str).tolist()
        self.order = item["ordinal_order"].astype(str).tolist()
        self.key = (tuple(self.classes), tuple(self.order))
        self.lam, self.w2 = float(lam), float(w2)
        self.graph = knn_graph(item["coordinates"], k)
        self.unary = -np.log(np.clip(item["probabilities"].astype(float), 1e-9, 1.0))
        self.weights = ordinal_penalty(self.classes, self.order, 1.0, self.w2)
        self.mixer = path_mixer(self.classes, self.order)
        self.start = self.unary.argmin(axis=1)
        self._late = None
        self.seed = seed

    @property
    def late(self):
        if self._late is None:
            self._late = anneal(self.unary, self.graph, self.weights, self.lam, sweeps=6, seed=self.seed)
        return self._late

    def blocks(self, size, count, rng):
        result = []
        for context in (self.start, self.late):
            for cells in choose_patches(self.graph, context, size, count, rng):
                result.append(patch_costs(cells, self.unary, self.graph, self.weights, self.lam, context))
        return result


def load_item(root, dataset, seed):
    # Backward compatible with step-1 files containing pandas object strings.
    z = np.load(Path(root) / dataset / f"seed{seed}" / "classifier_output.npz", allow_pickle=True)
    return {key: z[key] for key in z.files}


def score(truth, pred, labeled, ranks):
    truth, pred = truth[labeled], pred[labeled]
    distance = np.abs(np.array([ranks.get(x, np.nan) for x in truth]) -
                      np.array([ranks.get(x, np.nan) for x in pred]))
    return {
        "n_test": len(truth), "accuracy": accuracy_score(truth, pred),
        "balanced_accuracy": balanced_accuracy_score(truth, pred),
        "macro_precision": precision_score(truth, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(truth, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(truth, pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(truth, pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(truth, pred), "cohen_kappa": cohen_kappa_score(truth, pred),
        "ari": adjusted_rand_score(truth, pred),
        "nmi": normalized_mutual_info_score(truth, pred),
        "ami": adjusted_mutual_info_score(truth, pred),
        "fmi": fowlkes_mallows_score(truth, pred),
        "completeness": completeness_score(truth, pred),
        "homogeneity": homogeneity_score(truth, pred),
        "cross_layer_error_rate": float(np.nanmean(distance >= 2)),
    }


REQUESTED_METRICS = (
    "ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity", "Accuracy",
    "Precision", "Recall", "F1", "MCC", "PR-AUC",
)


def requested_metrics(truth, prediction, probability, classes, prefix):
    """Metrics with the exact historical test_final/test_refined column names.

    Precision/Recall/F1 use weighted averaging, matching utils.compute_all_metrics.
    PR-AUC uses class probabilities and macro one-vs-rest averaging. Test labels not
    represented in the training class set are retained in hard metrics and excluded
    only from probability metrics because no model probability column exists for them.
    """
    truth = np.asarray(truth, dtype=str)
    prediction = np.asarray(prediction, dtype=str)
    probability = np.asarray(probability, dtype=float)
    classes = np.asarray(classes, dtype=str)
    values = {
        "ARI": adjusted_rand_score(truth, prediction),
        "NMI": normalized_mutual_info_score(truth, prediction),
        "AMI": adjusted_mutual_info_score(truth, prediction),
        "FMI": fowlkes_mallows_score(truth, prediction),
        "Completeness": completeness_score(truth, prediction),
        "Homogeneity": homogeneity_score(truth, prediction),
        "Accuracy": accuracy_score(truth, prediction),
        "Precision": precision_score(truth, prediction, average="weighted", zero_division=0),
        "Recall": recall_score(truth, prediction, average="weighted", zero_division=0),
        "F1": f1_score(truth, prediction, average="weighted", zero_division=0),
        "MCC": matthews_corrcoef(truth, prediction),
    }
    seen = np.isin(truth, classes)
    pr_auc = np.nan
    if seen.any() and len(classes) > 1:
        binary = label_binarize(truth[seen], classes=classes)
        score_values = probability[seen]
        try:
            if len(classes) == 2:
                pr_auc = average_precision_score(binary.ravel(), score_values[:, 1])
            else:
                pr_auc = average_precision_score(binary, score_values, average="macro")
        except ValueError:
            pr_auc = np.nan
    values["PR-AUC"] = pr_auc
    return {f"{prefix}_{key}": float(value) for key, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", default="results/train")
    parser.add_argument("--lambda-dir", default="results/lambda")
    parser.add_argument("--out", default="results/qaoa")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--datasets", nargs="+", default=["Replicate1", "Replicate2", "Situ"])
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--sweeps", type=int, default=3)
    args = parser.parse_args()

    selection = pd.read_csv(Path(args.lambda_dir) / f"lambda_selection_seed{args.seed}.csv").set_index("dataset")
    items, data = {}, {}
    for dataset in args.datasets:
        items[dataset] = load_item(args.train_dir, dataset, args.seed)
        row = selection.loc[dataset]
        data[dataset] = BreastData(dataset, items[dataset], row.lam_eff, row.w2, args.k, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    groups = {}
    for dataset in args.datasets:
        groups.setdefault(data[dataset].key, []).append({"section": dataset})
    angles_by_key, angle_log = {}, {}
    for key, group in groups.items():
        lookup = {entry["section"]: entry for entry in group}
        angles, log = train_angles(
            group, lambda entry: data[entry["section"]], args.block_size, args.depth,
            args.shots, rng, angle_sections=len(group), val_sections=min(1, len(group) - 1),
        )
        angles_by_key[key] = angles
        angle_log["|".join(key[0])] = angles_to_json(angles, log)
    (out / f"qaoa_angles_seed{args.seed}.json").write_text(json.dumps(angle_log, indent=2))

    rows = []
    for dataset in args.datasets:
        output = out / dataset / f"seed{args.seed}"
        output.mkdir(parents=True, exist_ok=True)
        complete = output / "complete.json"
        if complete.exists():
            print(f"{dataset}: complete; skipped")
            existing = pd.read_csv(output / "metrics.csv")
            rows.extend(existing.to_dict("records"))
            continue
        d, item = data[dataset], items[dataset]
        blocks = partition(d.graph, args.block_size, rng)
        final, hit, hit_sizes = qaoa_descent(
            d.start, blocks, d, angles_by_key[d.key], args.sweeps, args.shots, rng
        )
        logp = smoothed_log_probabilities(d, final)
        prob_smoothed = tempered_probabilities(logp, 1.0)
        prob_qaoa = qaoa_marginals(d, final, blocks, angles_by_key[d.key])
        names = np.asarray(d.classes, dtype=str)
        truth = item["truth"].astype(str)
        labeled = item["labeled"].astype(bool)
        ranks = {label: i for i, label in enumerate(d.order)}
        row = {
            "dataset": dataset, "seed": args.seed, "k": args.k, "lam_eff": d.lam, "w2": d.w2,
            "n_cells": len(final), "n_blocks": len(blocks), "qaoa_optimum_hit_rate": hit,
            "changed_cells": int(np.sum(final != d.start)),
            "energy_classifier": energy(d.unary, d.graph, d.weights, d.lam, d.start),
            "energy_qaoa": energy(d.unary, d.graph, d.weights, d.lam, final),
        }
        for size, value in hit_sizes.items():
            row[f"hit_rate_block_size{size}"] = value
        for prefix, pred in (("classifier", names[d.start]), ("qaoa", names[final])):
            row.update({f"{prefix}_{key}": value for key, value in score(truth, pred, labeled, ranks).items()})
        for prefix, probability in (("classifier", item["probabilities"]),
                                    ("smoothed_T1", prob_smoothed), ("qaoa_measure", prob_qaoa)):
            values = probability_scores(truth[labeled], d.classes, probability[labeled])
            row.update({f"{prefix}_{key}": value for key, value in values.items()})
        row.update(requested_metrics(
            truth[labeled], names[d.start][labeled], item["probabilities"][labeled],
            d.classes, "test_final",
        ))
        row.update(requested_metrics(
            truth[labeled], names[final][labeled], prob_smoothed[labeled],
            d.classes, "test_refined",
        ))
        pd.DataFrame([row]).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame({
            "cell": item["cells"].astype(str), "Annotation": truth,
            "classifier": names[d.start], "qaoa": names[final], "labeled": labeled,
        }).to_csv(output / "predictions.csv.gz", index=False, compression="gzip")
        np.savez_compressed(
            output / "probabilities.npz", cells=np.asarray(item["cells"], dtype=str),
            classes=np.asarray(names, dtype=str),
            probability_classifier=item["probabilities"].astype(np.float32),
            log_probability_smoothed=logp, probability_qaoa=prob_qaoa,
            final=final.astype(np.int16), ordinal_order=np.asarray(d.order, dtype=str),
        )
        complete.write_text(json.dumps({"dataset": dataset, "seed": args.seed}))
        rows.append(row)
        print(f"{dataset}: classifier={row['classifier_accuracy']:.4f} qaoa={row['qaoa_accuracy']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / f"per_dataset_seed{args.seed}.csv", index=False)


if __name__ == "__main__":
    main()
