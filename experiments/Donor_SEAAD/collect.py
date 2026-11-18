#!/usr/bin/env python3
"""Create the final three-seed consensus h5ad and final-method summaries."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from config import Config
from evaluation import comparison_metrics
from visualize_spatial import save_spatial_figures
from utils import atomic_csv, atomic_h5ad, safe_name


def consensus_labels(label_arrays, probabilities, classes):
    class_index = {label: i for i, label in enumerate(classes)}
    result = np.full(label_arrays[0].shape, None, dtype=object)
    for row in range(len(result)):
        labels = [str(values[row]) for values in label_arrays if pd.notna(values[row])]
        if not labels:
            continue
        counts = pd.Series(labels).value_counts()
        best_count = counts.max()
        tied = [label for label in counts.index if counts[label] == best_count]
        result[row] = max(tied, key=lambda label: probabilities[row, class_index[label]])
    return result


def layer_metrics(truth, predicted, classes, base):
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0
    )
    return [{**base, "layer": label, "support": int(support[i]),
             "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, label in enumerate(classes)]


def run(inputs, output_dir):
    runs = [ad.read_h5ad(path) for path in inputs]
    reference = runs[0]
    if any(not reference.obs_names.equals(item.obs_names) for item in runs[1:]):
        raise ValueError("seed h5ad files have different spot order")
    metadata = reference.uns["QuantumReuploadST_v11"]
    source = Path(str(metadata["config"]["data_path"]))
    adata = ad.read_h5ad(source) if source.is_file() else reference.copy()
    if adata.n_obs != reference.n_obs or not adata.obs_names.equals(reference.obs_names):
        # Smoke runs (--max-donors) predict on a subset of the source cells: keep exactly those cells, in the
        # order of the seed files.  Full runs cover every cell, so this branch is not taken there.
        adata = adata[reference.obs_names].copy()
    seeds = [int(item.uns["QuantumReuploadST_v11"]["seed"]) for item in runs]
    final_metrics, final_layers = [], []
    schema = {}
    for tag, source_schema in metadata["schema"].items():
        classes = [str(x) for x in source_schema["classes"]]
        probability_key = f"v11_spatial_q_hybrid_probabilities_{tag}"
        probabilities = np.nanmean(np.stack([
            np.asarray(item.obsm[probability_key], dtype=np.float64) for item in runs
        ]), axis=0).astype(np.float32)
        valid = np.isfinite(probabilities).any(axis=1)
        probabilities[valid] = np.nan_to_num(probabilities[valid], nan=0.0)
        probabilities[valid] /= np.maximum(probabilities[valid].sum(1, keepdims=True), 1e-12)
        raw = np.full(adata.n_obs, None, dtype=object)
        raw[valid] = np.asarray(classes, dtype=object)[probabilities[valid].argmax(1)]
        seed_labels = [item.obs[f"v11_qaoa_label_{tag}"].astype(object).to_numpy() for item in runs]
        qaoa = consensus_labels(seed_labels, probabilities, classes)

        split_key = f"v11_split_{tag}"
        split = reference.obs[split_key].astype(str).to_numpy()
        adata.obs[f"v11_consensus_split_{tag}"] = pd.Categorical(split)
        adata.obs[f"v11_consensus_spatial_q_hybrid_label_{tag}"] = pd.Categorical(raw)
        adata.obs[f"v11_consensus_qaoa_label_{tag}"] = pd.Categorical(qaoa)
        for seed, values in zip(seeds, seed_labels):
            adata.obs[f"v11_qaoa_label_seed{seed}_{tag}"] = pd.Categorical(values)
        consensus_probability_key = f"v11_consensus_spatial_q_hybrid_probabilities_{tag}"
        adata.obsm[consensus_probability_key] = probabilities
        probability_columns = []
        for i, label in enumerate(classes):
            column = f"v11_consensus_probability_{tag}_{safe_name(label)}"
            adata.obs[column] = probabilities[:, i]
            probability_columns.append(column)
        class_index = {label: i for i, label in enumerate(classes)}
        assigned = np.full(adata.n_obs, np.nan, dtype=np.float32)
        for i in np.flatnonzero(pd.notna(qaoa)):
            assigned[i] = probabilities[i, class_index[str(qaoa[i])]]
        support_key = f"v11_consensus_qaoa_label_classifier_probability_{tag}"
        adata.obs[support_key] = assigned

        test = (split == "test") & adata.obs[Config().label_key].notna().to_numpy()
        truth = adata.obs.loc[test, Config().label_key].astype(str).to_numpy()
        predicted = qaoa[test].astype(str)
        final_predicted = raw[test].astype(str)
        train_fraction = float(tag[5:]) / 100
        base = {"train_fraction": train_fraction, "n_seeds": len(seeds)}
        final_metrics.append({
            **base,
            **comparison_metrics(
                truth, final_predicted, predicted, classes, probabilities[test]
            ),
        })
        final_layers.extend(layer_metrics(truth, predicted, classes, base))
        schema[tag] = {
            "train_fraction": train_fraction, "classes": classes,
            "classifier_label_obs_key": f"v11_consensus_spatial_q_hybrid_label_{tag}",
            "qaoa_label_obs_key": f"v11_consensus_qaoa_label_{tag}",
            "classifier_probability_obsm_key": consensus_probability_key,
            "classifier_probability_obs_columns": probability_columns,
            "qaoa_label_classifier_probability_obs_key": support_key,
            "probability_semantics": (
                "Mean spatial_q_hybrid softmax probability over seeds before QUBO/QAOA. "
                "QAOA produces the final hard label, not a calibrated posterior."
            ),
            "test_metric_semantics": {
                "final": "consensus spatial_q_hybrid classifier prediction",
                "refined": "consensus hard label after QUBO/QAOA spatial refinement",
                "averaging": "macro for Precision, Recall, F1, and one-vs-rest PR-AUC",
                "final_PR-AUC": "computed from consensus classifier softmax probabilities",
                "refined_PR-AUC": "computed from one-hot refined hard predictions",
            },
            "donor_split_metadata": source_schema.get("donor_split_metadata", {}),
        }
    adata.uns["QuantumReuploadST_v11"] = {
        "stage": "three_seed_consensus", "seeds": seeds,
        "model": "spatial_q_hybrid + ordinal QUBO(k=50) + QAOA",
        "source_data_path": str(source),
        "training_unit": metadata.get("training_unit", "donor"),
        "spatial_graph_unit": metadata.get("spatial_graph_unit", "Section"),
        "config": metadata.get("config", {}),
        "schema": schema,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(final_metrics), output_dir / "final_metrics.csv")
    atomic_csv(pd.DataFrame(final_layers), output_dir / "final_per_layer.csv")
    output = output_dir / "QuantumReuploadST_v11_consensus.h5ad"
    atomic_h5ad(adata, output, "gzip")
    figure_dir = output_dir / "spatial_png"
    save_spatial_figures(adata, schema, figure_dir, Config())
    print(pd.DataFrame(final_metrics).to_string(index=False))
    print(f"wrote {output}")
    print(f"wrote spatial PNG files under {figure_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", default="results/final")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.inputs, arguments.output_dir)
