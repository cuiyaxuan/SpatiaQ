#!/usr/bin/env python3
"""Train on one PRAD subset and test on PRAD full data minus that subset."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    completeness_score,
    confusion_matrix,
    f1_score,
    fowlkes_mallows_score,
    homogeneity_score,
    log_loss,
    matthews_corrcoef,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize

from config import ExperimentConfig
from data_pairing import align_vars, overlap_mask, spatial_coordinates
from main import (
    atomic_json_dump,
    atomic_torch_save,
    build_model,
    load_torch_checkpoint,
    predict_full_section,
    quantum_diagnostics,
    resolve_device,
    set_seed,
    train_model,
)
from spatiaq.utils import refine_label_knn


PIPELINE_VERSION = 3


def file_fingerprint(path):
    stat = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def signature_for(train_path, full_path, cfg, overlap_mode, cell_id_key, coord_decimals):
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "train": file_fingerprint(train_path),
        "full": file_fingerprint(full_path),
        "config": cfg.to_dict(),
        "overlap_mode": overlap_mode,
        "cell_id_key": cell_id_key,
        "coord_decimals": coord_decimals,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def probability_metrics(y_true, probabilities, classes):
    y_true = np.asarray(y_true, dtype=str)
    classes = np.asarray(classes, dtype=str)
    seen = np.isin(y_true, classes)
    result = {"n_test_seen_labels": int(seen.sum()), "n_test_unseen_labels": int((~seen).sum())}
    if not seen.any():
        return result
    truth, prob = y_true[seen], np.asarray(probabilities)[seen]
    result["log_loss_seen"] = float(log_loss(truth, prob, labels=classes))
    if len(classes) > 1:
        binary = label_binarize(truth, classes=classes)
        if len(classes) == 2:
            binary = binary.ravel()
            score = prob[:, 1]
        else:
            score = prob
        try:
            result["pr_auc_macro_seen"] = float(average_precision_score(binary, score, average="macro"))
        except ValueError:
            result["pr_auc_macro_seen"] = np.nan
        try:
            result["roc_auc_macro_ovr_seen"] = float(
                roc_auc_score(binary, score, average="macro", multi_class="ovr")
            )
        except ValueError:
            result["roc_auc_macro_ovr_seen"] = np.nan
    return result


def hard_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=str), np.asarray(y_pred, dtype=str)
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "F1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Cohen_Kappa": float(cohen_kappa_score(y_true, y_pred)),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "AMI": float(adjusted_mutual_info_score(y_true, y_pred)),
        "FMI": float(fowlkes_mallows_score(y_true, y_pred)),
        "Completeness": float(completeness_score(y_true, y_pred)),
        "Homogeneity": float(homogeneity_score(y_true, y_pred)),
    }


def save_method_tables(out, training_subset, label_key, seed, method, truth, pred, labels):
    metrics = hard_metrics(truth, pred)
    report = classification_report(truth, pred, labels=labels, output_dict=True, zero_division=0)
    rows = []
    for label in labels:
        values = report.get(str(label), {})
        rows.append({
            "training_subset": training_subset, "label_key": label_key,
            "seed": seed, "method": method, "label": label, **values,
        })
    pd.DataFrame(rows).to_csv(out / f"per_class_{method}.csv", index=False)
    matrix = confusion_matrix(truth, pred, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("truth").to_csv(
        out / f"confusion_matrix_{method}.csv"
    )
    return metrics


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(min(args.cpus, os.cpu_count() or args.cpus))
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    complete_path = out / "complete.json"
    required_complete_artifacts = (
        out / "metrics.csv", out / "per_class_raw.csv",
        out / "per_class_knn_refined.csv", out / "confusion_matrix_raw.csv",
        out / "confusion_matrix_knn_refined.csv", out / "test_predictions.csv.gz",
        out / "run_metadata.json", out / "model.pt",
    )

    cfg = ExperimentConfig(
        adata_path=str(args.train), output_dir=str(out), label_key=args.label_key,
        spatial_key=args.spatial_key, seed=args.seed, device=str(device), epochs=args.epochs,
        classifier_head=args.head, use_quantum_walk=True, walk_type="quantum_inspired",
        k_neighbors=args.k_neighbors, refine_k=args.refine_k,
        refine_threshold=args.refine_threshold, train_chunk_size=args.train_chunk_size,
        spatial_layers=args.spatial_layers, spatial_entanglement=args.spatial_entanglement,
        save_h5ad=False, resume=not args.force_retrain,
    )
    signature = signature_for(
        args.train, args.full, cfg, args.overlap_mode, args.cell_id_key,
        args.coord_decimals,
    )
    if complete_path.exists() and not args.force_retrain:
        with open(complete_path) as handle:
            marker = json.load(handle)
        if marker.get("signature") == signature and all(
            path.exists() for path in required_complete_artifacts
        ):
            print(f"Complete matching result already exists in {out}; skipping")
            return

    print(f"Loading train={args.train}")
    train_subset = sc.read_h5ad(args.train)
    print(f"Loading full={args.full}")
    full = sc.read_h5ad(args.full)
    for name, adata in (("training subset", train_subset), ("full", full)):
        if args.label_key not in adata.obs:
            raise KeyError(f"{name}.obs does not contain {args.label_key!r}")
        spatial_coordinates(adata, args.spatial_key)

    train_labeled = np.asarray(train_subset.obs[args.label_key].notna())
    if train_labeled.sum() < 2:
        raise ValueError("training subset contains fewer than two labeled cells")
    # A *_full training source may retain every PRAD row while exposing labels
    # only for the selected ROI.  Only labeled rows actually enter training, so
    # only those rows may be removed from the independent full-data test set.
    train = train_subset[train_labeled].copy()
    remove_mask, overlap = overlap_mask(
        train, full, args.overlap_mode, args.cell_id_key,
        args.spatial_key, args.coord_decimals,
    )
    test = full[~remove_mask].copy()
    train, test, var_alignment = align_vars(train, test)

    test_labeled = np.asarray(test.obs[args.label_key].notna())
    if test_labeled.sum() == 0:
        raise ValueError("full minus training subset contains no labeled test cells")
    train_labels = train.obs[args.label_key].astype(str).to_numpy()
    classes = sorted(pd.unique(train_labels), key=str)
    if len(classes) < 2:
        raise ValueError(
            f"training subset must contain at least two {args.label_key!r} classes"
        )
    label_map = {label: index for index, label in enumerate(classes)}
    inverse_map = {index: label for label, index in label_map.items()}

    context = {
        "pipeline_version": PIPELINE_VERSION,
        "signature": signature,
        "training_subset": args.training_subset,
        "label_key": args.label_key,
        "label_map": label_map,
        "gene_dim": int(train.n_vars),
    }
    checkpoint_path = out / "model.pt"
    encoder = classifier = coord_mean = coord_std = None
    if checkpoint_path.exists() and not args.force_retrain:
        try:
            checkpoint = load_torch_checkpoint(checkpoint_path, device)
            if checkpoint.get("stage") == "trained" and all(checkpoint.get(k) == v for k, v in context.items()):
                encoder, classifier = build_model(
                    train.n_vars + 2, train.n_vars, len(classes), cfg, device
                )
                encoder.load_state_dict(checkpoint["encoder"])
                classifier.load_state_dict(checkpoint["classifier"])
                coord_mean = checkpoint["coord_mean"].to(device)
                coord_std = checkpoint["coord_std"].to(device)
                print("Restored trained checkpoint")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"Checkpoint cannot be restored ({exc}); retraining")
            encoder = None

    if encoder is None:
        encoder, classifier, coord_mean, coord_std = train_model(
            train, np.arange(train.n_obs), train_labels, label_map, cfg, device,
            checkpoint_path=None if args.force_retrain else checkpoint_path,
            checkpoint_context=context,
        )
        atomic_torch_save({
            **context, "stage": "trained", "encoder": encoder.state_dict(),
            "classifier": classifier.state_dict(), "coord_mean": coord_mean.detach().cpu(),
            "coord_std": coord_std.detach().cpu(), "config": cfg.to_dict(),
        }, checkpoint_path)

    pred_indices, probabilities = predict_full_section(
        test, encoder, classifier, coord_mean, coord_std, cfg, device
    )
    raw_pred = np.asarray([inverse_map[int(i)] for i in pred_indices], dtype=str)
    test.obs["prediction_raw"] = raw_pred
    test.obs["prediction_knn_refined"] = refine_label_knn(
        test, args.refine_k, "prediction_raw", args.refine_threshold,
        spatial_key=args.spatial_key,
    )

    truth = test.obs.loc[test_labeled, args.label_key].astype(str).to_numpy()
    raw_eval = test.obs.loc[test_labeled, "prediction_raw"].astype(str).to_numpy()
    refined_eval = test.obs.loc[test_labeled, "prediction_knn_refined"].astype(str).to_numpy()
    eval_probabilities = probabilities[test_labeled]
    eval_labels = sorted(set(truth) | set(raw_eval) | set(refined_eval), key=str)

    raw_metrics = save_method_tables(
        out, args.training_subset, args.label_key, args.seed,
        "raw", truth, raw_eval, eval_labels,
    )
    raw_metrics.update(probability_metrics(truth, eval_probabilities, classes))
    refined_metrics = save_method_tables(
        out, args.training_subset, args.label_key, args.seed,
        "knn_refined", truth, refined_eval, eval_labels,
    )
    diagnostics = quantum_diagnostics(encoder, classifier)
    metric_rows = []
    for method, values in (("raw", raw_metrics), ("knn_refined", refined_metrics)):
        metric_rows.append({
            "training_subset": args.training_subset, "label_key": args.label_key,
            "seed": args.seed, "method": method,
            "n_train": int(train.n_obs), "n_test": int(test_labeled.sum()), **values,
        })
    pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)

    predictions = test.obs[[args.label_key, "prediction_raw", "prediction_knn_refined"]].copy()
    predictions.insert(0, "cell_id", test.obs_names.astype(str))
    for index, label in enumerate(classes):
        predictions[f"probability_{label}"] = probabilities[:, index]
    predictions.to_csv(out / "test_predictions.csv.gz", index=False, compression="gzip")

    metadata = {
        "pipeline_version": PIPELINE_VERSION, "signature": signature,
        "training_subset": args.training_subset, "seed": args.seed,
        "device": str(device),
        "train_path": str(Path(args.train).resolve()),
        "full_path": str(Path(args.full).resolve()),
        "label_key": args.label_key, "spatial_key": args.spatial_key,
        "n_train_source_total": int(train_subset.n_obs),
        "n_train_labeled": int(train.n_obs),
        "n_train_source_unlabeled": int(train_subset.n_obs - train.n_obs),
        "n_test_total": int(test.n_obs), "n_test_labeled": int(test_labeled.sum()),
        "classes_train": classes, "classes_test": sorted(set(truth), key=str),
        "unseen_test_classes": sorted(set(truth) - set(classes), key=str),
        "var_alignment": var_alignment, "n_vars": int(train.n_vars),
        "overlap": overlap, "quantum_diagnostics": diagnostics, "config": cfg.to_dict(),
    }
    atomic_json_dump(metadata, out / "run_metadata.json")
    atomic_json_dump({
        "signature": signature, "training_subset": args.training_subset,
        "label_key": args.label_key, "seed": args.seed,
    }, complete_path)
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print(f"Done: {out}")

    del train_subset, full, train, test, encoder, classifier, probabilities
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--full", required=True)
    parser.add_argument("--training-subset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--label-key", choices=("celltypes", "cellsubtypes", "region_annotation"),
        default="celltypes",
    )
    parser.add_argument("--spatial-key", default="spatial")
    parser.add_argument("--cell-id-key", default=None)
    parser.add_argument("--overlap-mode", choices=("auto", "obs_names", "spatial"), default="auto")
    parser.add_argument("--coord-decimals", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--head", default="spatial_q_hybrid", choices=("spatial_q_hybrid",))
    parser.add_argument("--k-neighbors", type=int, default=8)
    parser.add_argument("--spatial-layers", type=int, default=3)
    parser.add_argument("--spatial-entanglement", choices=("star", "random", "none"), default="star")
    parser.add_argument("--train-chunk-size", type=int, default=4096)
    parser.add_argument("--refine-k", type=int, default=50)
    parser.add_argument("--refine-threshold", type=float, default=0.6)
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args(argv)
    if args.coord_decimals < 0 or args.epochs < 1 or args.k_neighbors < 1:
        parser.error("coord decimals must be >=0; epochs and k-neighbors must be >=1")
    return args


if __name__ == "__main__":
    run(parse_args())
