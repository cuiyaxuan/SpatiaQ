#!/usr/bin/env python3
"""Train one strict LOSO fold from three partial sections and infer one full section."""

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from config import Config
from data import (
    ORIGINAL_DIAG_KEY, PROJECT_KEY, ROLE_KEY, assign_calibration_roles,
    load_fold, load_test_for_fold, ordered_classes, select_hvg, transform_expression,
)
from evaluation import metric_set, probability_metrics, uncertainty_columns
from spatiaq.hybrid.model import SpatialQuantumHybridModel, optimizer
from utils import (
    atomic_csv, atomic_h5ad, atomic_json, atomic_torch, local_neighbors,
    safe_name, set_seed,
)


def resolve_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def tensors_for_adata(adata, gene_index, cfg, device):
    expression = transform_expression(
        adata, gene_index, cfg.expression_mode, cfg.target_sum
    )
    coords_all = np.asarray(adata.obsm[cfg.spatial_key], dtype=np.float32)[:, :2]
    normalised = np.empty_like(coords_all)
    neighbour_index = np.empty((adata.n_obs, cfg.k_neighbors + 1), dtype=np.int64)
    section_positions = {}
    section_values = adata.obs[cfg.section_key].astype(str).to_numpy()
    for section in pd.unique(section_values):
        positions = np.flatnonzero(section_values == section)
        section_positions[str(section)] = positions
        coords = coords_all[positions]
        mean, std = coords.mean(0), coords.std(0)
        std[std < 1e-8] = 1.0
        normalised[positions] = (coords - mean) / std
        local = local_neighbors(coords, min(cfg.k_neighbors, len(coords) - 1))
        if local.shape[1] < cfg.k_neighbors + 1:
            pad = np.repeat(local[:, -1:], cfg.k_neighbors + 1 - local.shape[1], axis=1)
            local = np.concatenate([local, pad], axis=1)
        neighbour_index[positions] = positions[local]
    x = torch.tensor(np.concatenate([expression, normalised], axis=1), device=device)
    neighbours = torch.tensor(neighbour_index, dtype=torch.long, device=device)
    return x, neighbours, expression.shape[1], section_positions


def spatial_loss(probabilities, neighbours):
    if neighbours.shape[1] <= 1:
        return probabilities.sum() * 0.0
    return (probabilities[:, None] - probabilities[neighbours[:, 1:]]).square().mean()


def masked_input(x, gene_dim, ratio):
    mask = torch.rand_like(x[:, :gene_dim]) < ratio
    result = x.clone()
    result[:, :gene_dim][mask] = 0.0
    return result, mask


def training_step(model, x, neighbours, fit_index, y_fit, gene_dim, weights, cfg):
    n = len(x)
    chunk = int(cfg.train_chunk_size)
    bounds = [(start, min(start + chunk, n)) for start in range(0, n, chunk)]
    labels = torch.full((n,), -1, dtype=torch.long, device=x.device)
    labels[fit_index] = y_fit
    denominator = weights[y_fit].sum().clamp_min(1e-9)
    with torch.no_grad():
        probability = torch.cat([
            F.softmax(model(x, neighbours[start:stop]), dim=1)
            for start, stop in bounds
        ])
    detached = probability.detach().requires_grad_(True)
    spatial_value = spatial_loss(detached, neighbours)
    spatial_gradient = torch.autograd.grad(spatial_value, detached)[0]
    x_masked, mask = masked_input(x, gene_dim, cfg.mask_ratio)
    n_masked = mask.sum().clamp_min(1)
    ce_total = mgm_total = 0.0
    for start, stop in bounds:
        logits = model(x, neighbours[start:stop])
        chunk_labels = labels[start:stop]
        labelled = chunk_labels >= 0
        ce = (
            F.cross_entropy(
                logits[labelled], chunk_labels[labelled], weight=weights,
                reduction="sum",
            ) / denominator
            if labelled.any() else logits.sum() * 0.0
        )
        surrogate = (F.softmax(logits, dim=1) * spatial_gradient[start:stop]).sum()
        chunk_mask = mask[start:stop]
        if chunk_mask.any():
            reconstruction = model.reconstruct(x_masked, neighbours[start:stop])
            mgm = (
                reconstruction[chunk_mask] - x[start:stop, :gene_dim][chunk_mask]
            ).square().sum() / n_masked
        else:
            mgm = logits.sum() * 0.0
        (ce + cfg.lambda_mgm * mgm + cfg.lambda_spatial * surrogate).backward()
        ce_total += float(ce.detach())
        mgm_total += float(mgm.detach())
    total = ce_total + cfg.lambda_mgm * mgm_total + cfg.lambda_spatial * float(
        spatial_value.detach()
    )
    return total, ce_total, mgm_total, float(spatial_value.detach())


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def train_model(training, classes, gene_index, cfg, device, checkpoint, fold_id_value):
    role = training.obs[ROLE_KEY].astype(str).to_numpy()
    fit_mask = (role == "fit") & training.obs[cfg.label_key].notna().to_numpy()
    class_index = {label: index for index, label in enumerate(classes)}
    fit_labels = training.obs.loc[fit_mask, cfg.label_key].astype(str).to_numpy()
    missing = sorted(set(classes) - set(fit_labels))
    if missing:
        raise ValueError(f"fit subset has no supervised examples for {missing}")
    x, neighbours, gene_dim, by_section = tensors_for_adata(
        training, gene_index, cfg, device
    )
    fit_index = torch.tensor(np.flatnonzero(fit_mask), dtype=torch.long, device=device)
    y_fit = torch.tensor(
        [class_index[label] for label in fit_labels], dtype=torch.long, device=device
    )
    counts = torch.bincount(y_fit, minlength=len(classes)).float()
    weights = counts.clamp_min(1).rsqrt()
    weights /= weights.mean()
    genes = training.var_names[gene_index].astype(str).tolist()
    model = SpatialQuantumHybridModel(
        x.shape[1], gene_dim, len(classes), cfg.d_model, cfg.n_heads, cfg.n_layers,
        cfg.k_neighbors + 1, cfg.spatial_layers,
    ).to(device)
    opt = optimizer(model, cfg.lr, cfg.head_lr, cfg.quantum_lr, cfg.gate_lr)
    start = 0
    if cfg.resume and checkpoint.exists():
        state = load_checkpoint(checkpoint, device)
        compatible = (
            state.get("classes") == classes and state.get("genes") == genes
            and state.get("fold_id") == fold_id_value
        )
        if compatible:
            model.load_state_dict(state["model"])
            if state.get("stage") == "trained":
                print("restored trained checkpoint", flush=True)
                return model, x, neighbours, by_section, genes
            opt.load_state_dict(state["optimizer"])
            start = int(state["completed_epochs"])
            print(f"resumed at epoch {start + 1}", flush=True)
    print(
        "fit counts: " + ", ".join(
            f"{label}={int(counts[index].item())}" for index, label in enumerate(classes)
        ), flush=True,
    )
    for epoch in range(start, cfg.epochs):
        model.train()
        opt.zero_grad()
        values = training_step(
            model, x, neighbours, fit_index, y_fit, gene_dim, weights, cfg
        )
        opt.step()
        if epoch == 0 or (epoch + 1) % cfg.log_every == 0 or epoch + 1 == cfg.epochs:
            print(
                f"epoch={epoch + 1:03d} loss={values[0]:.4f} ce={values[1]:.4f} "
                f"mgm={values[2]:.4f} spatial={values[3]:.4f} "
                f"diagnostics={model.diagnostics()}", flush=True,
            )
            atomic_torch({
                "stage": "training", "completed_epochs": epoch + 1,
                "classes": classes, "genes": genes, "fold_id": fold_id_value,
                "model": model.state_dict(), "optimizer": opt.state_dict(),
            }, checkpoint)
    atomic_torch({
        "stage": "trained", "completed_epochs": cfg.epochs,
        "classes": classes, "genes": genes, "fold_id": fold_id_value,
        "model": model.state_dict(),
    }, checkpoint)
    return model, x, neighbours, by_section, genes


def predict_logits(model, x, neighbours, positions, batch_size):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            index = torch.tensor(
                positions[start:start + batch_size], dtype=torch.long, device=x.device
            )
            parts.append(model(x, neighbours[index]).cpu().numpy())
    return np.concatenate(parts)


def softmax_numpy(logits, temperature=1.0):
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    scaled -= scaled.max(axis=1, keepdims=True)
    value = np.exp(scaled)
    return (value / value.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_temperature(logits, labels, classes):
    class_index = {label: index for index, label in enumerate(classes)}
    y = np.asarray([class_index[str(item)] for item in labels], dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    if len(y) == 0:
        return 1.0, {"success": False, "reason": "empty calibration set"}

    def objective(log_temperature):
        scaled = logits / np.exp(float(log_temperature))
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]))

    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    temperature = float(np.exp(result.x)) if result.success else 1.0
    return temperature, {
        "success": bool(result.success), "temperature": temperature,
        "calibration_n": int(len(y)), "calibration_nll": float(objective(np.log(temperature))),
    }


def add_prediction_fields(adata, raw, calibrated, classes):
    raw_label = np.asarray(classes, dtype=object)[raw.argmax(1)]
    calibrated_label = np.asarray(classes, dtype=object)[calibrated.argmax(1)]
    adata.obs["loso_raw_classifier_label"] = pd.Categorical(raw_label, categories=classes)
    adata.obs["loso_classifier_label"] = pd.Categorical(calibrated_label, categories=classes)
    adata.obsm["loso_raw_probabilities"] = raw
    adata.obsm["loso_calibrated_probabilities"] = calibrated
    for index, label in enumerate(classes):
        safe = safe_name(label)
        adata.obs[f"loso_raw_probability_{safe}"] = raw[:, index]
        adata.obs[f"loso_probability_{safe}"] = calibrated[:, index]
    for key, values in uncertainty_columns(calibrated).items():
        adata.obs[f"loso_{key}"] = values


def run(cfg, fold_index):
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    # Deliberately do not open the held-out slice before fitting and calibration.
    training, _, fold = load_fold(cfg, fold_index, include_test=False)
    roles = assign_calibration_roles(
        training, cfg.label_key, cfg.section_key,
        cfg.calibration_fraction, cfg.seed, fold_index,
    )
    classes = ordered_classes(training.obs[cfg.label_key], cfg.ordinal_labels)
    # HVGs use every spot in the three partial training files and no test-slice spot.
    gene_index = select_hvg(
        training, np.ones(training.n_obs, dtype=bool), cfg.n_hvg,
        cfg.expression_mode, cfg.target_sum,
    )
    fold_dir = Path(cfg.output_dir) / "folds" / fold["fold_id"] / f"seed{cfg.seed}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = fold_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint = checkpoint_dir / "model.pt"
    print(
        f"fold={fold['fold_id']} seed={cfg.seed} train_sections={fold['train_sections']} "
        f"test_section={fold['test_section']} train_spots={training.n_obs} "
        f"hvg={len(gene_index)}", flush=True,
    )
    model, train_x, train_neighbors, train_by_section, genes = train_model(
        training, classes, gene_index, cfg, device, checkpoint, fold["fold_id"]
    )
    train_positions = np.arange(training.n_obs, dtype=np.int64)
    train_logits = predict_logits(
        model, train_x, train_neighbors, train_positions, cfg.inference_batch_size
    )
    calibration_mask = (
        roles == "calibration"
    ) & training.obs[cfg.label_key].notna().to_numpy()
    temperature, temperature_info = fit_temperature(
        train_logits[calibration_mask],
        training.obs.loc[calibration_mask, cfg.label_key].astype(str).to_numpy(),
        classes,
    )
    train_raw = softmax_numpy(train_logits)
    train_calibrated = softmax_numpy(train_logits, temperature)
    add_prediction_fields(training, train_raw, train_calibrated, classes)

    # The held-out full slice and its original diag10 mask are first opened here,
    # after HVG selection, model fitting, and temperature calibration are frozen.
    test, fold = load_test_for_fold(cfg, fold, training.var_names)
    target_classes = set(
        test.obs.loc[test.obs[cfg.label_key].notna(), cfg.label_key].astype(str)
    )
    missing_target = sorted(target_classes - set(classes))
    if missing_target:
        raise ValueError(
            f"test section has classes absent from three training sections: {missing_target}"
        )
    print(f"opened held-out test section after fitting: spots={test.n_obs}", flush=True)
    test_x, test_neighbors, _, _ = tensors_for_adata(test, gene_index, cfg, device)
    test_positions = np.arange(test.n_obs, dtype=np.int64)
    test_logits = predict_logits(
        model, test_x, test_neighbors, test_positions, cfg.inference_batch_size
    )
    test_raw = softmax_numpy(test_logits)
    test_calibrated = softmax_numpy(test_logits, temperature)
    add_prediction_fields(test, test_raw, test_calibrated, classes)

    predicted = test.obs["loso_classifier_label"].astype(str).to_numpy()
    truth = test.obs[cfg.label_key].astype(object).to_numpy()
    labelled = pd.notna(truth)
    outside = labelled & ~test.obs[ORIGINAL_DIAG_KEY].to_numpy(dtype=bool)
    metric_rows, calibration_rows = [], []
    for scope, mask in (("test_full", labelled), ("test_outside_original_diag10", outside)):
        values = metric_set(
            truth[mask].astype(str), predicted[mask], test_calibrated[mask], classes
        )
        metric_rows.append({
            "seed": cfg.seed, "fold_id": fold["fold_id"], "donor": fold["donor"],
            "test_section": fold["test_section"], "scope": scope,
            "n_test": int(mask.sum()), **values,
        })
        for probability_type, probability in (
            ("raw", test_raw), ("calibrated", test_calibrated)
        ):
            values, _ = probability_metrics(
                truth[mask].astype(str), probability[mask], classes, cfg.ece_bins
            )
            calibration_rows.append({
                "seed": cfg.seed, "fold_id": fold["fold_id"],
                "donor": fold["donor"], "test_section": fold["test_section"],
                "scope": scope, "probability_type": probability_type,
                "n_test": int(mask.sum()), **values,
            })
    fold.update({
        "seed": int(cfg.seed), "classes": classes,
        "fit_class_counts": {
            label: int(((roles == "fit") &
                        (training.obs[cfg.label_key].astype(str).to_numpy() == label)).sum())
            for label in classes
        },
        "n_fit": int((roles == "fit").sum()),
        "n_calibration": int((roles == "calibration").sum()),
        "n_unlabelled_training": int((roles == "unlabeled").sum()),
        "n_hvg": int(len(genes)), "temperature": float(temperature),
        "temperature_fit": temperature_info,
        "selected_genes": genes, "config": cfg.to_dict(),
        "no_test_slice_training": True,
    })
    schema = {
        "classes": classes,
        "raw_probability_obsm_key": "loso_raw_probabilities",
        "calibrated_probability_obsm_key": "loso_calibrated_probabilities",
        "classifier_label_obs_key": "loso_classifier_label",
        "original_diag10_obs_key": ORIGINAL_DIAG_KEY,
        "role_obs_key": ROLE_KEY,
    }
    common_metadata = {
        "stage": "classifier_complete", "seed": int(cfg.seed),
        "fold": fold, "schema": schema,
        "training_statement": (
            "Model, HVGs, calibration, and supervised/unsupervised losses use only "
            "the three non-test *_diag10.h5ad files."
        ),
    }
    training.uns[PROJECT_KEY] = {**common_metadata, "artifact": "training_calibration"}
    test.uns[PROJECT_KEY] = {**common_metadata, "artifact": "full_test_section"}
    atomic_csv(pd.DataFrame(metric_rows), fold_dir / "classifier_metrics.csv")
    atomic_csv(pd.DataFrame(calibration_rows), fold_dir / "classifier_calibration_metrics.csv")
    atomic_csv(pd.DataFrame({"gene": genes}), fold_dir / "selected_genes.csv")
    atomic_json(fold, fold_dir / "fold_manifest.json")
    atomic_h5ad(training, fold_dir / "calibration_predictions.h5ad", cfg.h5ad_compression)
    atomic_h5ad(test, fold_dir / "classifier_test_predictions.h5ad", cfg.h5ad_compression)
    print(
        f"temperature={temperature:.4f} fit={(roles == 'fit').sum()} "
        f"calibration={(roles == 'calibration').sum()}", flush=True,
    )
    print(f"wrote {fold_dir / 'classifier_test_predictions.h5ad'}", flush=True)
    del model, train_x, train_neighbors, test_x, test_neighbors
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-index", type=int, required=True)
    parser.add_argument("--data-dir", default=defaults.data_dir)
    parser.add_argument("--donor-map", default=defaults.donor_map_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--n-hvg", type=int, default=defaults.n_hvg)
    parser.add_argument("--calibration-fraction", type=float, default=defaults.calibration_fraction)
    parser.add_argument(
        "--expression-mode", choices=("log1p_cpm", "as_is"),
        default=defaults.expression_mode,
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = Config(
        data_dir=args.data_dir, donor_map_path=args.donor_map,
        output_dir=args.output_dir, seed=args.seed, device=args.device,
        epochs=args.epochs, n_hvg=args.n_hvg,
        calibration_fraction=args.calibration_fraction,
        expression_mode=args.expression_mode, resume=not args.force,
    )
    return cfg, args.fold_index


if __name__ == "__main__":
    configuration, selected_fold = parse_args()
    run(configuration, selected_fold)
