#!/usr/bin/env python3
"""Fresh Donor-shared training of the sole v11 spatial_q_hybrid model."""

import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import anndata as ad
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import Config
from donor_split import donor_relative_split
from spatiaq.hybrid.model import SpatialQuantumHybridModel, optimizer
from utils import (
    atomic_csv, atomic_h5ad, atomic_json, atomic_torch, dense_float32,
    local_neighbors, metrics, safe_name, set_seed, train_tag,
)


def resolve_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def ordered_classes(values, order):
    present = {str(x) for x in values if pd.notna(x)}
    result = [x for x in order if x in present]
    result.extend(sorted(present - set(result)))
    return result


def section_items(adata_donor, cfg):
    items = []
    for section in pd.unique(adata_donor.obs[cfg.section_key].dropna()):
        positions = np.flatnonzero(np.asarray(adata_donor.obs[cfg.section_key] == section))
        labelled_mask = adata_donor.obs.iloc[positions][cfg.label_key].notna().to_numpy()
        labelled_positions = positions[labelled_mask]
        if not len(labelled_positions):
            continue
        items.append({
            "section": str(section),
            "positions": positions,
            "labelled_positions": labelled_positions,
            "coords": np.asarray(adata_donor.obsm[cfg.spatial_key])[labelled_positions],
            "labels": adata_donor.obs.iloc[labelled_positions][cfg.label_key].astype(str).to_numpy(),
        })
    return items


def donor_tensors(adata_donor, cfg, device):
    expression = dense_float32(adata_donor.X)
    coords_all = np.asarray(adata_donor.obsm[cfg.spatial_key], dtype=np.float32)
    normalised = np.empty_like(coords_all)
    neighbour_index = np.empty((adata_donor.n_obs, cfg.k_neighbors + 1), dtype=np.int64)
    section_positions = {}
    for section in pd.unique(adata_donor.obs[cfg.section_key].dropna()):
        positions = np.flatnonzero(np.asarray(adata_donor.obs[cfg.section_key] == section))
        section_positions[str(section)] = positions
        coords = coords_all[positions]
        mean, std = coords.mean(0), coords.std(0)
        std[std < 1e-8] = 1.0
        normalised[positions] = (coords - mean) / std
        neighbour_index[positions] = positions[local_neighbors(coords, cfg.k_neighbors)]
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


def training_step(model, x, neighbours, train_index, y_train, gene_dim, class_weights, cfg):
    n = len(x)
    chunk = int(cfg.train_chunk_size)
    bounds = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
    labels = torch.full((n,), -1, dtype=torch.long, device=x.device)
    labels[train_index] = y_train
    ce_denominator = class_weights[y_train].sum().clamp_min(1e-9)

    with torch.no_grad():
        probability = torch.cat([
            F.softmax(model(x, neighbours[a:b]), dim=1) for a, b in bounds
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
                logits[labelled], chunk_labels[labelled], weight=class_weights, reduction="sum"
            ) / ce_denominator
            if labelled.any() else logits.sum() * 0.0
        )
        surrogate = (F.softmax(logits, dim=1) * spatial_gradient[start:stop]).sum()
        chunk_mask = mask[start:stop]
        if chunk_mask.any():
            reconstruction = model.reconstruct(x_masked, neighbours[start:stop])
            mgm = (reconstruction[chunk_mask] - x[start:stop, :gene_dim][chunk_mask]).square().sum() / n_masked
        else:
            mgm = logits.sum() * 0.0
        (ce + cfg.lambda_mgm * mgm + cfg.lambda_spatial * surrogate).backward()
        ce_total += float(ce.detach())
        mgm_total += float(mgm.detach())
    total = ce_total + cfg.lambda_mgm * mgm_total + cfg.lambda_spatial * float(spatial_value.detach())
    return total, ce_total, mgm_total, float(spatial_value.detach())


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def train_donor(adata_donor, items, splits, classes, cfg, device, checkpoint):
    x, neighbours, gene_dim, positions_by_section = donor_tensors(adata_donor, cfg, device)
    label_map = {label: i for i, label in enumerate(classes)}
    positions, labels = [], []
    for item in items:
        chosen = splits[item["section"]]["train"]
        positions.extend(item["labelled_positions"][chosen])
        labels.extend(item["labels"][chosen])
    train_index = torch.tensor(np.asarray(positions), dtype=torch.long, device=device)
    y_train = torch.tensor([label_map[str(x)] for x in labels], dtype=torch.long, device=device)
    counts = torch.bincount(y_train, minlength=len(classes)).float().clamp_min(1)
    weights = counts.rsqrt()
    weights /= weights.mean()

    model = SpatialQuantumHybridModel(
        x.shape[1], gene_dim, len(classes), cfg.d_model, cfg.n_heads, cfg.n_layers,
        cfg.k_neighbors + 1, cfg.spatial_layers,
    ).to(device)
    opt = optimizer(model, cfg.lr, cfg.head_lr, cfg.quantum_lr, cfg.gate_lr)
    start = 0
    if cfg.resume and checkpoint.exists():
        state = load_checkpoint(checkpoint, device)
        if state.get("classes") == classes and state.get("train_fraction") == cfg._active_fraction:
            model.load_state_dict(state["model"])
            if state.get("stage") == "trained":
                print("  restored trained checkpoint", flush=True)
                return model, x, neighbours, positions_by_section, counts, weights
            opt.load_state_dict(state["optimizer"])
            start = int(state["completed_epochs"])
            print(f"  resumed at epoch {start + 1}", flush=True)

    print("  class counts/weights: " + ", ".join(
        f"{c}={int(counts[i].item())}/{weights[i].item():.3f}" for i, c in enumerate(classes)
    ), flush=True)
    for epoch in range(start, cfg.epochs):
        model.train()
        opt.zero_grad()
        values = training_step(model, x, neighbours, train_index, y_train, gene_dim, weights, cfg)
        opt.step()
        if epoch == 0 or (epoch + 1) % cfg.log_every == 0 or epoch + 1 == cfg.epochs:
            print(
                f"  epoch={epoch + 1:03d} loss={values[0]:.4f} ce={values[1]:.4f} "
                f"mgm={values[2]:.4f} spatial={values[3]:.4f} diagnostics={model.diagnostics()}",
                flush=True,
            )
            atomic_torch({
                "stage": "training", "completed_epochs": epoch + 1,
                "classes": classes, "train_fraction": cfg._active_fraction,
                "model": model.state_dict(), "optimizer": opt.state_dict(),
            }, checkpoint)
    atomic_torch({
        "stage": "trained", "completed_epochs": cfg.epochs,
        "classes": classes, "train_fraction": cfg._active_fraction,
        "model": model.state_dict(),
    }, checkpoint)
    return model, x, neighbours, positions_by_section, counts, weights


def predict(model, x, neighbours, positions, batch_size):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            index = torch.tensor(positions[start:start + batch_size], dtype=torch.long, device=x.device)
            parts.append(F.softmax(model(x, neighbours[index]), dim=1).cpu().numpy())
    return np.concatenate(parts)


def run(cfg, max_donors=0):
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    source = Path(cfg.data_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    seed_dir = Path(cfg.output_dir) / f"seed{cfg.seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_root = seed_dir / "checkpoints"
    checkpoint_root.mkdir(exist_ok=True)
    adata = ad.read_h5ad(source)
    for key in (cfg.section_key, cfg.donor_key, cfg.label_key):
        if key not in adata.obs:
            raise KeyError(f"adata.obs lacks {key!r}")
    if cfg.spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm lacks {cfg.spatial_key!r}")
    global_classes = ordered_classes(adata.obs[cfg.label_key].dropna().astype(str), cfg.ordinal_labels)
    global_index = {label: i for i, label in enumerate(global_classes)}
    donors = list(pd.unique(adata.obs[cfg.donor_key].dropna().astype(str)))
    if max_donors:
        sizes = adata.obs[cfg.donor_key].astype(str).value_counts()
        donors = sorted(donors, key=lambda x: (sizes.get(x, 0), x))[:max_donors]
        keep = adata.obs[cfg.donor_key].astype(str).isin(donors).to_numpy()
        adata = adata[keep].copy()
        print(f"smoke subset donors={donors}, cells={adata.n_obs}")

    all_metrics = []
    schema = {}
    for train_fraction in cfg.train_fractions:
        cfg._active_fraction = float(train_fraction)
        tag = train_tag(train_fraction)
        split_key = f"v11_split_{tag}"
        position_key = f"v11_relative_position_{tag}"
        raw_key = f"v11_spatial_q_hybrid_label_{tag}"
        probability_key = f"v11_spatial_q_hybrid_probabilities_{tag}"
        split_values = np.full(adata.n_obs, "unassigned", dtype=object)
        relative_values = np.full(adata.n_obs, np.nan, dtype=np.float32)
        raw_values = np.full(adata.n_obs, None, dtype=object)
        global_probability = np.full((adata.n_obs, len(global_classes)), np.nan, dtype=np.float32)
        ratio_metrics = []
        donor_split_metadata = {}
        for donor in donors:
            donor_mask = np.asarray(adata.obs[cfg.donor_key].astype(str) == donor)
            donor_global = np.flatnonzero(donor_mask)
            adata_donor = adata[donor_mask].copy()
            items = section_items(adata_donor, cfg)
            splits, split_meta = donor_relative_split(items, 1.0 - train_fraction, cfg.test_side,
                                                       cfg.min_cells_per_layer_per_split)
            split_meta["donor_id"] = str(donor)
            donor_split_metadata[safe_name(donor)] = split_meta
            donor_labels = np.concatenate([item["labels"] for item in items])
            classes = ordered_classes(donor_labels, cfg.ordinal_labels)
            checkpoint = checkpoint_root / tag / f"donor_{safe_name(donor)}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            print(f"{tag} donor={donor} sections={len(items)} cells={adata_donor.n_obs}", flush=True)
            model, x, neighbours, section_positions, _, _ = train_donor(
                adata_donor, items, splits, classes, cfg, device, checkpoint
            )
            diagnostics = model.diagnostics()
            for item in items:
                local_positions = section_positions[item["section"]]
                probabilities = predict(model, x, neighbours, local_positions, cfg.inference_batch_size)
                labels = np.asarray(classes, dtype=object)[probabilities.argmax(1)]
                output_positions = donor_global[local_positions]
                raw_values[output_positions] = labels
                for local_class, label in enumerate(classes):
                    global_probability[output_positions, global_index[label]] = probabilities[:, local_class]
                labelled_lookup = {int(p): i for i, p in enumerate(local_positions)}
                labelled_rows = np.array([labelled_lookup[int(p)] for p in item["labelled_positions"]])
                split = splits[item["section"]]
                split_values[output_positions[labelled_rows[split["train"]]]] = "train"
                split_values[output_positions[labelled_rows[split["test"]]]] = "test"
                relative_values[output_positions[labelled_rows]] = split["relative_position"]
                test_rows = labelled_rows[split["test"]]
                truth = item["labels"][split["test"]]
                row = {
                    "seed": cfg.seed, "train_fraction": train_fraction,
                    "donor": donor, "Section": item["section"],
                    **metrics(truth, labels[test_rows]), **diagnostics,
                }
                ratio_metrics.append(row)
                all_metrics.append(row)
            del model, x, neighbours, adata_donor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            atomic_csv(pd.DataFrame(ratio_metrics), seed_dir / f"classifier_metrics_{tag}.csv")

        # Missing donor classes are explicit zero probability, not unknown probability.
        predicted = np.isfinite(global_probability).any(axis=1)
        global_probability[predicted] = np.nan_to_num(global_probability[predicted], nan=0.0)
        totals = global_probability[predicted].sum(1, keepdims=True)
        global_probability[predicted] /= np.maximum(totals, 1e-12)
        adata.obs[split_key] = pd.Categorical(split_values)
        adata.obs[position_key] = relative_values
        adata.obs[raw_key] = pd.Categorical(raw_values)
        adata.obsm[probability_key] = global_probability
        probability_columns = []
        for i, label in enumerate(global_classes):
            column = f"v11_probability_{tag}_{safe_name(label)}"
            adata.obs[column] = global_probability[:, i]
            probability_columns.append(column)
        schema[tag] = {
            "train_fraction": float(train_fraction),
            "classes": global_classes,
            "split_obs_key": split_key,
            "relative_position_obs_key": position_key,
            "classifier_label_obs_key": raw_key,
            "classifier_probability_obsm_key": probability_key,
            "classifier_probability_obs_columns": probability_columns,
            "probability_semantics": "pre-QUBO softmax probabilities from spatial_q_hybrid",
            "donor_split_metadata": donor_split_metadata,
        }
    adata.uns["QuantumReuploadST_v11"] = {
        "seed": cfg.seed, "model": "spatial_q_hybrid", "training_unit": "donor",
        "spatial_graph_unit": "Section", "schema": schema, "config": cfg.to_dict(),
    }
    atomic_csv(pd.DataFrame(all_metrics), seed_dir / "classifier_metrics.csv")
    output = seed_dir / "classifier_predictions.h5ad"
    atomic_h5ad(adata, output, cfg.h5ad_compression)
    print(f"wrote {output}")


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=defaults.data_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--train-fractions", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--max-donors", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="ignore checkpoints")
    args = parser.parse_args()
    cfg = Config(
        data_path=args.data, output_dir=args.output_dir, seed=args.seed, device=args.device,
        epochs=args.epochs, train_fractions=tuple(float(x) for x in args.train_fractions.split(",")),
        resume=not args.force,
    )
    return cfg, args.max_donors


if __name__ == "__main__":
    configuration, maximum_donors = parse_args()
    run(configuration, maximum_donors)
