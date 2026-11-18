import argparse
import gc
import hashlib
import json
import os
import random
from pathlib import Path

# Set these before importing numerical libraries.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "64")

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F

from config import ExperimentConfig
from spatiaq.engine import mask_genes, spatial_consistency_loss
from spatiaq.models import MultiClassHead, SpatialTransformer, build_param_groups
from spatiaq.soft_evaluation import evaluate_ratio_soft_labels
from spatiaq.spatial_split import layer_aware_axis_split
from spatiaq.utils import compute_all_metrics, get_spatial_neighbors, refine_label_knn, to_dense_float32


PIPELINE_VERSION = 3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fraction_tag(fraction):
    return f"test{int(round(100 * fraction)):02d}"


def safe_name(value):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(value))


def resolve_device(value):
    requested = str(value).lower()
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {value!r} was requested, but CUDA is unavailable. "
                "Check the PyTorch CUDA build and GPU allocation."
            )
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {index} is unavailable; "
                f"detected {torch.cuda.device_count()} CUDA device(s)."
            )
        return torch.device(f"cuda:{index}")
    if device.type != "cpu":
        raise ValueError("--device must be auto, cpu, cuda, or cuda:<index>")
    return device


def resolve_adata_path(value):
    """Resolve either an h5ad file or a directory containing one h5ad file."""
    path = Path(value).expanduser()
    if path.is_file():
        if path.suffix.lower() != ".h5ad":
            raise ValueError(f"Input file is not an .h5ad file: {path}")
        return path
    if not path.exists():
        raise FileNotFoundError(f"AnnData path does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"AnnData path is neither a file nor directory: {path}")

    candidates = sorted(path.glob("*.h5ad"))
    if not candidates:
        candidates = sorted(path.rglob("*.h5ad"))
    if len(candidates) != 1:
        preview = ", ".join(str(item) for item in candidates[:5]) or "none"
        raise ValueError(
            f"Expected exactly one .h5ad below {path}, found {len(candidates)} "
            f"(first matches: {preview}). Pass --adata with the exact file path."
        )
    return candidates[0]


def experiment_signature(cfg, adata_path):
    """Fingerprint settings that affect splits, learned weights, or predictions."""
    ignored = {
        "adata_path", "output_dir", "test_fractions", "log_every",
        "save_h5ad", "h5ad_compression", "save_checkpoints", "resume", "device",
        "donor_key", "calibration_n_bins", "ordinal_labels",
    }
    # v4 additions that do not change the learned model of v3 configurations are
    # excluded so v3 results/checkpoints stay reusable (see README_v4.md).
    ignored |= {"train_chunk_size"}
    if not str(cfg.classifier_head).startswith("concat"):
        ignored |= {"concat_classical_dim", "concat_hidden_dim"}
    if not str(cfg.classifier_head).startswith("spatial_"):
        ignored |= {"spatial_layers", "spatial_entanglement"}
    settings = {k: v for k, v in cfg.to_dict().items() if k not in ignored}
    stat = adata_path.stat()
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "settings": settings,
        "input": {
            "path": str(adata_path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json_dump(value, path):
    def json_ready(item):
        if isinstance(item, dict):
            return {str(k): json_ready(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [json_ready(v) for v in item]
        if isinstance(item, np.generic):
            return item.item()
        return item

    temp_path = path.with_name(path.name + ".tmp")
    with open(temp_path, "w") as handle:
        json.dump(json_ready(value), handle, indent=2, allow_nan=True)
    temp_path.replace(path)


def atomic_to_csv(frame, path, **kwargs):
    temp_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temp_path, **kwargs)
    temp_path.replace(path)


def atomic_torch_save(value, path):
    temp_path = path.with_name(path.name + ".tmp")
    torch.save(value, temp_path)
    temp_path.replace(path)


def write_soft_metric_summaries(output_dir, metric_frames, layer_frames):
    combined_soft = (
        pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    )
    combined_layers = (
        pd.concat(layer_frames, ignore_index=True) if layer_frames else pd.DataFrame()
    )
    atomic_to_csv(
        combined_soft, output_dir / "all_ratios_soft_metrics.csv", index=False
    )
    global_soft = (
        combined_soft[combined_soft["scope_type"] == "global"]
        if "scope_type" in combined_soft else pd.DataFrame()
    )
    atomic_to_csv(
        global_soft, output_dir / "all_ratios_global_soft_metrics.csv", index=False
    )
    atomic_to_csv(
        combined_layers,
        output_dir / "all_ratios_soft_metrics_per_layer.csv",
        index=False,
    )


def load_torch_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        return torch.load(path, map_location=device)


def artifact_paths(experiment_dir, section):
    prefix = safe_name(section)
    return {
        "counts": experiment_dir / f"{prefix}_split_counts.csv",
        "cells": experiment_dir / f"{prefix}_cell_results.csv",
        "soft_labels": experiment_dir / f"{prefix}_soft_labels.csv",
        "metadata": experiment_dir / f"{prefix}_split_metadata.json",
        "metrics": experiment_dir / f"{prefix}_metrics.json",
        "checkpoint": experiment_dir / f"{prefix}_model.pt",
        "complete": experiment_dir / f"{prefix}_complete.json",
    }


def probability_column_names(tag, labels):
    columns = [f"Layer_probability_{tag}_{safe_name(label)}" for label in labels]
    if len(columns) != len(set(columns)):
        raise ValueError(
            "Layer names become ambiguous after CSV-safe normalization; "
            "rename the colliding labels before running."
        )
    return columns


def pack_predictions_into_adata(adata, cfg):
    """Add one canonical soft-label matrix and metadata block per ratio."""
    classes = sorted(pd.unique(adata.obs[cfg.label_key].dropna()), key=str)
    prediction_metadata = {}
    for fraction in cfg.test_fractions:
        tag = fraction_tag(fraction)
        probability_keys = probability_column_names(tag, classes)
        matrix = np.full((adata.n_obs, len(classes)), np.nan, dtype=np.float32)
        for class_index, key in enumerate(probability_keys):
            if key in adata.obs:
                matrix[:, class_index] = pd.to_numeric(
                    adata.obs[key], errors="coerce"
                ).to_numpy(dtype=np.float32)

        predicted_rows = np.isfinite(matrix).any(axis=1)
        if predicted_rows.any():
            values = np.nan_to_num(matrix[predicted_rows], nan=0.0)
            totals = values.sum(axis=1, keepdims=True)
            valid = totals[:, 0] > 0
            values[valid] /= totals[valid]
            values[~valid] = np.nan
            matrix[predicted_rows] = values

        obsm_key = f"Layer_probabilities_{tag}"
        adata.obsm[obsm_key] = matrix
        prediction_metadata[tag] = {
            "train_fraction": float(round(1.0 - fraction, 10)),
            "test_fraction": float(round(fraction, 10)),
            "classes": [str(label) for label in classes],
            "probability_obsm_key": obsm_key,
            "probability_obs_columns": probability_keys,
            "hard_label_final_obs_key": f"Layer_prediction_{tag}_final",
            "hard_label_refined_obs_key": f"Layer_prediction_{tag}_refined",
            "split_obs_key": f"Layer_split_{tag}",
        }
    adata.uns["layer_prediction_schema"] = prediction_metadata


def get_coord_stats(adata_train, spatial_key, device):
    coords = np.asarray(adata_train.obsm[spatial_key], dtype=np.float32)
    mean = torch.tensor(coords.mean(axis=0), dtype=torch.float32, device=device)
    std = torch.tensor(coords.std(axis=0), dtype=torch.float32, device=device)
    return mean, torch.where(std < 1e-8, torch.ones_like(std), std)


def prep_tensor(adata_subset, spatial_key, coord_mean, coord_std, device, expr_transform="none"):
    expr = torch.tensor(to_dense_float32(adata_subset.X), dtype=torch.float32, device=device)
    if expr_transform == "log1p":
        expr = torch.log1p(expr.clamp_min(0.0))
    elif expr_transform != "none":
        raise ValueError("expr_transform must be 'none' or 'log1p'")
    coords = torch.tensor(
        np.asarray(adata_subset.obsm[spatial_key], dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    return torch.cat([expr, (coords - coord_mean) / coord_std], dim=1), expr.shape[1]


def gate_value(module, method_name):
    method = getattr(module, method_name, None)
    return method() if method else np.nan


def build_model(input_dim, gene_dim, n_classes, cfg, device):
    encoder = SpatialTransformer(
        input_dim, gene_dim, cfg.d_model, cfg.n_heads, cfg.n_layers,
        cfg.dropout, cfg.use_quantum_walk, cfg.quantum_steps, cfg.quantum_time,
        cfg.quantum_alpha, walk_type=cfg.walk_type,
        expose_tokens=str(cfg.classifier_head).startswith("spatial_"),
    ).to(device)
    classifier = MultiClassHead(
        cfg.d_model, n_classes, cfg.classifier_head, cfg.n_qubits,
        cfg.pqc_layers, cfg.pqc_entanglement, cfg.pqc_alpha, cfg.dropout,
        pqc_observables=cfg.pqc_observables,
        pqc_theta_init=cfg.pqc_theta_init,
        train_shots=cfg.train_shots,
        noise_p2q=cfg.noise_p2q,
        noise_readout=cfg.noise_readout,
        eval_shots=cfg.eval_shots,
        fourier_features=cfg.fourier_features,
        seed=cfg.seed,
        concat_classical_dim=cfg.concat_classical_dim,
        concat_hidden_dim=cfg.concat_hidden_dim,
        spatial_cells=cfg.k_neighbors + 1,
        spatial_layers=cfg.spatial_layers,
        spatial_entanglement=cfg.spatial_entanglement,
    ).to(device)
    return encoder, classifier


def build_optimizer(encoder, classifier, cfg):
    groups = build_param_groups(
        encoder, classifier, cfg.lr, cfg.head_lr, cfg.quantum_lr, cfg.gate_lr,
        cfg.weight_decay, single_lr=cfg.single_lr,
    )
    return torch.optim.Adam(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


def quantum_diagnostics(encoder, classifier):
    stats = {
        "walk_gate": gate_value(encoder, "quantum_gate_value"),
        "pqc_gate": gate_value(classifier, "pqc_gate_value"),
    }
    stats.update(classifier.quantum_stats())
    return stats


def format_diagnostics(stats):
    parts = [f"walk_gate={stats.get('walk_gate', np.nan):.3f}",
             f"pqc_gate={stats.get('pqc_gate', np.nan):.3f}"]
    if "theta_abs_max" in stats:
        parts.append(f"theta_max={stats['theta_abs_max']:.3f}")
    if "theta_delta_max" in stats:
        parts.append(f"theta_moved={stats['theta_delta_max']:.3f}")
    return " ".join(parts)


def full_batch_training_step(encoder, classifier, x_graph, neighbors, train_index, y_train,
                             gene_dim, cfg, mask_override=None):
    """Original v3 update: one forward over every graph cell.  Calls backward()."""
    z = encoder(x_graph, neighbors)
    logits = classifier(z)
    loss_ce = F.cross_entropy(logits[train_index], y_train)

    if mask_override is None:
        x_masked, mask = mask_genes(x_graph, gene_dim, cfg.mask_ratio)
    else:
        x_masked, mask = mask_override
    reconstruction = encoder.decode_gene(encoder(x_masked, neighbors))
    loss_mgm = (
        F.mse_loss(reconstruction[mask], x_graph[:, :gene_dim][mask])
        if mask.any().item()
        else logits.sum() * 0.0
    )
    loss_spatial = spatial_consistency_loss(F.softmax(logits, dim=1), neighbors)
    loss = loss_ce + cfg.lambda_mgm * loss_mgm + cfg.lambda_spatial * loss_spatial
    loss.backward()
    return loss.item(), loss_ce.item(), loss_mgm.item(), loss_spatial.item()


def _fork_devices(device):
    if device.type == "cuda":
        return [device.index if device.index is not None else torch.cuda.current_device()]
    return []


def chunked_training_step(encoder, classifier, x_graph, neighbors, train_index, y_train,
                          gene_dim, cfg, chunk_size, mask_override=None):
    """Same gradient as ``full_batch_training_step`` with bounded memory.

    Every cell's logits depend only on its own neighbourhood tokens, so the
    cross-entropy and reconstruction losses split exactly over chunks of centre
    cells.  The spatial-consistency loss couples a cell with its neighbours'
    probabilities; its exact gradient is obtained by
      1. computing all probabilities P without autograd,
      2. G = dL_spatial/dP on the detached P (cheap: N x C),
      3. back-propagating sum(P_chunk * G_chunk) through each chunk.
    Random noise inside the quantum head is reproduced between passes 1 and 3
    with a per-chunk forked RNG.  Calls backward() once per chunk.
    """
    device = x_graph.device
    n_cells = x_graph.shape[0]
    bounds = [(start, min(start + chunk_size, n_cells)) for start in range(0, n_cells, chunk_size)]
    devices = _fork_devices(device)
    base_seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())

    def logits_for(index, start, stop):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(base_seed + index)
            return classifier(encoder(x_graph, neighbors[start:stop]))

    with torch.no_grad():
        probabilities = torch.cat(
            [F.softmax(logits_for(i, a, b), dim=1) for i, (a, b) in enumerate(bounds)], dim=0
        )
    detached = probabilities.detach().requires_grad_(True)
    with torch.enable_grad():
        spatial_value = spatial_consistency_loss(detached, neighbors)
        spatial_grad = torch.autograd.grad(spatial_value, detached, allow_unused=True)[0]
    if spatial_grad is None:
        spatial_grad = torch.zeros_like(probabilities)

    if mask_override is None:
        x_masked, mask = mask_genes(x_graph, gene_dim, cfg.mask_ratio)
    else:
        x_masked, mask = mask_override
    n_masked = int(mask.sum().item())
    labels = torch.full((n_cells,), -1, dtype=torch.long, device=device)
    labels[train_index] = y_train
    n_train = int(train_index.numel())

    ce_total = 0.0
    mgm_total = 0.0
    for i, (start, stop) in enumerate(bounds):
        logits = logits_for(i, start, stop)
        chunk_labels = labels[start:stop]
        labelled = chunk_labels >= 0
        loss_ce = (
            F.cross_entropy(logits[labelled], chunk_labels[labelled], reduction="sum") / n_train
            if labelled.any().item() else logits.sum() * 0.0
        )
        spatial_surrogate = (F.softmax(logits, dim=1) * spatial_grad[start:stop]).sum()
        chunk_mask = mask[start:stop]
        if n_masked and chunk_mask.any().item():
            reconstruction = encoder.decode_gene(encoder(x_masked, neighbors[start:stop]))
            loss_mgm = (reconstruction[chunk_mask] - x_graph[start:stop, :gene_dim][chunk_mask]).pow(2).sum() / n_masked
        else:
            loss_mgm = logits.sum() * 0.0
        (loss_ce + cfg.lambda_mgm * loss_mgm + cfg.lambda_spatial * spatial_surrogate).backward()
        ce_total += loss_ce.item()
        mgm_total += loss_mgm.item()
    spatial_total = float(spatial_value.item())
    loss_total = ce_total + cfg.lambda_mgm * mgm_total + cfg.lambda_spatial * spatial_total
    return loss_total, ce_total, mgm_total, spatial_total


def noise_configured(cfg):
    return bool(cfg.train_shots or cfg.noise_p2q or cfg.noise_readout)


def train_model(
    adata_graph, train_positions, y_labels, label_map, cfg, device,
    checkpoint_path=None, checkpoint_context=None,
):
    """Train on the labeled training cells of one Section.

    ``adata_graph`` holds every cell whose expression and coordinates the model
    may see (the whole Section when ``cfg.transductive_graph`` is on, otherwise
    only the training cells).  Labels are used only at ``train_positions``.
    """
    train_positions = np.asarray(train_positions, dtype=int)
    coord_mean, coord_std = get_coord_stats(
        adata_graph[train_positions], cfg.spatial_key, device
    )
    x_graph, gene_dim = prep_tensor(
        adata_graph, cfg.spatial_key, coord_mean, coord_std, device, cfg.expr_transform
    )
    train_index = torch.tensor(train_positions, dtype=torch.long, device=device)
    y_train = torch.tensor(
        pd.Series(y_labels).map(label_map).to_numpy(),
        dtype=torch.long,
        device=device,
    )
    neighbors = get_spatial_neighbors(
        adata_graph, k=cfg.k_neighbors, device=device, spatial_key=cfg.spatial_key
    )

    encoder, classifier = build_model(
        x_graph.shape[1], gene_dim, len(label_map), cfg, device
    )
    optimizer = build_optimizer(encoder, classifier, cfg)

    start_epoch = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            progress = load_torch_checkpoint(checkpoint_path, device)
            context_matches = all(
                progress.get(key) == value
                for key, value in (checkpoint_context or {}).items()
            )
            if progress.get("stage") == "training" and context_matches:
                encoder.load_state_dict(progress["encoder"])
                classifier.load_state_dict(progress["classifier"])
                optimizer.load_state_dict(progress["optimizer"])
                start_epoch = int(progress["completed_epochs"])
                if "torch_rng_state" in progress:
                    torch.set_rng_state(progress["torch_rng_state"].cpu())
                if torch.cuda.is_available() and "cuda_rng_state" in progress:
                    torch.cuda.set_rng_state_all(
                        [state.cpu() for state in progress["cuda_rng_state"]]
                    )
                print(
                    f"resuming interrupted training at epoch "
                    f"{start_epoch + 1}/{cfg.epochs}"
                )
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"Cannot restore training progress: {exc}; restarting training")

    noise_start = cfg.effective_noise_start
    chunk_size = int(cfg.train_chunk_size or 0)
    use_chunks = chunk_size > 0 and x_graph.shape[0] > chunk_size
    if use_chunks:
        print(f"chunked training: {x_graph.shape[0]} graph cells in chunks of {chunk_size}")
    for epoch in range(start_epoch, cfg.epochs):
        encoder.train()
        classifier.train()
        classifier.set_noise_active(epoch >= noise_start)
        optimizer.zero_grad()
        if use_chunks:
            loss, loss_ce, loss_mgm, loss_spatial = chunked_training_step(
                encoder, classifier, x_graph, neighbors, train_index, y_train,
                gene_dim, cfg, chunk_size,
            )
        else:
            loss, loss_ce, loss_mgm, loss_spatial = full_batch_training_step(
                encoder, classifier, x_graph, neighbors, train_index, y_train, gene_dim, cfg,
            )
        optimizer.step()

        if epoch == 0 or (epoch + 1) % cfg.log_every == 0:
            print(
                f"epoch={epoch + 1:03d} loss={loss:.4f} "
                f"ce={loss_ce:.4f} mgm={loss_mgm:.4f} "
                f"spatial={loss_spatial:.4f} "
                f"noise={'on' if noise_configured(cfg) and epoch >= noise_start else 'off'} "
                + format_diagnostics(quantum_diagnostics(encoder, classifier))
            )
            if checkpoint_path is not None:
                progress = {
                    **(checkpoint_context or {}),
                    "stage": "training",
                    "completed_epochs": epoch + 1,
                    "encoder": encoder.state_dict(),
                    "classifier": classifier.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "coord_mean": coord_mean.detach().cpu(),
                    "coord_std": coord_std.detach().cpu(),
                    "torch_rng_state": torch.get_rng_state(),
                }
                if torch.cuda.is_available():
                    progress["cuda_rng_state"] = torch.cuda.get_rng_state_all()
                atomic_torch_save(progress, checkpoint_path)
    classifier.set_noise_active(False)
    return encoder, classifier, coord_mean, coord_std


def predict_full_section(adata_sec, encoder, classifier, coord_mean, coord_std, cfg, device):
    x_all, _ = prep_tensor(
        adata_sec, cfg.spatial_key, coord_mean, coord_std, device, cfg.expr_transform
    )
    neighbors = get_spatial_neighbors(
        adata_sec, k=cfg.k_neighbors, device=device, spatial_key=cfg.spatial_key
    )
    pred_parts, prob_parts = [], []
    encoder.eval()
    classifier.eval()
    with torch.no_grad():
        for start in range(0, adata_sec.n_obs, cfg.inference_batch_size):
            stop = min(start + cfg.inference_batch_size, adata_sec.n_obs)
            logits = classifier(encoder(x_all, neighbors[start:stop]))
            probabilities = F.softmax(logits, dim=1)
            pred_parts.append(probabilities.argmax(dim=1).cpu().numpy())
            prob_parts.append(probabilities.cpu().numpy())
    return np.concatenate(pred_parts), np.concatenate(prob_parts)


def save_split_plot(adata_sec, split_key, final_key, refined_key, output_dir, section, cfg):
    try:
        sc.settings.figdir = str(output_dir)
        sc.pl.spatial(
            adata_sec,
            color=[cfg.label_key, split_key, final_key, refined_key],
            spot_size=150,
            ncols=4,
            save=f"_{safe_name(section)}_{output_dir.name}_full_prediction.png",
            show=False,
        )
    except Exception as exc:
        print(f"Plotting failed for {section}: {exc}")


def copy_section_outputs(adata, section_positions, cell_results, output_keys):
    """Copy restored or newly computed section outputs into the shared AnnData."""
    if len(cell_results) != len(section_positions):
        raise ValueError("Saved cell results do not match the current Section size")
    for key in output_keys:
        if key not in cell_results:
            raise KeyError(f"Saved cell results do not contain {key!r}")
        if key not in adata.obs:
            is_numeric = "score" in key or "probability" in key
            adata.obs[key] = np.nan if is_numeric else ""
        adata.obs.iloc[
            section_positions, adata.obs.columns.get_loc(key)
        ] = cell_results[key].to_numpy()


def restore_completed_section(
    adata, section, section_positions, fraction, signature, paths, output_keys
):
    required = (
        paths["complete"], paths["metrics"], paths["cells"], paths["soft_labels"]
    )
    if not all(path.exists() for path in required):
        return None
    try:
        with open(paths["complete"]) as handle:
            marker = json.load(handle)
        if (
            marker.get("pipeline_version") != PIPELINE_VERSION
            or marker.get("signature") != signature
            or marker.get("section") != str(section)
            or marker.get("soft_labels") is not True
            or not np.isclose(marker.get("test_fraction", -1), fraction)
        ):
            return None

        cell_results = pd.read_csv(paths["cells"], index_col=0)
        expected_names = adata.obs_names[section_positions].astype(str).to_numpy()
        if not np.array_equal(cell_results.index.astype(str).to_numpy(), expected_names):
            return None
        probability_prefix = f"Layer_probability_{fraction_tag(fraction)}_"
        probability_keys = [
            key for key in cell_results.columns if key.startswith(probability_prefix)
        ]
        if not probability_keys:
            return None
        copy_section_outputs(
            adata, section_positions, cell_results,
            (*output_keys, *probability_keys),
        )
        with open(paths["metrics"]) as handle:
            return json.load(handle)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Cannot restore completed result for {section}: {exc}; recomputing")
        return None


def run_section_experiment(
    adata, section, fraction, cfg, device, experiment_dir, signature
):
    tag = fraction_tag(fraction)
    section_mask = np.asarray(adata.obs[cfg.section_key] == section)
    section_positions = np.flatnonzero(section_mask)
    split_key = f"Layer_split_{tag}"
    score_key = f"Layer_axis_score_{tag}"
    final_key = f"Layer_prediction_{tag}_final"
    refined_key = f"Layer_prediction_{tag}_refined"
    output_keys = (split_key, score_key, final_key, refined_key)
    paths = artifact_paths(experiment_dir, section)

    if cfg.resume:
        restored = restore_completed_section(
            adata, section, section_positions, fraction, signature, paths, output_keys
        )
        if restored is not None:
            print(f"{section}: complete result found; skipping training and inference")
            return restored

    adata_sec = adata[section_mask].copy()
    labeled_mask = np.asarray(adata_sec.obs[cfg.label_key].notna())
    adata_labeled = adata_sec[labeled_mask].copy()
    if adata_labeled.n_obs < 2:
        raise ValueError("fewer than two labeled cells")

    labels = adata_labeled.obs[cfg.label_key].astype(object).to_numpy()
    coords = np.asarray(adata_labeled.obsm[cfg.spatial_key])
    train_mask, test_mask, scores, counts, split_meta = layer_aware_axis_split(
        coords, labels, fraction, cfg.test_side, cfg.min_cells_per_layer_per_split
    )
    counts.insert(0, "Section", section)
    atomic_to_csv(counts, paths["counts"], index=False)

    adata_sec.obs[split_key] = "unlabeled"
    labeled_positions = np.flatnonzero(labeled_mask)
    adata_sec.obs.iloc[labeled_positions[train_mask], adata_sec.obs.columns.get_loc(split_key)] = "train"
    adata_sec.obs.iloc[labeled_positions[test_mask], adata_sec.obs.columns.get_loc(split_key)] = "test"
    adata_sec.obs[score_key] = np.nan
    adata_sec.obs.iloc[
        labeled_positions, adata_sec.obs.columns.get_loc(score_key)
    ] = scores

    unique_labels = sorted(pd.unique(labels), key=str)
    label_map = {label: i for i, label in enumerate(unique_labels)}
    inverse_map = {i: label for label, i in label_map.items()}
    train_labels = labels[train_mask]
    if cfg.transductive_graph:
        # Every cell of the Section provides expression and coordinates; only the
        # training cells provide labels.
        adata_graph = adata_sec
        train_positions = labeled_positions[train_mask]
    else:
        adata_graph = adata_labeled[train_mask].copy()
        train_positions = np.arange(adata_graph.n_obs)
    print(
        f"{section}: train={train_mask.sum()}, test={test_mask.sum()}, "
        f"layers={len(unique_labels)}"
    )
    encoder = classifier = None
    checkpoint_context = {
        "pipeline_version": PIPELINE_VERSION,
        "signature": signature,
        "section": str(section),
        "test_fraction": float(fraction),
        "label_map": label_map,
        "gene_dim": int(adata_sec.n_vars),
    }
    if cfg.resume and cfg.save_checkpoints and paths["checkpoint"].exists():
        try:
            checkpoint = load_torch_checkpoint(paths["checkpoint"], device)
            checkpoint_valid = (
                checkpoint.get("stage") == "trained"
                and all(
                    checkpoint.get(key) == value
                    for key, value in checkpoint_context.items()
                )
            )
            if checkpoint_valid:
                encoder, classifier = build_model(
                    adata_sec.n_vars + 2, adata_sec.n_vars,
                    len(label_map), cfg, device,
                )
                encoder.load_state_dict(checkpoint["encoder"])
                classifier.load_state_dict(checkpoint["classifier"])
                coord_mean = checkpoint["coord_mean"].to(device)
                coord_std = checkpoint["coord_std"].to(device)
                print(f"{section}: restored trained checkpoint; skipping training")
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"Cannot restore checkpoint for {section}: {exc}; retraining")

    if encoder is None:
        encoder, classifier, coord_mean, coord_std = train_model(
            adata_graph, train_positions, train_labels, label_map, cfg, device,
            checkpoint_path=(
                paths["checkpoint"]
                if cfg.resume and cfg.save_checkpoints else None
            ),
            checkpoint_context=checkpoint_context,
        )
        if cfg.save_checkpoints:
            atomic_torch_save(
                {
                    **checkpoint_context,
                    "stage": "trained",
                    "encoder": encoder.state_dict(),
                    "classifier": classifier.state_dict(),
                    "coord_mean": coord_mean.detach().cpu(),
                    "coord_std": coord_std.detach().cpu(),
                    "config": cfg.to_dict(),
                    "split_metadata": split_meta,
                },
                paths["checkpoint"],
            )
    pred_idx, probabilities = predict_full_section(
        adata_sec, encoder, classifier, coord_mean, coord_std, cfg, device
    )
    adata_sec.obs[final_key] = [inverse_map[i] for i in pred_idx]
    probability_keys = probability_column_names(tag, unique_labels)
    probability_frame = pd.DataFrame(
        probabilities,
        index=adata_sec.obs_names,
        columns=probability_keys,
    )
    for key in probability_keys:
        adata_sec.obs[key] = probability_frame[key].to_numpy()
    adata_sec.obs[refined_key] = refine_label_knn(
        adata_sec, cfg.refine_k, final_key, cfg.refine_threshold,
        spatial_key=cfg.spatial_key,
    )

    test_sec_positions = labeled_positions[test_mask]
    y_true = adata_sec.obs.iloc[test_sec_positions][cfg.label_key].to_numpy()
    final_pred = adata_sec.obs.iloc[test_sec_positions][final_key].to_numpy()
    refined_pred = adata_sec.obs.iloc[test_sec_positions][refined_key].to_numpy()
    test_probabilities = probabilities[test_sec_positions]
    final_metrics = compute_all_metrics(
        y_true, final_pred, y_score=test_probabilities, classes=unique_labels
    )
    refined_metrics = compute_all_metrics(y_true, refined_pred)
    diagnostics = quantum_diagnostics(encoder, classifier)
    metrics = {
        "Section": section,
        "Run": cfg.run_tag,
        "head": cfg.classifier_head,
        "walk": cfg.walk_type if cfg.use_quantum_walk else "none",
        "seed": cfg.seed,
        **{f"diag_{k}": v for k, v in diagnostics.items()},
        "test_fraction_requested": fraction,
        "test_fraction_actual": split_meta["actual_test_fraction"],
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        **{f"test_final_{k}": v for k, v in final_metrics.items()},
        **{f"test_refined_{k}": v for k, v in refined_metrics.items()},
    }

    split_meta["probability_columns"] = {
        str(label): key for label, key in zip(unique_labels, probability_keys)
    }
    result_columns = [cfg.label_key, *output_keys, *probability_keys]
    atomic_to_csv(adata_sec.obs[result_columns], paths["cells"])
    soft_label_columns = [
        cfg.label_key, split_key, final_key, refined_key, *probability_keys
    ]
    atomic_to_csv(adata_sec.obs[soft_label_columns], paths["soft_labels"])
    atomic_json_dump(split_meta, paths["metadata"])
    atomic_json_dump(metrics, paths["metrics"])
    save_split_plot(
        adata_sec, split_key, final_key, refined_key, experiment_dir, section, cfg
    )

    # Copy all full-section outputs back into the shared AnnData object.
    copy_section_outputs(
        adata, section_positions, adata_sec.obs[result_columns],
        (*output_keys, *probability_keys),
    )
    # This marker is deliberately last: its presence means the section is reusable.
    atomic_json_dump(
        {
            "pipeline_version": PIPELINE_VERSION,
            "signature": signature,
            "section": str(section),
            "test_fraction": float(fraction),
            "n_cells": int(adata_sec.n_obs),
            "soft_labels": True,
            "probability_columns": probability_keys,
        },
        paths["complete"],
    )

    del encoder, classifier, adata_graph, adata_labeled, adata_sec, probabilities
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return metrics


def run_analysis(cfg, sections=None):
    set_seed(cfg.seed)
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    if cfg.classifier_head in {"pqc", "hybrid_pqc", "reupload_pqc", "hybrid_reupload", "concat_reupload"} and cfg.n_qubits > 12:
        raise ValueError("n_qubits > 12 is too expensive for statevector simulation")
    if cfg.calibration_n_bins < 2:
        raise ValueError("calibration_n_bins must be at least 2")
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    adata_path = resolve_adata_path(cfg.adata_path)
    signature = experiment_signature(cfg, adata_path)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_config = cfg.to_dict()
    effective_config["resolved_adata_path"] = str(adata_path)
    effective_config["pipeline_version"] = PIPELINE_VERSION
    effective_config["experiment_signature"] = signature
    effective_config["run_tag"] = cfg.run_tag
    if cfg.classifier_head.startswith("spatial_q"):
        from spatiaq.quantum_circuit import NeighborhoodConfig, describe_neighborhood
        effective_config["circuit"] = describe_neighborhood(NeighborhoodConfig(
            cfg.k_neighbors + 1, cfg.spatial_layers, cfg.spatial_entanglement, cfg.seed))
        print("Neighbourhood circuit:", json.dumps(effective_config["circuit"]))
    atomic_json_dump(effective_config, output_dir / "experiment_config.json")

    print(
        f"Loading {adata_path}; device={device}; "
        f"resume={'on' if cfg.resume else 'off'}"
    )
    if device.type == "cuda":
        print(f"CUDA GPU: {torch.cuda.get_device_name(device)}")
    adata = sc.read_h5ad(adata_path)
    for required in (cfg.section_key, cfg.label_key):
        if required not in adata.obs:
            raise KeyError(f"adata.obs does not contain {required!r}")
    if cfg.spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm does not contain {cfg.spatial_key!r}")

    all_metrics = []
    all_soft_metrics = []
    all_soft_metrics_per_layer = []
    for fraction in cfg.test_fractions:
        tag = fraction_tag(fraction)
        experiment_dir = output_dir / tag
        experiment_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {tag}: train={1-fraction:.0%}, test={fraction:.0%} ===")
        fraction_metrics = []
        section_list = list(pd.unique(adata.obs[cfg.section_key].dropna()))
        if sections:
            missing = sorted(set(sections) - {str(item) for item in section_list})
            if missing:
                raise KeyError(f"unknown Sections: {missing}")
            section_list = [item for item in section_list if str(item) in set(sections)]
        for section in section_list:
            try:
                row = run_section_experiment(
                    adata, section, fraction, cfg, device, experiment_dir, signature
                )
                fraction_metrics.append(row)
                all_metrics.append(row)
                # Update summaries after every Section so an interruption loses no metrics.
                atomic_to_csv(
                    pd.DataFrame(fraction_metrics),
                    experiment_dir / "test_metrics_by_section.csv",
                    index=False,
                )
                atomic_to_csv(
                    pd.DataFrame(all_metrics),
                    output_dir / "all_test_metrics.csv",
                    index=False,
                )
            except torch.cuda.OutOfMemoryError:
                print(f"OOM in {section}; section skipped")
                torch.cuda.empty_cache()
            except Exception as exc:
                print(f"Failed {section}: {type(exc).__name__}: {exc}")
        atomic_to_csv(
            pd.DataFrame(fraction_metrics),
            experiment_dir / "test_metrics_by_section.csv",
            index=False,
        )
        try:
            soft_metrics, soft_metrics_per_layer = evaluate_ratio_soft_labels(
                adata, fraction, cfg, experiment_dir
            )
            all_soft_metrics.append(soft_metrics)
            all_soft_metrics_per_layer.append(soft_metrics_per_layer)
            write_soft_metric_summaries(
                output_dir, all_soft_metrics, all_soft_metrics_per_layer
            )
        except Exception as exc:
            print(f"Soft-label evaluation failed for {tag}: {type(exc).__name__}: {exc}")

    atomic_to_csv(
        pd.DataFrame(all_metrics), output_dir / "all_test_metrics.csv", index=False
    )
    write_soft_metric_summaries(
        output_dir, all_soft_metrics, all_soft_metrics_per_layer
    )
    pack_predictions_into_adata(adata, cfg)
    adata.uns["layer_spatial_split_experiment"] = cfg.to_dict()
    if cfg.save_h5ad:
        basename = adata_path.stem
        path = output_dir / f"{basename}_{cfg.run_tag}_spatial_split_predictions.h5ad"
        temp_path = path.with_name(path.name + ".tmp")
        adata.write_h5ad(temp_path, compression=cfg.h5ad_compression or None)
        temp_path.replace(path)
        print(f"Prediction-enriched h5ad saved to {path}")
    print(f"Done. Results saved to {output_dir}")


def _fractions(value):
    items = [float(item) for item in str(value).split(",") if item.strip()]
    if not items or any(not 0 < item < 1 for item in items):
        raise argparse.ArgumentTypeError("fractions must lie strictly between 0 and 1")
    return tuple(items)


def _bool(value):
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def parse_args(argv=None):
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Layer-aware spatial train/test experiments"
    )
    parser.add_argument("--adata", default=defaults.adata_path)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--device",
        default=defaults.device,
        help="Compute device: auto, cpu, cuda, or cuda:<index> (default: auto).",
    )
    parser.add_argument("--test-side", choices=("low", "high"), default=defaults.test_side)
    parser.add_argument(
        "--test-fractions", type=_fractions, default=defaults.test_fractions,
        help="comma-separated held-out fractions, e.g. 0.9,0.7,0.5",
    )
    parser.add_argument("--section-key", default=defaults.section_key)
    parser.add_argument("--donor-key", default=defaults.donor_key)
    parser.add_argument("--label-key", default=defaults.label_key)
    parser.add_argument("--spatial-key", default=defaults.spatial_key)
    parser.add_argument(
        "--calibration-bins", type=int, default=defaults.calibration_n_bins
    )
    parser.add_argument("--sections", default=None,
                        help="comma-separated subset of Sections (smoke tests)")

    model = parser.add_argument_group("model")
    model.add_argument("--head", dest="classifier_head", default=defaults.classifier_head,
                       choices=("spatial_q_hybrid",))
    model.add_argument("--walk", default=defaults.walk_type if defaults.use_quantum_walk else "none",
                       choices=("quantum_inspired", "none"))
    model.add_argument("--n-qubits", type=int, default=defaults.n_qubits)
    model.add_argument("--pqc-layers", type=int, default=defaults.pqc_layers)
    model.add_argument("--entanglement", dest="pqc_entanglement",
                       default=defaults.pqc_entanglement, choices=("linear", "ring", "none"))
    model.add_argument("--observables", dest="pqc_observables",
                       default=defaults.pqc_observables, choices=("z", "z_zz"))
    model.add_argument("--theta-init", dest="pqc_theta_init", type=float,
                       default=defaults.pqc_theta_init)
    model.add_argument("--fourier-features", type=int, default=defaults.fourier_features)
    model.add_argument("--concat-classical-dim", type=int, default=defaults.concat_classical_dim)
    model.add_argument("--concat-hidden-dim", type=int, default=defaults.concat_hidden_dim)
    model.add_argument("--spatial-layers", type=int, default=defaults.spatial_layers)
    model.add_argument("--spatial-entanglement", choices=("star", "random", "none"),
                       default=defaults.spatial_entanglement)
    model.add_argument("--train-chunk-size", type=int, default=defaults.train_chunk_size,
                       help="train Sections larger than this in exact-gradient chunks (0 = never)")
    model.add_argument("--lambda-mgm", type=float, default=defaults.lambda_mgm)
    model.add_argument("--lambda-spatial", type=float, default=defaults.lambda_spatial)
    model.add_argument("--expr-transform", choices=("none", "log1p"), default=defaults.expr_transform)
    model.add_argument("--transductive-graph", type=_bool, default=defaults.transductive_graph)

    optim = parser.add_argument_group("optimizer")
    optim.add_argument("--lr", type=float, default=defaults.lr)
    optim.add_argument("--head-lr", type=float, default=defaults.head_lr)
    optim.add_argument("--quantum-lr", type=float, default=defaults.quantum_lr)
    optim.add_argument("--gate-lr", type=float, default=defaults.gate_lr)
    optim.add_argument("--single-lr", action="store_true",
                       help="original optimizer: one Adam group with --lr for every parameter")

    noise = parser.add_argument_group("noise-aware training (reupload heads)")
    noise.add_argument("--train-shots", type=int, default=defaults.train_shots)
    noise.add_argument("--noise-p2q", type=float, default=defaults.noise_p2q)
    noise.add_argument("--noise-readout", type=float, default=defaults.noise_readout)
    noise.add_argument("--noise-start-epoch", type=int, default=defaults.noise_start_epoch)
    noise.add_argument("--eval-shots", type=int, default=defaults.eval_shots)

    parser.add_argument("--no-h5ad", action="store_true")
    parser.add_argument("--no-checkpoints", action="store_true")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore completed results and checkpoints and train everything again.",
    )
    args = parser.parse_args(argv)
    if args.n_qubits < 1 or args.n_qubits > 12:
        parser.error("--n-qubits must be between 1 and 12")
    if args.pqc_layers < 1:
        parser.error("--pqc-layers must be at least 1")
    if args.classifier_head in {"pqc", "hybrid_pqc"} and args.pqc_entanglement == "none":
        parser.error("legacy pqc heads support only linear or ring entanglement")
    for name in ("train_shots", "eval_shots"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be >= 0")
    for name in ("noise_p2q", "noise_readout"):
        if not 0 <= getattr(args, name) < 0.5:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 0.5)")
    cfg = ExperimentConfig(
        adata_path=args.adata,
        output_dir=args.output_dir,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        test_side=args.test_side,
        test_fractions=args.test_fractions,
        section_key=args.section_key,
        donor_key=args.donor_key,
        label_key=args.label_key,
        spatial_key=args.spatial_key,
        calibration_n_bins=args.calibration_bins,
        classifier_head=args.classifier_head,
        use_quantum_walk=args.walk != "none",
        walk_type=args.walk if args.walk != "none" else defaults.walk_type,
        n_qubits=args.n_qubits,
        pqc_layers=args.pqc_layers,
        pqc_entanglement=args.pqc_entanglement,
        pqc_observables=args.pqc_observables,
        pqc_theta_init=args.pqc_theta_init,
        fourier_features=args.fourier_features,
        concat_classical_dim=args.concat_classical_dim,
        concat_hidden_dim=args.concat_hidden_dim,
        train_chunk_size=args.train_chunk_size,
        spatial_layers=args.spatial_layers,
        spatial_entanglement=args.spatial_entanglement,
        lambda_mgm=args.lambda_mgm,
        lambda_spatial=args.lambda_spatial,
        expr_transform=args.expr_transform,
        transductive_graph=args.transductive_graph,
        lr=args.lr,
        head_lr=args.head_lr,
        quantum_lr=args.quantum_lr,
        gate_lr=args.gate_lr,
        single_lr=args.single_lr,
        train_shots=args.train_shots,
        noise_p2q=args.noise_p2q,
        noise_readout=args.noise_readout,
        noise_start_epoch=args.noise_start_epoch,
        eval_shots=args.eval_shots,
        save_h5ad=not args.no_h5ad,
        save_checkpoints=not args.no_checkpoints,
        resume=not args.force_retrain,
    )
    sections = [item.strip() for item in args.sections.split(",")] if args.sections else None
    return cfg, sections


if __name__ == "__main__":
    config, selected_sections = parse_args()
    run_analysis(config, selected_sections)
