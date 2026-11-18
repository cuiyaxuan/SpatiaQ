"""Evaluation of multiclass soft labels, calibration, selectivity, and space."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


EPS = 1e-12


def _atomic_to_csv(frame, path, **kwargs):
    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temp_path, **kwargs)
    temp_path.replace(path)


def _save_figure(fig, path):
    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")
    fig.savefig(temp_path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    temp_path.replace(path)


def _normalise_probabilities(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = np.clip(probabilities, 0.0, None)
    totals = probabilities.sum(axis=1, keepdims=True)
    valid = np.isfinite(probabilities).all(axis=1) & (totals[:, 0] > 0)
    result = np.full_like(probabilities, np.nan)
    result[valid] = probabilities[valid] / totals[valid]
    return result, valid


def _fixed_calibration_bins(scores, outcomes, n_bins):
    scores = np.asarray(scores, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.minimum(np.searchsorted(edges, scores, side="right") - 1, n_bins - 1)
    bin_ids = np.maximum(bin_ids, 0)
    rows = []
    for bin_index in range(n_bins):
        mask = bin_ids == bin_index
        count = int(mask.sum())
        if count:
            mean_score = float(scores[mask].mean())
            observed = float(outcomes[mask].mean())
            gap = abs(mean_score - observed)
        else:
            mean_score = observed = gap = np.nan
        rows.append(
            {
                "bin": bin_index + 1,
                "bin_lower": float(edges[bin_index]),
                "bin_upper": float(edges[bin_index + 1]),
                "count": count,
                "mean_probability": mean_score,
                "observed_frequency": observed,
                "absolute_gap": gap,
            }
        )
    return pd.DataFrame(rows)


def _calibration_errors(scores, outcomes, n_bins, adaptive=False):
    scores = np.asarray(scores, dtype=np.float64)
    outcomes = np.asarray(outcomes, dtype=np.float64)
    if len(scores) == 0:
        return np.nan, np.nan

    if adaptive:
        ordered = np.argsort(scores, kind="mergesort")
        groups = [group for group in np.array_split(ordered, min(n_bins, len(scores))) if len(group)]
        statistics = [
            (len(group), abs(scores[group].mean() - outcomes[group].mean()))
            for group in groups
        ]
    else:
        bins = _fixed_calibration_bins(scores, outcomes, n_bins)
        statistics = [
            (int(row["count"]), float(row["absolute_gap"]))
            for _, row in bins.iterrows()
            if row["count"] > 0
        ]
    ece = sum(count * gap for count, gap in statistics) / len(scores)
    mce = max((gap for _, gap in statistics), default=np.nan)
    return float(ece), float(mce)


def _risk_coverage(errors, confidences):
    errors = np.asarray(errors, dtype=np.float64)
    confidences = np.asarray(confidences, dtype=np.float64)
    order = np.argsort(-confidences, kind="mergesort")
    sorted_errors = errors[order]
    sorted_confidences = confidences[order]
    # Accept all cells with the same threshold together so tied confidences
    # cannot gain an artificial advantage from their input row order.
    threshold_ends = np.r_[
        np.flatnonzero(sorted_confidences[1:] != sorted_confidences[:-1]) + 1,
        len(sorted_confidences),
    ]
    accepted = threshold_ends
    cumulative_errors = np.cumsum(sorted_errors)[threshold_ends - 1]
    return pd.DataFrame(
        {
            "accepted_count": accepted,
            "coverage": accepted / len(errors),
            "risk": cumulative_errors / accepted,
            "accuracy": 1.0 - cumulative_errors / accepted,
            "confidence_threshold": sorted_confidences[threshold_ends - 1],
        }
    )


def _risk_at_coverage(curve, target):
    if curve.empty:
        return np.nan
    eligible = curve[curve["coverage"] >= target]
    row = eligible.iloc[0] if not eligible.empty else curve.iloc[-1]
    return float(row["risk"])


def _ordinal_metrics(y_indices, hard_indices, probabilities, classes, ordinal_order):
    class_to_index = {str(label): index for index, label in enumerate(classes)}
    active_labels = [str(label) for label in ordinal_order if str(label) in class_to_index]
    result = {
        "RPS": np.nan,
        "expected_layer_error": np.nan,
        "mean_hard_layer_distance": np.nan,
        "adjacent_layer_error_rate": np.nan,
        "cross_layer_error_rate": np.nan,
        "nonordinal_prediction_rate": np.nan,
        "mean_ordered_probability_mass": np.nan,
        "n_ordinal_evaluable": 0,
        "n_ordinal_hard_comparable": 0,
    }
    if len(active_labels) < 2:
        return result

    active_indices = np.asarray([class_to_index[label] for label in active_labels])
    rank_by_class_index = {
        class_index: rank for rank, class_index in enumerate(active_indices)
    }
    ordinal_rows = np.asarray([index in rank_by_class_index for index in y_indices])
    if not ordinal_rows.any():
        return result

    y_selected = y_indices[ordinal_rows]
    hard_selected = hard_indices[ordinal_rows]
    ordered_probabilities = probabilities[ordinal_rows][:, active_indices]
    ordered_mass = ordered_probabilities.sum(axis=1)
    valid_mass = ordered_mass > EPS
    ordered_probabilities[valid_mass] /= ordered_mass[valid_mass, None]

    y_ranks = np.asarray([rank_by_class_index[index] for index in y_selected])
    cumulative = np.cumsum(ordered_probabilities[valid_mass], axis=1)[:, :-1]
    cumulative_truth = (
        np.arange(len(active_labels) - 1)[None, :] >= y_ranks[valid_mass, None]
    ).astype(float)
    rps = np.mean(np.sum((cumulative - cumulative_truth) ** 2, axis=1) / (len(active_labels) - 1))
    ranks = np.arange(len(active_labels), dtype=np.float64)
    expected_ranks = ordered_probabilities[valid_mass] @ ranks

    hard_is_ordinal = np.asarray([index in rank_by_class_index for index in hard_selected])
    comparable_distances = np.asarray(
        [
            abs(rank_by_class_index[pred] - true_rank)
            for pred, true_rank in zip(hard_selected[hard_is_ordinal], y_ranks[hard_is_ordinal])
        ],
        dtype=np.float64,
    )
    denominator = len(y_selected)
    result.update(
        {
            "RPS": float(rps),
            "expected_layer_error": float(np.mean(np.abs(expected_ranks - y_ranks[valid_mass]))),
            "mean_hard_layer_distance": (
                float(comparable_distances.mean()) if len(comparable_distances) else np.nan
            ),
            "adjacent_layer_error_rate": float(np.sum(comparable_distances == 1) / denominator),
            "cross_layer_error_rate": float(np.sum(comparable_distances > 1) / denominator),
            "nonordinal_prediction_rate": float((~hard_is_ordinal).sum() / denominator),
            "mean_ordered_probability_mass": float(ordered_mass.mean()),
            "n_ordinal_evaluable": int(denominator),
            "n_ordinal_hard_comparable": int(hard_is_ordinal.sum()),
        }
    )
    return result


def _metric_bundle(y_indices, probabilities, classes, n_bins, ordinal_order, spatial_jsd):
    n_samples = len(y_indices)
    hard_indices = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = hard_indices == y_indices
    one_hot = np.eye(len(classes), dtype=np.float64)[y_indices]
    nll = -np.mean(np.log(np.clip(probabilities[np.arange(n_samples), y_indices], EPS, 1.0)))
    brier = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    ece, mce = _calibration_errors(confidences, correct, n_bins)
    adaptive_ece, adaptive_mce = _calibration_errors(
        confidences, correct, n_bins, adaptive=True
    )
    class_eces, class_mces = [], []
    for class_index in range(len(classes)):
        class_ece, class_mce = _calibration_errors(
            probabilities[:, class_index], y_indices == class_index, n_bins
        )
        class_eces.append(class_ece)
        class_mces.append(class_mce)

    curve = _risk_coverage(~correct, confidences)
    coverage_widths = np.diff(np.r_[0.0, curve["coverage"].to_numpy()])
    eligible = curve[curve["accuracy"] >= 0.95]
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, EPS, 1.0)), axis=1)
    metrics = {
        "n_test": int(n_samples),
        "Accuracy": float(correct.mean()),
        "mean_confidence": float(confidences.mean()),
        "mean_entropy": float(entropy.mean()),
        "NLL": float(nll),
        "Brier": float(brier),
        "ECE": ece,
        "Adaptive_ECE": adaptive_ece,
        "MCE": mce,
        "Adaptive_MCE": adaptive_mce,
        "Classwise_ECE": float(np.nanmean(class_eces)),
        "Classwise_MCE_max": float(np.nanmax(class_mces)),
        "AURC": float(np.sum(curve["risk"].to_numpy() * coverage_widths)),
        "risk_at_90pct_coverage": _risk_at_coverage(curve, 0.90),
        "risk_at_80pct_coverage": _risk_at_coverage(curve, 0.80),
        "max_coverage_at_95pct_accuracy": (
            float(eligible["coverage"].max()) if not eligible.empty else 0.0
        ),
        "mean_spatial_neighbor_JSD": (
            float(np.nanmean(spatial_jsd)) if np.isfinite(spatial_jsd).any() else np.nan
        ),
    }
    metrics.update(
        _ordinal_metrics(y_indices, hard_indices, probabilities, classes, ordinal_order)
    )
    return metrics, curve


def _per_layer_metrics(y_indices, probabilities, classes, n_bins):
    rows = []
    for class_index, label in enumerate(classes):
        outcomes = (y_indices == class_index).astype(float)
        scores = np.clip(probabilities[:, class_index], EPS, 1.0 - EPS)
        ece, mce = _calibration_errors(scores, outcomes, n_bins)
        adaptive_ece, adaptive_mce = _calibration_errors(
            scores, outcomes, n_bins, adaptive=True
        )
        rows.append(
            {
                "Layer": label,
                "support": int(outcomes.sum()),
                "prevalence": float(outcomes.mean()),
                "one_vs_rest_NLL": float(
                    -np.mean(outcomes * np.log(scores) + (1.0 - outcomes) * np.log(1.0 - scores))
                ),
                "one_vs_rest_Brier": float(np.mean((scores - outcomes) ** 2)),
                "one_vs_rest_ECE": ece,
                "one_vs_rest_Adaptive_ECE": adaptive_ece,
                "one_vs_rest_MCE": mce,
                "one_vs_rest_Adaptive_MCE": adaptive_mce,
            }
        )
    return pd.DataFrame(rows)


def _spatial_neighbor_jsd(coords, probabilities, k):
    n_cells = len(coords)
    if n_cells <= 1 or k <= 0:
        return np.full(n_cells, np.nan)
    n_neighbors = min(k + 1, n_cells)
    indices = NearestNeighbors(n_neighbors=n_neighbors).fit(coords).kneighbors(coords, return_distance=False)
    neighbors = indices[:, 1:]
    center = probabilities[:, None, :]
    neighbor_probabilities = probabilities[neighbors]
    mixture = 0.5 * (center + neighbor_probabilities)
    center_kl = np.sum(center * (np.log(np.clip(center, EPS, 1.0)) - np.log(np.clip(mixture, EPS, 1.0))), axis=2)
    neighbor_kl = np.sum(
        neighbor_probabilities
        * (np.log(np.clip(neighbor_probabilities, EPS, 1.0)) - np.log(np.clip(mixture, EPS, 1.0))),
        axis=2,
    )
    # Natural-log JSD is bounded by ln(2); normalise to the interpretable [0, 1].
    return np.mean(0.5 * (center_kl + neighbor_kl), axis=1) / math.log(2.0)


def _calibration_rows(y_indices, probabilities, classes, n_bins):
    hard = probabilities.argmax(axis=1)
    global_bins = _fixed_calibration_bins(
        probabilities.max(axis=1), hard == y_indices, n_bins
    )
    global_bins.insert(0, "Layer", "__global_confidence__")
    rows = [global_bins]
    for class_index, label in enumerate(classes):
        bins = _fixed_calibration_bins(
            probabilities[:, class_index], y_indices == class_index, n_bins
        )
        bins.insert(0, "Layer", label)
        rows.append(bins)
    return pd.concat(rows, ignore_index=True)


def _plot_reliability(calibration_bins, figures_dir):
    global_bins = calibration_bins[
        calibration_bins["Layer"] == "__global_confidence__"
    ]
    nonempty = global_bins[global_bins["count"] > 0]
    fig, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], "--", color="0.5", label="perfect calibration")
    axis.plot(
        nonempty["mean_probability"], nonempty["observed_frequency"],
        marker="o", label="model",
    )
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence", ylabel="Accuracy", title="Global reliability")
    axis.legend()
    axis.grid(alpha=0.25)
    _save_figure(fig, figures_dir / "global_reliability_diagram.png")

    layers = [label for label in pd.unique(calibration_bins["Layer"]) if label != "__global_confidence__"]
    ncols = min(3, max(1, len(layers)))
    nrows = int(math.ceil(len(layers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for axis, label in zip(axes.flat, layers):
        bins = calibration_bins[(calibration_bins["Layer"] == label) & (calibration_bins["count"] > 0)]
        axis.plot([0, 1], [0, 1], "--", color="0.5")
        axis.plot(bins["mean_probability"], bins["observed_frequency"], marker="o")
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean probability", ylabel="Observed frequency", title=str(label))
        axis.grid(alpha=0.25)
    for axis in axes.flat[len(layers):]:
        axis.set_visible(False)
    fig.suptitle("One-vs-rest reliability by Layer")
    _save_figure(fig, figures_dir / "per_layer_reliability_diagram.png")


def _plot_risk_coverage(curve, figures_dir):
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.plot(curve["coverage"], curve["risk"])
    axis.set(xlim=(0, 1), ylim=(0, max(0.05, float(curve["risk"].max()) * 1.05)), xlabel="Coverage", ylabel="Risk (error rate)", title="Global risk–coverage")
    axis.grid(alpha=0.25)
    _save_figure(fig, figures_dir / "global_risk_coverage.png")


def _resolve_donor_key(adata, requested):
    candidates = [requested, "Donor ID", "donor_id", "Donor", "donor"]
    for candidate in candidates:
        if candidate and candidate in adata.obs:
            return candidate
    lower_lookup = {str(key).lower(): key for key in adata.obs.columns}
    for candidate in candidates:
        if candidate and str(candidate).lower() in lower_lookup:
            return lower_lookup[str(candidate).lower()]
    return None


def evaluate_ratio_soft_labels(adata, fraction, cfg, experiment_dir):
    """Evaluate all successfully predicted test cells for one train/test ratio."""
    tag = f"test{int(round(100 * fraction)):02d}"
    test_fraction = float(round(fraction, 10))
    train_fraction = float(round(1.0 - fraction, 10))
    split_key = f"Layer_split_{tag}"
    if split_key not in adata.obs:
        raise ValueError(f"No soft-label predictions are available for {tag}")

    classes = sorted(pd.unique(adata.obs[cfg.label_key].dropna()), key=str)
    class_to_index = {label: index for index, label in enumerate(classes)}
    donor_key = _resolve_donor_key(adata, cfg.donor_key)
    records = []
    for section in pd.unique(adata.obs[cfg.section_key].dropna()):
        section_mask = np.asarray(adata.obs[cfg.section_key] == section)
        test_mask = section_mask & np.asarray(adata.obs[split_key] == "test")
        positions = np.flatnonzero(test_mask)
        if not len(positions):
            continue
        section_probabilities = np.zeros((len(positions), len(classes)), dtype=np.float64)
        found_probability = False
        for class_index, label in enumerate(classes):
            key = f"Layer_probability_{tag}_{''.join(c if c.isalnum() or c in '._-' else '_' for c in str(label))}"
            if key in adata.obs:
                values = pd.to_numeric(adata.obs.iloc[positions][key], errors="coerce").to_numpy()
                if np.isfinite(values).any():
                    section_probabilities[:, class_index] = np.nan_to_num(values, nan=0.0)
                    found_probability = True
        if not found_probability:
            continue
        section_probabilities, valid = _normalise_probabilities(section_probabilities)
        positions = positions[valid]
        section_probabilities = section_probabilities[valid]
        if not len(positions):
            continue
        labels = adata.obs.iloc[positions][cfg.label_key].to_numpy()
        known = np.asarray([label in class_to_index for label in labels])
        positions = positions[known]
        section_probabilities = section_probabilities[known]
        labels = labels[known]
        if not len(positions):
            continue
        coords = np.asarray(adata.obsm[cfg.spatial_key])[positions]
        spatial_jsd = _spatial_neighbor_jsd(coords, section_probabilities, cfg.k_neighbors)
        frame = pd.DataFrame(
            {
                "cell_position": positions,
                "Section": str(section),
                "true_label": labels,
                "y_index": [class_to_index[label] for label in labels],
                "spatial_jsd": spatial_jsd,
            }
        )
        frame["donor"] = (
            adata.obs.iloc[positions][donor_key].astype(str).to_numpy()
            if donor_key is not None else "__missing__"
        )
        for class_index in range(len(classes)):
            frame[f"prob_{class_index}"] = section_probabilities[:, class_index]
        records.append(frame)

    if not records:
        raise ValueError(f"No valid labeled test-cell probabilities found for {tag}")
    evaluation = pd.concat(records, ignore_index=True)
    probability_columns = [f"prob_{index}" for index in range(len(classes))]

    metric_rows, layer_rows = [], []
    groups = [("global", "ALL", evaluation)]
    groups.extend(("section", str(key), group) for key, group in evaluation.groupby("Section", sort=False))
    if donor_key is not None:
        groups.extend(("donor", str(key), group) for key, group in evaluation.groupby("donor", sort=False))

    global_curve = None
    for scope_type, scope_id, group in groups:
        y_indices = group["y_index"].to_numpy(dtype=int)
        probabilities = group[probability_columns].to_numpy(dtype=float)
        metrics, curve = _metric_bundle(
            y_indices, probabilities, classes, cfg.calibration_n_bins,
            cfg.ordinal_labels, group["spatial_jsd"].to_numpy(dtype=float),
        )
        metric_rows.append(
            {
                "test_fraction": test_fraction,
                "train_fraction": train_fraction,
                "ratio": tag,
                "scope_type": scope_type,
                "scope_id": scope_id,
                "n_sections": int(group["Section"].nunique()),
                "n_donors": (
                    int(group["donor"].nunique()) if donor_key is not None else np.nan
                ),
                **metrics,
            }
        )
        per_layer = _per_layer_metrics(
            y_indices, probabilities, classes, cfg.calibration_n_bins
        )
        per_layer.insert(0, "scope_id", scope_id)
        per_layer.insert(0, "scope_type", scope_type)
        per_layer.insert(0, "ratio", tag)
        per_layer.insert(0, "train_fraction", train_fraction)
        per_layer.insert(0, "test_fraction", test_fraction)
        layer_rows.append(per_layer)
        if scope_type == "global":
            global_curve = curve

    metrics_frame = pd.DataFrame(metric_rows)
    layers_frame = pd.concat(layer_rows, ignore_index=True)
    global_evaluation = evaluation
    y_indices = global_evaluation["y_index"].to_numpy(dtype=int)
    probabilities = global_evaluation[probability_columns].to_numpy(dtype=float)
    calibration_bins = _calibration_rows(
        y_indices, probabilities, classes, cfg.calibration_n_bins
    )
    calibration_bins.insert(0, "ratio", tag)
    global_curve.insert(0, "ratio", tag)

    experiment_dir = Path(experiment_dir)
    figures_dir = experiment_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _atomic_to_csv(metrics_frame, experiment_dir / "soft_metrics.csv", index=False)
    _atomic_to_csv(layers_frame, experiment_dir / "soft_metrics_per_layer.csv", index=False)
    _atomic_to_csv(calibration_bins, experiment_dir / "calibration_bins.csv", index=False)
    _atomic_to_csv(global_curve, experiment_dir / "risk_coverage_curve.csv", index=False)
    _plot_reliability(calibration_bins, figures_dir)
    _plot_risk_coverage(global_curve, figures_dir)
    if donor_key is None:
        print(
            f"{tag}: donor summary skipped; no donor column matched "
            f"{cfg.donor_key!r}, 'Donor ID', 'donor_id', 'Donor', or 'donor'"
        )
    return metrics_frame, layers_frame
