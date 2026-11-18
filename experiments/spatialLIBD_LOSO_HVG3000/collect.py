#!/usr/bin/env python3
"""Create 12-fold OOF consensus, H1/H2 metrics, and H3 probability analyses."""

import argparse
from itertools import combinations
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from config import Config
from data import (
    ORIGINAL_DIAG_KEY, PROJECT_KEY, _normalised_sparse, all_folds,
    load_donor_map,
)
from evaluation import (
    boundary_statistics, comparison_metrics, expected_calibration_error,
    metric_set, per_class_metrics, probability_metrics, selective_prediction_rows,
    uncertainty_columns,
)
from utils import atomic_csv, atomic_csv_gzip, atomic_h5ad, atomic_json, safe_name
from visualize_loso import save_fold_figures


def expand_probabilities(probabilities, local_classes, global_classes):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    output = np.zeros((len(probabilities), len(global_classes)), dtype=np.float64)
    destination = {label: index for index, label in enumerate(global_classes)}
    for local_index, label in enumerate(local_classes):
        output[:, destination[label]] = probabilities[:, local_index]
    output /= np.maximum(output.sum(1, keepdims=True), 1e-12)
    return output.astype(np.float32)


def consensus_labels(label_arrays, probabilities, classes):
    class_index = {label: index for index, label in enumerate(classes)}
    result = np.full(label_arrays[0].shape, None, dtype=object)
    support = np.zeros(len(result), dtype=np.float32)
    for row in range(len(result)):
        labels = [str(values[row]) for values in label_arrays if pd.notna(values[row])]
        counts = pd.Series(labels).value_counts()
        tied = counts.index[counts == counts.max()].tolist()
        selected = max(tied, key=lambda label: probabilities[row, class_index[label]])
        result[row] = selected
        support[row] = float(counts[selected] / len(labels))
    return result, support


def vote_disagreement(label_arrays):
    result = np.zeros(len(label_arrays[0]), dtype=np.float32)
    for row in range(len(result)):
        values = [str(item[row]) for item in label_arrays]
        maximum = pd.Series(values).value_counts().max()
        result[row] = float(1.0 - maximum / len(values))
    return result


def scope_masks(adata, cfg):
    truth = adata.obs[cfg.label_key].astype(object).to_numpy()
    labelled = pd.notna(truth)
    original = adata.obs[ORIGINAL_DIAG_KEY].to_numpy(dtype=bool)
    return truth, {
        "test_full": labelled,
        "test_outside_original_diag10": labelled & ~original,
    }


def _boundary_from_labels(coords, labels, valid, k):
    result = np.zeros(len(labels), dtype=bool)
    index = np.flatnonzero(valid)
    if len(index) < 2:
        return result
    count = min(int(k) + 1, len(index))
    _, neighbors = cKDTree(coords[index]).query(coords[index], k=count)
    if np.asarray(neighbors).ndim == 1:
        neighbors = np.asarray(neighbors)[:, None]
    global_neighbors = index[np.asarray(neighbors)[:, 1:]]
    text = np.asarray(labels, dtype=object).astype(str)
    result[index] = np.any(text[global_neighbors] != text[index, None], axis=1)
    return result


def spatial_rows(adata, cfg, truth, masks, classifier, refined, base):
    coords = np.asarray(adata.obsm[cfg.spatial_key])[:, :2]
    rows = []
    for scope, mask in masks.items():
        truth_boundary = _boundary_from_labels(coords, truth, mask, cfg.boundary_k)
        index = np.flatnonzero(mask)
        count = min(cfg.boundary_k + 1, len(index))
        if count <= 1:
            continue
        _, neighbors = cKDTree(coords[index]).query(coords[index], k=count)
        neighbors = index[np.asarray(neighbors)[:, 1:]]
        for method, labels in (
            ("ground_truth", truth), ("classifier", classifier), ("refined", refined)
        ):
            text = np.asarray(labels, dtype=object).astype(str)
            disagreement = float(np.mean(text[index, None] != text[neighbors]))
            boundary = _boundary_from_labels(coords, labels, mask, cfg.boundary_k)
            rows.append({
                **base, "scope": scope, "method": method,
                "neighbor_disagreement_rate": disagreement,
                "boundary_f1_vs_ground_truth": (
                    1.0 if method == "ground_truth" else float(f1_score(
                        truth_boundary[mask], boundary[mask], zero_division=0
                    ))
                ),
            })
    return rows


def fold_consensus(paths, output_dir, cfg):
    runs = [ad.read_h5ad(path) for path in paths]
    reference = runs[0]
    for run in runs[1:]:
        if not reference.obs_names.equals(run.obs_names):
            raise ValueError("seed outputs have different spot order")
        if not reference.var_names.equals(run.var_names):
            raise ValueError("seed outputs have different gene order")
    fold = reference.uns[PROJECT_KEY]["fold"]
    global_classes = list(cfg.ordinal_labels)
    raw_runs, calibrated_runs, classifier_seed_labels, qaoa_seed_labels = [], [], [], []
    seeds, selected_genes = [], {}
    for run in runs:
        metadata = run.uns[PROJECT_KEY]
        local_classes = [str(item) for item in metadata["schema"]["classes"]]
        raw = expand_probabilities(
            run.obsm["loso_raw_probabilities"], local_classes, global_classes
        )
        calibrated = expand_probabilities(
            run.obsm["loso_calibrated_probabilities"], local_classes, global_classes
        )
        raw_runs.append(raw)
        calibrated_runs.append(calibrated)
        classifier_seed_labels.append(np.asarray(global_classes, dtype=object)[calibrated.argmax(1)])
        qaoa_seed_labels.append(run.obs["loso_qaoa_label"].astype(object).to_numpy())
        seed = int(metadata["seed"])
        seeds.append(seed)
        selected_genes[str(seed)] = [str(item) for item in metadata["fold"]["selected_genes"]]
    raw_probability = np.mean(np.stack(raw_runs), axis=0)
    calibrated_probability = np.mean(np.stack(calibrated_runs), axis=0)
    raw_probability /= raw_probability.sum(1, keepdims=True)
    calibrated_probability /= calibrated_probability.sum(1, keepdims=True)
    classifier = np.asarray(global_classes, dtype=object)[calibrated_probability.argmax(1)]
    refined, qaoa_vote_support = consensus_labels(
        qaoa_seed_labels, calibrated_probability, global_classes
    )
    class_index = {label: index for index, label in enumerate(global_classes)}
    refined_classifier_support = np.asarray([
        calibrated_probability[row, class_index[str(label)]]
        for row, label in enumerate(refined)
    ], dtype=np.float32)
    output = reference.copy()
    # Seed-specific artifacts remain in their own files.  Keep the fold artifact
    # unambiguous by removing inherited seed-42 prediction fields before adding
    # the three-seed consensus.
    inherited = [
        key for key in output.obs.columns
        if str(key).startswith("loso_") and key not in {ORIGINAL_DIAG_KEY, "loso_role"}
    ]
    if inherited:
        output.obs.drop(columns=inherited, inplace=True)
    for key in list(output.obsm.keys()):
        if str(key).startswith("loso_"):
            del output.obsm[key]
    output.obs["loso_consensus_classifier_label"] = pd.Categorical(
        classifier, categories=global_classes
    )
    output.obs["loso_consensus_qaoa_label"] = pd.Categorical(
        refined, categories=global_classes
    )
    output.obsm["loso_consensus_raw_probabilities"] = raw_probability.astype(np.float32)
    output.obsm["loso_consensus_calibrated_probabilities"] = calibrated_probability.astype(np.float32)
    for index, label in enumerate(global_classes):
        output.obs[f"loso_raw_probability_{safe_name(label)}"] = raw_probability[:, index]
        output.obs[f"loso_probability_{safe_name(label)}"] = calibrated_probability[:, index]
    for key, values in uncertainty_columns(calibrated_probability).items():
        output.obs[f"loso_{key}"] = values
    output.obs["loso_classifier_ensemble_variance"] = np.mean(
        np.var(np.stack(calibrated_runs), axis=0), axis=1
    ).astype(np.float32)
    output.obs["loso_classifier_seed_disagreement"] = vote_disagreement(classifier_seed_labels)
    output.obs["loso_qaoa_vote_disagreement"] = vote_disagreement(qaoa_seed_labels)
    output.obs["loso_qaoa_vote_support"] = qaoa_vote_support
    output.obs["loso_qaoa_classifier_support"] = refined_classifier_support
    output.obs["loso_qaoa_changed_label"] = refined != classifier
    output.obs["loso_qaoa_changed"] = pd.Categorical(
        np.where(refined != classifier, "changed", "unchanged"),
        categories=["unchanged", "changed"],
    )
    output.obs["loso_region"] = pd.Categorical(
        np.where(output.obs[ORIGINAL_DIAG_KEY].to_numpy(dtype=bool),
                 "original_diag10", "outside_original_diag10"),
        categories=["original_diag10", "outside_original_diag10"],
    )

    truth, masks = scope_masks(output, cfg)
    entropy = output.obs["loso_predictive_entropy_normalised"].to_numpy()
    confidence = output.obs["loso_max_probability"].to_numpy()
    boundary, distance, boundary_row = boundary_statistics(
        np.asarray(output.obsm[cfg.spatial_key]), truth, entropy, confidence,
        cfg.boundary_k,
    )
    output.obs["loso_ground_truth_boundary"] = boundary
    output.obs["loso_distance_to_ground_truth_boundary"] = distance
    metric_rows, layer_rows, calibration_rows, reliability_rows = [], [], [], []
    selective_rows = []
    base = {
        "fold_id": fold["fold_id"], "donor": fold["donor"],
        "test_section": fold["test_section"],
    }
    for scope, mask in masks.items():
        fit_counts = {
            label: sum(
                int(run.uns[PROJECT_KEY]["fold"].get("fit_class_counts", {}).get(label, 0))
                for run in runs
            )
            for label in global_classes
        }
        majority_label = max(global_classes, key=lambda label: fit_counts[label])
        majority_prediction = np.full(int(mask.sum()), majority_label, dtype=object)
        majority_scores = np.zeros((int(mask.sum()), len(global_classes)), dtype=float)
        majority_scores[:, global_classes.index(majority_label)] = 1.0
        row = {
            **base, "scope": scope,
            "n_train_fit_mean": float(np.mean([
                run.uns[PROJECT_KEY]["fold"]["n_fit"] for run in runs
            ])),
            **comparison_metrics(
                truth[mask].astype(str), classifier[mask], refined[mask],
                global_classes, calibrated_probability[mask],
            ),
        }
        row.update({
            f"majority_{key}": value for key, value in metric_set(
                truth[mask].astype(str), majority_prediction,
                majority_scores, global_classes,
            ).items()
        })
        row["training_majority_label"] = majority_label
        metric_rows.append(row)
        layer_rows.extend(per_class_metrics(
            truth[mask].astype(str), classifier[mask], refined[mask],
            global_classes, {**base, "scope": scope},
        ))
        for probability_type, probability in (
            ("raw", raw_probability), ("calibrated", calibrated_probability)
        ):
            values, bins = probability_metrics(
                truth[mask].astype(str), probability[mask],
                global_classes, cfg.ece_bins,
            )
            calibration_rows.append({
                **base, "scope": scope, "probability_type": probability_type,
                "n_test": int(mask.sum()), **values,
            })
            reliability_rows.extend([
                {**base, "scope": scope, "probability_type": probability_type, **item}
                for item in bins
            ])
        selective_rows.extend(selective_prediction_rows(
            truth[mask].astype(str), classifier[mask], refined[mask],
            confidence[mask], refined_classifier_support[mask],
            cfg.selective_coverages, {**base, "scope": scope},
        ))
    boundary_rows = [{**base, **boundary_row}]
    spatial_metric_rows = spatial_rows(
        output, cfg, truth, masks, classifier, refined, base
    )
    metadata = {
        "stage": "fold_three_seed_consensus" if len(seeds) == 3 else "fold_seed_consensus",
        "fold": fold, "seeds": seeds, "classes": global_classes,
        "selected_genes_by_seed": selected_genes,
        "hvg_source": "three non-test diag10 files only",
        "test_slice_used_for_training": False,
        "probability_semantics": (
            "Mean calibrated classifier probabilities across seeds. QAOA is a hard-label "
            "optimizer; its vote support is not a posterior probability."
        ),
        "hypotheses": {
            "H1": "cross-section generalisation",
            "H2": "QAOA improvement without test-label tuning",
            "H3": "quantitative value of calibrated probabilities",
        },
    }
    output.uns[PROJECT_KEY] = metadata
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(metric_rows), output_dir / "metrics.csv")
    atomic_csv(pd.DataFrame(layer_rows), output_dir / "per_layer_metrics.csv")
    atomic_csv(pd.DataFrame(calibration_rows), output_dir / "calibration_metrics.csv")
    atomic_csv(pd.DataFrame(reliability_rows), output_dir / "reliability_bins.csv")
    atomic_csv(pd.DataFrame(selective_rows), output_dir / "selective_prediction.csv")
    atomic_csv(pd.DataFrame(boundary_rows), output_dir / "boundary_uncertainty.csv")
    atomic_csv(pd.DataFrame(spatial_metric_rows), output_dir / "spatial_continuity.csv")
    h5ad_path = output_dir / "predictions.h5ad"
    atomic_h5ad(output, h5ad_path, cfg.h5ad_compression)
    coords = np.asarray(output.obsm[cfg.spatial_key])[:, :2]
    spot_frame = pd.DataFrame({
        "barcode": output.obs_names.astype(str), "donor": fold["donor"],
        "Section": fold["test_section"], "spatial1": coords[:, 0],
        "spatial2": coords[:, 1], "ground_truth": truth,
        "in_original_diag10": output.obs[ORIGINAL_DIAG_KEY].to_numpy(dtype=bool),
        "classifier_label": classifier, "refined_qaoa_label": refined,
        "max_probability": confidence,
        "probability_margin": output.obs["loso_probability_margin"].to_numpy(),
        "predictive_entropy": output.obs["loso_predictive_entropy"].to_numpy(),
        "predictive_entropy_normalised": entropy,
        "classifier_seed_disagreement": output.obs["loso_classifier_seed_disagreement"].to_numpy(),
        "qaoa_vote_support": qaoa_vote_support,
        "qaoa_classifier_support": refined_classifier_support,
        "qaoa_changed_label": refined != classifier,
        "ground_truth_boundary": boundary,
        "distance_to_ground_truth_boundary": distance,
    })
    for index, label in enumerate(global_classes):
        spot_frame[f"prob_{safe_name(label)}"] = calibrated_probability[:, index]
    atomic_csv_gzip(spot_frame, output_dir / "spot_probabilities.csv.gz")
    reliability_frame = pd.DataFrame(reliability_rows)
    selective_frame = pd.DataFrame(selective_rows)
    save_fold_figures(
        output, fold["fold_id"], output_dir / "figures", global_classes,
        reliability_frame, selective_frame, cfg,
    )
    return {
        "adata": output, "spot_frame": spot_frame,
        "metrics": metric_rows, "layers": layer_rows,
        "calibration": calibration_rows, "reliability": reliability_rows,
        "selective": selective_rows, "boundary": boundary_rows,
        "spatial": spatial_metric_rows, "metadata": metadata,
    }


def _safe_correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def expression_reproducibility(adata, metadata_by_section, cfg, output_dir):
    excluded = set()
    for metadata in metadata_by_section.values():
        for genes in metadata["selected_genes_by_seed"].values():
            excluded.update(map(str, genes))
    candidates = np.asarray([
        index for index, gene in enumerate(adata.var_names.astype(str))
        if gene not in excluded
    ], dtype=np.int64)
    if not len(candidates):
        raise RuntimeError("no non-HVG genes remain for independent expression evaluation")
    totals = np.asarray(adata.X.sum(axis=1)).ravel().astype(np.float64)
    candidate_matrix = _normalised_sparse(
        adata.X[:, candidates], totals, cfg.target_sum
    )
    mean = np.asarray(candidate_matrix.mean(axis=0)).ravel()
    mean_square = np.asarray(candidate_matrix.power(2).mean(axis=0)).ravel()
    variance = np.maximum(mean_square - np.square(mean), 0.0)
    order = np.lexsort((np.arange(len(variance)), -variance))
    chosen_local = order[: min(cfg.expression_eval_genes, len(order))]
    chosen = candidates[chosen_local]
    expression = candidate_matrix[:, chosen_local].toarray().astype(np.float32)
    sections = adata.obs[cfg.section_key].astype(str).to_numpy()
    donors = adata.obs[cfg.donor_key].astype(str).to_numpy()
    truth = adata.obs[cfg.label_key].astype(object).to_numpy()
    probabilities = np.asarray(
        adata.obsm["loso_consensus_calibrated_probabilities"], dtype=np.float64
    )
    classifier = adata.obs["loso_consensus_classifier_label"].astype(str).to_numpy()
    refined = adata.obs["loso_consensus_qaoa_label"].astype(str).to_numpy()
    classes = list(cfg.ordinal_labels)
    profiles = {}
    for section in pd.unique(sections):
        positions = np.flatnonzero(sections == section)
        baseline = expression[positions].mean(axis=0)
        present = {str(item) for item in truth[positions] if pd.notna(item)}
        for class_index, label in enumerate(classes):
            if label not in present:
                continue
            for method, weights in (
                ("soft_calibrated", probabilities[positions, class_index]),
                ("hard_classifier", (classifier[positions] == label).astype(float)),
                ("hard_refined", (refined[positions] == label).astype(float)),
            ):
                if weights.sum() <= 1e-9:
                    continue
                profile = np.average(expression[positions], axis=0, weights=weights) - baseline
                profiles[(section, label, method)] = profile
    rows = []
    for donor in pd.unique(donors):
        donor_sections = sorted(pd.unique(sections[donors == donor]))
        for first, second in combinations(donor_sections, 2):
            for label in classes:
                for method in ("soft_calibrated", "hard_classifier", "hard_refined"):
                    key_a, key_b = (first, label, method), (second, label, method)
                    if key_a not in profiles or key_b not in profiles:
                        continue
                    rows.append({
                        "donor": donor, "section_a": first, "section_b": second,
                        "layer": label, "method": method,
                        "correlation": _safe_correlation(profiles[key_a], profiles[key_b]),
                        "n_independent_genes": int(len(chosen)),
                        "section_distance": abs(int(first) - int(second)),
                        "adjacent_sections": abs(int(first) - int(second)) == 1,
                    })
    columns = [
        "donor", "section_a", "section_b", "layer", "method",
        "correlation", "n_independent_genes", "section_distance",
        "adjacent_sections",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    atomic_csv(frame, Path(output_dir) / "expression_reproducibility.csv")
    if frame.empty:
        summary = pd.DataFrame(columns=[
            "donor", "method", "mean_correlation", "sd_correlation", "comparisons"
        ])
    else:
        summary = frame.groupby(["donor", "method"], as_index=False).agg(
            mean_correlation=("correlation", "mean"),
            sd_correlation=("correlation", "std"), comparisons=("correlation", "count"),
        )
    atomic_csv(summary, Path(output_dir) / "expression_reproducibility_summary.csv")
    atomic_csv(
        pd.DataFrame({"gene": adata.var_names[chosen].astype(str)}),
        Path(output_dir) / "independent_expression_genes.csv",
    )
    return int(len(chosen))


def _paired_test(hypothesis, endpoint, differences, null_value=0.0):
    values = np.asarray(differences, dtype=float) - float(null_value)
    values = values[np.isfinite(values)]
    if not len(values):
        statistic = pvalue = np.nan
    elif np.all(np.abs(values) < 1e-15):
        statistic, pvalue = 0.0, 1.0
    else:
        result = wilcoxon(values, alternative="greater", zero_method="wilcox")
        statistic, pvalue = float(result.statistic), float(result.pvalue)
    return {
        "hypothesis": hypothesis, "endpoint": endpoint,
        "analysis_unit": "donor", "alternative": "median donor-level difference > 0",
        "n": int(len(values)),
        "mean_effect": float(np.mean(values)) if len(values) else np.nan,
        "median_effect": float(np.median(values)) if len(values) else np.nan,
        "wilcoxon_statistic": statistic, "p_value": pvalue,
    }


def hypothesis_tests(metric_frame, calibration_frame, boundary_frame, spatial_frame,
                     expression_frame):
    tests = []
    full = metric_frame[metric_frame["scope"] == "test_full"]
    full = full.groupby("donor", as_index=False).mean(numeric_only=True)
    tests.extend([
        _paired_test("H1", "classifier macro-F1 minus training-majority macro-F1",
                     full["classifier_F1"] - full["majority_F1"]),
        _paired_test("H1", "classifier accuracy minus training-majority accuracy",
                     full["classifier_Accuracy"] - full["majority_Accuracy"]),
        _paired_test("H1", "classifier ARI above zero", full["classifier_ARI"]),
        _paired_test("H2", "refined minus classifier ARI",
                     full["refined_ARI"] - full["classifier_ARI"]),
        _paired_test("H2", "refined minus classifier macro-F1",
                     full["refined_F1"] - full["classifier_F1"]),
    ])
    spatial_full = spatial_frame[spatial_frame["scope"] == "test_full"]
    spatial_pivot = spatial_full.pivot_table(
        index="donor", columns="method", values="neighbor_disagreement_rate"
    )
    if {"classifier", "refined"}.issubset(spatial_pivot.columns):
        tests.append(_paired_test(
            "H2", "classifier minus refined neighbor disagreement",
            spatial_pivot["classifier"] - spatial_pivot["refined"],
        ))
    calibrated = calibration_frame[
        (calibration_frame["scope"] == "test_full")
        & (calibration_frame["probability_type"] == "calibrated")
    ]
    calibrated = calibrated.groupby("donor", as_index=False).mean(numeric_only=True)
    boundary_donor = boundary_frame.groupby("donor", as_index=False).mean(numeric_only=True)
    tests.extend([
        _paired_test("H3", "error-detection AUROC above 0.5",
                     calibrated["error_detection_AUROC"], 0.5),
        _paired_test("H3", "boundary-detection AUROC above 0.5",
                     boundary_donor["boundary_detection_AUROC"], 0.5),
        _paired_test("H3", "boundary minus interior predictive entropy",
                     boundary_donor["boundary_entropy_mean"]
                     - boundary_donor["interior_entropy_mean"]),
    ])
    ece = calibration_frame[calibration_frame["scope"] == "test_full"].pivot_table(
        index="donor", columns="probability_type", values="ece"
    )
    if {"raw", "calibrated"}.issubset(ece.columns):
        tests.append(_paired_test(
            "H3", "raw minus calibrated ECE", ece["raw"] - ece["calibrated"]
        ))
    if not expression_frame.empty:
        pivot = expression_frame.pivot_table(
            index="donor", columns="method", values="correlation", aggfunc="mean",
        )
        if {"soft_calibrated", "hard_classifier"}.issubset(pivot.columns):
            tests.append(_paired_test(
                "H3", "soft minus hard classifier expression reproducibility",
                pivot["soft_calibrated"] - pivot["hard_classifier"],
            ))
        adjacent = expression_frame[expression_frame["adjacent_sections"]].pivot_table(
            index="donor", columns="method", values="correlation", aggfunc="mean",
        )
        if {"soft_calibrated", "hard_classifier"}.issubset(adjacent.columns):
            tests.append(_paired_test(
                "H3", "soft minus hard expression reproducibility in adjacent sections",
                adjacent["soft_calibrated"] - adjacent["hard_classifier"],
            ))
    frame = pd.DataFrame(tests)
    finite = frame["p_value"].notna()
    ordered = frame.loc[finite, "p_value"].sort_values()
    adjusted = pd.Series(np.nan, index=frame.index, dtype=float)
    running = 0.0
    total = len(ordered)
    for rank, (index, value) in enumerate(ordered.items()):
        running = max(running, min(1.0, float(value) * (total - rank)))
        adjusted.loc[index] = running
    frame["holm_adjusted_p"] = adjusted
    frame["supports_hypothesis_at_0.05"] = frame["holm_adjusted_p"] < 0.05
    return frame


def aggregate_metrics(adata, cfg):
    truth, masks = scope_masks(adata, cfg)
    classifier = adata.obs["loso_consensus_classifier_label"].astype(str).to_numpy()
    refined = adata.obs["loso_consensus_qaoa_label"].astype(str).to_numpy()
    probabilities = np.asarray(
        adata.obsm["loso_consensus_calibrated_probabilities"], dtype=np.float64
    )
    donors = adata.obs[cfg.donor_key].astype(str).to_numpy()
    rows, layers = [], []
    for scope, base_mask in masks.items():
        for aggregation, donor in [("overall", "all")] + [
            ("donor", item) for item in pd.unique(donors)
        ]:
            mask = base_mask if donor == "all" else base_mask & (donors == donor)
            base = {"aggregation": aggregation, "donor": donor, "scope": scope}
            rows.append({
                **base,
                **comparison_metrics(
                    truth[mask].astype(str), classifier[mask], refined[mask],
                    list(cfg.ordinal_labels), probabilities[mask],
                ),
            })
            layers.extend(per_class_metrics(
                truth[mask].astype(str), classifier[mask], refined[mask],
                list(cfg.ordinal_labels), base,
            ))
    return rows, layers


def fold_summary(metric_frame):
    id_columns = {
        "fold_id", "donor", "test_section", "scope", "n_train_fit_mean", "n_test"
    }
    metrics = [
        column for column in metric_frame.columns
        if column not in id_columns and pd.api.types.is_numeric_dtype(metric_frame[column])
    ]
    rows = []
    for scope, frame in metric_frame.groupby("scope"):
        for metric in metrics:
            rows.append({
                "scope": scope, "metric": metric, "n_folds": int(frame[metric].notna().sum()),
                "mean": float(frame[metric].mean()), "sd": float(frame[metric].std()),
                "min": float(frame[metric].min()), "max": float(frame[metric].max()),
            })
    return pd.DataFrame(rows)


def run(root, output_dir, donor_map, fold_indices, seeds, cfg):
    folds = all_folds(load_donor_map(donor_map))
    if fold_indices is not None:
        selected = set(map(int, fold_indices))
        folds = [fold for fold in folds if fold["fold_index"] in selected]
    if not folds:
        raise ValueError("no folds selected")
    root, output_dir = Path(root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for fold in folds:
        paths = [
            root / "folds" / fold["fold_id"] / f"seed{seed}" / "final_predictions.h5ad"
            for seed in seeds
        ]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        destination = output_dir / "folds" / fold["fold_id"]
        print(f"collecting {fold['fold_id']} seeds={seeds}", flush=True)
        results.append(fold_consensus(paths, destination, cfg))
    adatas = [item["adata"] for item in results]
    keys = [str(item["metadata"]["fold"]["test_section"]) for item in results]
    combined = ad.concat(
        adatas, axis=0, join="inner", merge="same", uns_merge=None,
        keys=keys, index_unique="::",
    )
    combined.obs[cfg.section_key] = pd.Categorical(combined.obs[cfg.section_key])
    combined.obs[cfg.donor_key] = pd.Categorical(combined.obs[cfg.donor_key])
    actual_hvg_by_fold = {
        item["metadata"]["fold"]["fold_id"]: sorted({
            len(genes)
            for genes in item["metadata"]["selected_genes_by_seed"].values()
        })
        for item in results
    }
    combined.uns[PROJECT_KEY] = {
        "stage": "strict_loso_out_of_fold_consensus",
        # AnnData cannot serialize a list of nested dictionaries.  Key the
        # metadata by fold id so every nested value is an HDF5-safe mapping.
        "folds": {
            item["metadata"]["fold"]["fold_id"]: item["metadata"]
            for item in results
        },
        "seeds": list(map(int, seeds)), "n_hvg_requested": int(cfg.n_hvg),
        "n_hvg_actual_by_fold": actual_hvg_by_fold,
        "test_slice_used_for_training": False,
        "evaluation_scopes": ["test_full", "test_outside_original_diag10"],
        "probability_semantics": (
            "Calibrated classifier probabilities are predictive probabilities. "
            "QAOA vote support and classifier support are not QAOA posteriors."
        ),
    }
    aggregate_rows, aggregate_layers = aggregate_metrics(combined, cfg)
    metric_frame = pd.DataFrame([row for item in results for row in item["metrics"]])
    atomic_csv(metric_frame, output_dir / "fold_metrics.csv")
    atomic_csv(metric_frame, output_dir / "final_per_section.csv")
    atomic_csv(fold_summary(metric_frame), output_dir / "fold_metrics_summary.csv")
    aggregate_frame = pd.DataFrame(aggregate_rows)
    atomic_csv(aggregate_frame, output_dir / "pooled_and_donor_metrics.csv")
    atomic_csv(aggregate_frame, output_dir / "final_metrics.csv")
    atomic_csv(
        pd.DataFrame([row for item in results for row in item["layers"]]),
        output_dir / "fold_per_layer_metrics.csv",
    )
    aggregate_layer_frame = pd.DataFrame(aggregate_layers)
    atomic_csv(aggregate_layer_frame, output_dir / "pooled_and_donor_per_layer.csv")
    atomic_csv(aggregate_layer_frame, output_dir / "final_per_layer.csv")
    collected_frames = {}
    for key, filename in (
        ("calibration", "calibration_metrics.csv"),
        ("reliability", "reliability_bins.csv"),
        ("selective", "selective_prediction.csv"),
        ("boundary", "boundary_uncertainty.csv"),
        ("spatial", "spatial_continuity.csv"),
    ):
        collected_frames[key] = pd.DataFrame([
            row for item in results for row in item[key]
        ])
        atomic_csv(collected_frames[key], output_dir / filename)
    all_spots = pd.concat([item["spot_frame"] for item in results], ignore_index=True)
    atomic_csv_gzip(all_spots, output_dir / "all_spot_probabilities.csv.gz")
    independent_count = expression_reproducibility(
        combined,
        {item["metadata"]["fold"]["test_section"]: item["metadata"] for item in results},
        cfg, output_dir,
    )
    expression_frame = pd.read_csv(output_dir / "expression_reproducibility.csv")
    hypothesis_frame = hypothesis_tests(
        metric_frame, collected_frames["calibration"], collected_frames["boundary"],
        collected_frames["spatial"], expression_frame,
    )
    atomic_csv(hypothesis_frame, output_dir / "hypothesis_tests.csv")
    atomic_json({
        "frozen_before_result_collection": True,
        "scope": "test_full is primary; test_outside_original_diag10 is comparability-only",
        "analysis_unit": "donor (three independent donors; folds are averaged within donor)",
        "multiplicity": "Holm adjustment across all reported one-sided Wilcoxon tests",
        "H1": {
            "claim": "Within-donor cross-section generalisation",
            "primary_endpoint": "classifier macro-F1 minus training-derived majority baseline",
            "secondary_endpoints": ["accuracy minus majority", "ARI above zero"],
        },
        "H2": {
            "claim": "Label-blind test-slice QAOA spatial optimisation improves prediction",
            "primary_endpoint": "refined minus classifier ARI",
            "secondary_endpoints": [
                "refined minus classifier macro-F1",
                "classifier minus refined spatial-neighbour disagreement",
            ],
        },
        "H3": {
            "claim": "Calibrated probabilities have quantitative utility",
            "primary_endpoint": "error-detection AUROC above 0.5",
            "secondary_endpoints": [
                "boundary-detection AUROC above 0.5",
                "boundary minus interior predictive entropy",
                "raw minus calibrated ECE",
                "soft minus hard independent-expression reproducibility",
            ],
        },
    }, output_dir / "hypothesis_definitions.json")
    combined.uns[PROJECT_KEY]["independent_expression_gene_count"] = independent_count
    combined.uns[PROJECT_KEY]["hypothesis_tests_file"] = "hypothesis_tests.csv"
    output = output_dir / "QuantumReuploadST_spatialLIBD_LOSO_HVG3000_OOF.h5ad"
    atomic_h5ad(combined, output, cfg.h5ad_compression)
    print(pd.DataFrame(aggregate_rows).to_string(index=False), flush=True)
    print(f"wrote {output}", flush=True)
    print(f"wrote {len(results)} fold outputs and {len(all_spots)} OOF spot rows", flush=True)


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=defaults.output_dir)
    parser.add_argument("--output-dir", default="results/final")
    parser.add_argument("--donor-map", default=defaults.donor_map_path)
    parser.add_argument("--fold-indices", nargs="*", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(
        arguments.root, arguments.output_dir, arguments.donor_map,
        arguments.fold_indices, arguments.seeds, Config(donor_map_path=arguments.donor_map),
    )
