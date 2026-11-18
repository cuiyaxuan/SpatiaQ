#!/usr/bin/env python3
"""Step 4: write every result of the model into one h5ad file (plus summary tables).

Model: spatial_q_hybrid classifier -> ordinal QUBO (k = 50) -> solved by QAOA.
One run = one training seed x one train fraction, named  s<seed>_t<percent>  (e.g. s42_t30).

h5ad contents (all cells of the input file, same order; cells outside a run are NaN / missing):
  obs  split_<run>                 train / test (or other) split of the layer-aware spatial holdout
       pred_classifier_<run>       layer predicted by the classifier (argmax)
       conf_classifier_<run>       classifier probability of that layer
       pred_qaoa_<run>             FINAL layer after QUBO smoothing solved by QAOA
       conf_qaoa_<run>             smoothed probability of that final layer
       changed_by_qaoa_<run>       True where the smoothing changed the classifier layer
       pred_qaoa_t<percent>        majority vote of pred_qaoa over the seeds (ties -> first seed)
       agreement_qaoa_t<percent>   share of seeds that agree with that vote
       conf_qaoa_t<percent>        seed-averaged smoothed probability of the voted layer
  obsm prob_classifier_<run>       classifier probabilities, columns = uns[...]['layers']
       prob_smoothed_<run>         probability of every layer AFTER the smoothing (conditional posterior of
                                   the QUBO at the QAOA solution: p_classifier(c) * exp(-lam sum_j W(c, y_j)))
       prob_qaoa_<run>             QAOA measurement probability of every layer (marginals of the circuit)
       prob_smoothed_t<percent>    prob_smoothed averaged over the seeds
  uns  quantum_layer_model         layers, runs, per-Section metrics, summary, per-layer scores,
                                   lambda selection, QAOA angles, settings
The expression matrix and all original obs / obsm / var are kept (--no-expression drops X).

Test-set metrics of every Section (as in the original pipeline, utils.compute_all_metrics):
  test_final_<m>    classifier (spatial_q_hybrid), PR-AUC from the classifier probabilities
  test_refined_<m>  QUBO smoothing solved by QAOA, PR-AUC from the calibrated smoothed probabilities
  m = ARI NMI AMI FMI Completeness Homogeneity Accuracy Precision Recall F1 MCC PR-AUC
  (Precision / Recall / F1 weighted, PR-AUC macro)
  test_metrics_by_section.csv      one row per seed x train fraction x Section
  test_metrics_by_run.csv          mean over Sections per seed x train fraction
  test_metrics_summary.csv         per train fraction: mean and sd over the seeds
  test_metrics_summary_mean.csv    per train fraction: the 24 means in the requested column order
  test_metrics_final_vs_refined.csv  refined - final per metric, Wilcoxon over Sections

  python step4_export_h5ad.py --out results/final
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from spatiaq.predictions_io import discover_runs, iter_sections, ratio_dirs, read_qaoa_labels, read_run_config
from spatiaq.metrics import METRIC_NAMES, compute_all_metrics
from spatiaq.qaoa_solver import log_softmax, probability_scores, tempered_probabilities
from spatiaq.qubo import DEFAULT_ORDER

TEMPERATURES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0,
                32.0, 40.0, 50.0, 64.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", default="results/train")
    parser.add_argument("--qaoa-dir", default="results/qaoa")
    parser.add_argument("--lambda-dir", default="results/lambda")
    parser.add_argument("--config", default="spatial_q_hybrid")
    parser.add_argument("--adata", default=None)
    parser.add_argument("--out", default="results/final")
    parser.add_argument("--name", default="SEAAD_MTG_MERFISH_quantum_layer_model.h5ad")
    parser.add_argument("--no-expression", action="store_true", help="do not copy the expression matrix X")
    return parser.parse_args()


def summarise(per_section):
    rows = []
    for (seed, fraction), block in per_section.groupby(["seed", "train_fraction"]):
        row = {"seed": seed, "train_fraction": fraction, "n_sections": len(block),
               "n_test": int(block["qaoa_n_test"].sum()),
               "qaoa_optimum_hit_rate": block["qaoa_optimum_hit_rate"].mean()}
        for stage in ("classifier", "qaoa"):
            row[f"{stage}_accuracy"] = block[f"{stage}_n_correct"].sum() / max(block[f"{stage}_n_test"].sum(), 1)
            for metric in ("macro_f1", "ari", "cross_layer_error_rate"):
                row[f"{stage}_{metric}_section_mean"] = block[f"{stage}_{metric}"].mean()
        weight = block["qaoa_n_test"].clip(lower=0)
        for stage in ("classifier", "smoothed", "smoothed_T1", "qaoa_measure"):  # probability quality, test cells pooled
            for metric in ("log_loss", "brier"):
                column = f"{stage}_{metric}"
                if column in block and block[column].notna().any():
                    ok = block[column].notna()
                    row[column] = float(np.average(block.loc[ok, column], weights=weight[ok] + 1e-12))
        rows.append(row)
    per_run = pd.DataFrame(rows)
    metrics = [c for c in per_run.columns if c not in ("seed", "train_fraction", "n_sections", "n_test")]
    summary = per_run.groupby("train_fraction")[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.insert(1, "n_seeds", per_run.groupby("train_fraction").size().values)
    tests = []
    from scipy.stats import wilcoxon

    seed_mean = per_section.groupby(["train_fraction", "Section"])[["classifier_accuracy", "qaoa_accuracy"]].mean()
    for fraction, block in seed_mean.groupby(level=0):
        diff = (block["qaoa_accuracy"] - block["classifier_accuracy"]).dropna().to_numpy()
        tests.append({"train_fraction": fraction, "n_sections": len(diff),
                      "qaoa_minus_classifier_pp_mean": 100 * diff.mean(),
                      "qaoa_minus_classifier_pp_median": 100 * np.median(diff),
                      "sections_improved": int(np.sum(diff > 0)), "sections_worse": int(np.sum(diff < 0)),
                      "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0})
    return per_run, summary, pd.DataFrame(tests)


TEST_COLUMNS = [f"test_{stage}_{m}" for stage in ("final", "refined") for m in METRIC_NAMES]


def test_metrics_row(e, refined_prob, temperature, donor_of):
    """Metrics of the test cells of one Section, as in the original pipeline.

    final   = spatial_q_hybrid classifier (argmax; PR-AUC from the classifier probabilities)
    refined = ordinal-QUBO smoothing (k = 50) solved by QAOA (PR-AUC from the calibrated smoothed probabilities)
    """
    test = e["test"] & np.array([t is not None and str(t) not in ("None", "nan") for t in e["truth"]])
    truth = np.asarray(e["truth"], dtype=object)[test]
    classes = list(e["classes"])
    cls_prob = e["classifier_prob"][test]
    final_pred = np.array(classes, dtype=object)[cls_prob.argmax(axis=1)]
    row = {"seed": int(e["seed"]), "train_fraction": round(float(e["fraction"]), 2),
           "test_fraction": round(1.0 - float(e["fraction"]), 2), "Section": e["section"],
           "donor": donor_of.get((int(e["seed"]), round(float(e["fraction"]), 4), e["section"]), "NA")}
    info = Path(e["directory"]) / f"{e['prefix']}_metrics.json"
    if info.exists():
        saved = json.loads(info.read_text())
        row.update({k: saved.get(k) for k in ("n_train", "n_test", "test_fraction_actual")})
    else:
        row["n_test"] = int(test.sum())
    final = compute_all_metrics(truth, final_pred, y_score=cls_prob, classes=classes)
    refined = compute_all_metrics(truth, np.asarray(e["qaoa_pred"], dtype=object)[test],
                                  y_score=refined_prob[test], classes=classes)
    for name in METRIC_NAMES:
        row[f"test_final_{name}"] = final.get(name, np.nan)
    for name in METRIC_NAMES:
        row[f"test_refined_{name}"] = refined.get(name, np.nan)
    row["refined_temperature"] = temperature
    return row


def summarise_test_metrics(by_section):
    """Per run (seed x fraction) means over Sections, then mean / std over seeds; paired final vs refined."""
    if by_section.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, empty
    by_run = by_section.groupby(["seed", "train_fraction"])[TEST_COLUMNS].mean().reset_index()
    by_run.insert(2, "n_sections", by_section.groupby(["seed", "train_fraction"]).size().values)
    grouped = by_run.groupby("train_fraction")
    summary = grouped[TEST_COLUMNS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.insert(1, "n_seeds", grouped.size().values)
    summary.insert(2, "n_sections", grouped["n_sections"].max().values)
    mean = grouped[TEST_COLUMNS].mean().reset_index()  # exactly the requested column order
    from scipy.stats import wilcoxon

    seed_mean = by_section.groupby(["train_fraction", "Section"])[TEST_COLUMNS].mean()
    rows = []
    for fraction, block in seed_mean.groupby(level=0):
        for name in METRIC_NAMES:
            final, refined = block[f"test_final_{name}"], block[f"test_refined_{name}"]
            ok = final.notna() & refined.notna()
            diff = (refined[ok] - final[ok]).to_numpy()
            rows.append({"train_fraction": fraction, "metric": name, "n_sections": int(ok.sum()),
                         "final_mean": float(final[ok].mean()), "refined_mean": float(refined[ok].mean()),
                         "refined_minus_final": float(diff.mean()) if len(diff) else np.nan,
                         "sections_refined_better": int(np.sum(diff > 0)),
                         "sections_refined_worse": int(np.sum(diff < 0)),
                         "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0})
    return by_run, summary, mean, pd.DataFrame(rows)


def choose_temperatures(entries, donor_of):
    """Cross-donor calibration of prob_smoothed (same donor folds as the lambda selection).

    The Sections of one donor fold get the temperature T that minimises the pooled test log-loss of the
    OTHER fold; p_T ~ p_1 ** (1 / T) keeps the argmax (the final layer) unchanged.
    """
    donors = sorted({str(d) for d in donor_of.values()})
    fold_of = {d: i % 2 for i, d in enumerate(donors)}
    rows, chosen = [], {}
    groups = {}
    for e in entries:
        e["fold"] = fold_of.get(str(donor_of.get((int(e["seed"]), round(float(e["fraction"]), 4), e["section"]),
                                                 "NA")), 0)
        groups.setdefault((e["seed"], e["fraction"]), []).append(e)
    for (seed, fraction), group in groups.items():
        for fold in sorted({e["fold"] for e in group}):
            tune = [e for e in group if e["fold"] != fold] or group  # one donor only: tune on all
            # Sections can have different layer sets (5 or 6 columns): accumulate per Section, never concatenate.
            parts = [(e["logp"][u], e["target"][u]) for e in tune
                     for u in [e["test"] & (e["target"] >= 0)] if u.any()]
            n_cells = sum(len(t) for _, t in parts)
            losses = []
            for temperature in TEMPERATURES:
                total = 0.0
                for logp, target in parts:
                    logq = log_softmax(logp / temperature)
                    total -= float(logq[np.arange(len(target)), target].sum())
                losses.append(total / n_cells if n_cells else np.nan)
            best = TEMPERATURES[int(np.nanargmin(losses))] if np.isfinite(losses).any() else 1.0
            for e in group:
                if e["fold"] == fold:
                    chosen[(seed, fraction, e["section"])] = best
            rows.append({"seed": seed, "train_fraction": fraction, "fold": fold, "temperature": best,
                         "tune_log_loss": float(np.nanmin(losses)) if np.isfinite(losses).any() else np.nan,
                         "tune_log_loss_T1": losses[TEMPERATURES.index(1.0)],
                         "n_tune_sections": len(tune), "n_sections": sum(e["fold"] == fold for e in group)})
    return chosen, pd.DataFrame(rows)


def layer_scores(records):
    """records: list of (seed, fraction, truth, classifier, qaoa) arrays of test cells."""
    pooled = {}
    for seed, fraction, truth, pred_c, pred_q in records:  # pool the test cells of all Sections of a run
        parts = pooled.setdefault((seed, fraction), ([], [], []))
        parts[0].append(truth)
        parts[1].append(pred_c)
        parts[2].append(pred_q)
    rows = []
    for (seed, fraction), (truth, pred_c, pred_q) in pooled.items():
        truth, pred_c, pred_q = (np.concatenate(x).astype(str) for x in (truth, pred_c, pred_q))
        for layer in sorted(set(truth)):
            for stage, pred in (("classifier", pred_c), ("qaoa", pred_q)):
                tp = int(np.sum((pred == layer) & (truth == layer)))
                n_pred, n_true = int(np.sum(pred == layer)), int(np.sum(truth == layer))
                precision = tp / n_pred if n_pred else np.nan
                recall = tp / n_true if n_true else np.nan
                f1 = 2 * tp / (n_pred + n_true) if n_pred + n_true else np.nan
                rows.append({"seed": seed, "train_fraction": fraction, "stage": stage, "layer": layer,
                             "support": n_true, "precision": precision, "recall": recall, "f1": f1})
    per_seed = pd.DataFrame(rows)
    mean = per_seed.groupby(["train_fraction", "stage", "layer"])[["support", "precision", "recall", "f1"]] \
        .mean().reset_index()
    return per_seed, mean


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = list(discover_runs([args.train_dir], [args.config], None))
    if not runs:
        raise SystemExit(f"no {args.config}_seed* runs in {args.train_dir}")
    cfg = read_run_config(runs[0][2])
    order = list(cfg.get("ordinal_labels", DEFAULT_ORDER))
    import anndata

    adata = anndata.read_h5ad(args.adata or cfg["resolved_adata_path"])
    if args.no_expression:
        adata = anndata.AnnData(obs=adata.obs.copy(), var=adata.var.copy(), obsm=dict(adata.obsm),
                                uns=dict(adata.uns))
    position = pd.Index(adata.obs_names.astype(str))
    n_obs = adata.n_obs
    label_key = cfg.get("label_key", "Layer annotation")

    sections = []
    for _, seed, run_dir in runs:
        for tag, fraction, directory in ratio_dirs(run_dir):
            for item in iter_sections(directory, label_key):
                item["directory"] = directory
                sections.append((seed, tag, fraction, item))
    seen_classes = {c for *_, item in sections for c in item["classes"]}
    layers = [c for c in order if c in seen_classes] + sorted(seen_classes - set(order))
    column = {c: i for i, c in enumerate(layers)}

    per_section = pd.concat([pd.read_csv(f) for f in sorted(Path(args.qaoa_dir).glob(f"per_section_{args.config}_seed*.csv"))],
                            ignore_index=True)
    per_section["Section"] = per_section["Section"].astype(str)
    per_section = per_section.assign(_f=per_section["train_fraction"].round(4)) \
        .drop_duplicates(["seed", "_f", "Section"], keep="last").drop(columns="_f").reset_index(drop=True)
    run_names, consensus, layer_records, smoothed_entries = [], {}, [], []
    store = {}
    truth_missing = label_key not in adata.obs  # keep the ground truth next to the predictions
    truth_values = np.full(n_obs, None, dtype=object) if truth_missing else None
    for seed, tag, fraction, item in sections:
        run = f"s{seed}_t{int(round(fraction * 100))}"
        if run not in store:
            run_names.append((run, seed, fraction))
            store[run] = {"split": np.full(n_obs, None, dtype=object), "cls": np.full(n_obs, None, dtype=object),
                          "conf": np.full(n_obs, np.nan, dtype=np.float32),
                          "qaoa": np.full(n_obs, None, dtype=object),
                          "prob": np.full((n_obs, len(layers)), np.nan, dtype=np.float32),
                          "prob_smoothed": np.full((n_obs, len(layers)), np.nan, dtype=np.float32),
                          "prob_qaoa": np.full((n_obs, len(layers)), np.nan, dtype=np.float32),
                          "has_prob": False}
        label_file = Path(args.qaoa_dir) / f"labels_{args.config}_seed{seed}" / f"{tag}_{item['prefix']}.csv.gz"
        if not label_file.exists():
            print(f"warning: no QAOA labels for {run} {item['section']}; skipped")
            continue
        final = read_qaoa_labels(label_file, item["cells"])  # same order as item["cells"]
        idx = position.get_indexer(pd.Index(item["cells"].astype(str)))
        if (idx < 0).any():
            raise SystemExit(f"{item['section']}: {int((idx < 0).sum())} cells not found in the h5ad")
        probabilities = item["probabilities"]
        names = np.array(item["classes"], dtype=object)
        top = probabilities.argmax(axis=1)
        s = store[run]
        if truth_missing:
            truth_values[idx] = item["truth"]
        s["split"][idx] = item["split"]
        s["cls"][idx] = names[top]
        s["conf"][idx] = probabilities[np.arange(len(top)), top]
        s["qaoa"][idx] = final.reindex(pd.Index(item["cells"].astype(str))).to_numpy()
        cols = [column[c] for c in item["classes"]]
        s["prob"][idx] = 0.0  # layers absent from this Section get probability 0
        s["prob"][np.ix_(idx, cols)] = probabilities
        prob_file = label_file.with_name(label_file.name.replace(".csv.gz", "_prob.npz"))
        if prob_file.exists():
            saved = np.load(prob_file, allow_pickle=False)
            sidx = position.get_indexer(pd.Index(saved["cells"].astype(str)))
            scols = [column[str(c)] for c in saved["classes"]]
            if (sidx < 0).any():
                raise SystemExit(f"{prob_file}: cells not found in the h5ad")
            s["prob_qaoa"][sidx] = 0.0
            s["prob_qaoa"][np.ix_(sidx, scols)] = saved["prob_qaoa"]
            s["has_prob"] = True
            if "logp_smoothed" in saved.files:
                logp = saved["logp_smoothed"].astype(np.float64)
            else:  # file written by an older step 3
                logp = np.log(np.clip(saved["prob_smoothed"].astype(np.float64), 1e-30, None))
            order_in_item = pd.Index(item["cells"].astype(str)).get_indexer(pd.Index(saved["cells"].astype(str)))
            truth_saved = np.asarray(item["truth"], dtype=object)[order_in_item]
            class_index = {str(c): i for i, c in enumerate(saved["classes"])}
            smoothed_entries.append({
                "run": run, "seed": seed, "fraction": fraction, "section": str(item["section"]),
                "rows": sidx, "cols": scols, "logp": logp, "classes": [str(c) for c in saved["classes"]],
                "test": np.asarray(item["split"], dtype=object)[order_in_item] == "test",
                "target": np.array([class_index.get(str(t), -1) for t in truth_saved]),
                "truth": truth_saved, "directory": item["directory"], "prefix": item["prefix"],
                "classifier_prob": probabilities[order_in_item][:, [item["classes"].index(str(c))
                                                                   for c in saved["classes"]]],
                "qaoa_pred": final.reindex(pd.Index(saved["cells"].astype(str))).to_numpy().astype(object)})
        else:
            print(f"warning: no probability file for {run} {item['section']} (run step 3 with --resume)")
        test = item["split"] == "test"
        truth = np.array([str(t) for t in item["truth"][test]], dtype=object)
        keep = np.array([t not in (None, "None", "nan") for t in item["truth"][test]])
        layer_records.append((seed, fraction, truth[keep], names[top][test][keep],
                              s["qaoa"][idx][test][keep].astype(object)))

    donor_of = {(int(r.seed), round(float(r.train_fraction), 4), str(r.Section)): str(r.donor)
                for r in per_section.itertuples()}
    temperature_of, temperature_table = choose_temperatures(smoothed_entries, donor_of)
    calibration, test_rows = [], []
    for e in smoothed_entries:
        temperature = temperature_of[(e["seed"], e["fraction"], e["section"])]
        prob = tempered_probabilities(e["logp"], temperature)
        s = store[e["run"]]
        s["prob_smoothed"][e["rows"]] = 0.0
        s["prob_smoothed"][np.ix_(e["rows"], e["cols"])] = prob
        names = np.array(e["classes"] + ["__none__"], dtype=object)
        truth = names[e["target"][e["test"]]]
        row = {"seed": e["seed"], "train_fraction": e["fraction"], "Section": e["section"],
               "smoothed_temperature": temperature}
        for key, value in probability_scores(truth, e["classes"], prob[e["test"]]).items():
            row[f"smoothed_{key}"] = value
        calibration.append(row)
        test_rows.append(test_metrics_row(e, prob, temperature, donor_of))
    if calibration:
        calibration = pd.DataFrame(calibration)
        per_section["Section"] = per_section["Section"].astype(str)
        per_section = per_section.drop(columns=[c for c in calibration.columns
                                                if c not in ("seed", "train_fraction", "Section")
                                                and c in per_section.columns])
        per_section["_f"] = per_section["train_fraction"].round(4)
        calibration["_f"] = calibration["train_fraction"].round(4)
        per_section = per_section.merge(calibration.drop(columns="train_fraction"), on=["seed", "_f", "Section"],
                                        how="left").drop(columns="_f")
    del smoothed_entries

    if truth_missing:
        adata.obs[label_key] = pd.Categorical(truth_values, categories=layers)
    for run, seed, fraction in run_names:
        s = store[run]
        adata.obs[f"split_{run}"] = pd.Categorical(s["split"])
        adata.obs[f"pred_classifier_{run}"] = pd.Categorical(s["cls"], categories=layers)
        adata.obs[f"conf_classifier_{run}"] = s["conf"]
        adata.obs[f"pred_qaoa_{run}"] = pd.Categorical(s["qaoa"], categories=layers)
        changed = np.where(pd.isna(s["qaoa"]), np.nan, (s["qaoa"] != s["cls"]).astype(float))
        adata.obs[f"changed_by_qaoa_{run}"] = changed.astype(np.float32)  # 1 = changed, 0 = kept, NaN = not in run
        adata.obsm[f"prob_classifier_{run}"] = s["prob"]
        if s["has_prob"]:
            adata.obsm[f"prob_smoothed_{run}"] = s["prob_smoothed"]
            adata.obsm[f"prob_qaoa_{run}"] = s["prob_qaoa"]
            final_index = pd.Categorical(s["qaoa"], categories=layers).codes
            conf = np.full(n_obs, np.nan, dtype=np.float32)
            ok = final_index >= 0
            conf[ok] = s["prob_smoothed"][np.flatnonzero(ok), final_index[ok]]
            adata.obs[f"conf_qaoa_{run}"] = conf
        consensus.setdefault(int(round(fraction * 100)), []).append(run)
    for percent, members in consensus.items():
        votes = np.stack([store[r]["qaoa"] for r in members], axis=1)
        counts = np.stack([(votes == layer).sum(axis=1) for layer in layers], axis=1).astype(float)
        first = np.stack([votes[:, 0] == layer for layer in layers], axis=1)
        winner = np.argmax(counts + 0.5 * first, axis=1)  # ties -> the first seed's label
        present = counts.sum(axis=1) > 0
        majority = np.where(present, np.array(layers, dtype=object)[winner], None)
        agreement = np.where(present, counts[np.arange(n_obs), winner] / len(members), np.nan).astype(np.float32)
        adata.obs[f"pred_qaoa_t{percent}"] = pd.Categorical(majority, categories=layers)
        adata.obs[f"agreement_qaoa_t{percent}"] = agreement
        with_prob = [r for r in members if store[r]["has_prob"]]
        if with_prob:
            stack = np.stack([store[r]["prob_smoothed"] for r in with_prob], axis=0)
            seen = np.isfinite(stack).any(axis=2)  # cells present in each seed's run
            mean = np.where(seen.any(axis=0)[:, None],
                            np.nansum(stack, axis=0) / np.maximum(seen.sum(axis=0), 1)[:, None], np.nan)
            mean = mean.astype(np.float32)
            adata.obsm[f"prob_smoothed_t{percent}"] = mean
            conf = np.full(n_obs, np.nan, dtype=np.float32)
            conf[present] = mean[np.flatnonzero(present), winner[present]]
            adata.obs[f"conf_qaoa_t{percent}"] = conf

    per_run, summary, tests = summarise(per_section)
    test_by_section = pd.DataFrame(test_rows)
    test_by_run, test_summary, test_summary_mean, test_compare = summarise_test_metrics(test_by_section)
    layers_per_seed, layers_mean = layer_scores(layer_records)
    lam_files = sorted(Path(args.lambda_dir).glob(f"lambda_selection_{args.config}_seed*.csv"))
    lam = pd.concat([pd.read_csv(f).assign(seed=int(re.search(r"_seed(\d+)", f.stem).group(1)))
                     for f in lam_files], ignore_index=True) if lam_files else pd.DataFrame()
    angles = {f.stem: json.loads(f.read_text()) for f in sorted(Path(args.qaoa_dir).glob("qaoa_angles_*.json"))}
    settings = {"classifier": cfg, "qubo": {"k": 50, "lambda_selection": "cross-donor, grid 0.25..8 x w2 1,3"},
                "qaoa": {"block_size": 3, "depth": 3, "shots": 16, "sweeps": 3, "angles": "robust, transferred"},
                "probabilities": {
                    "prob_classifier": "softmax of the spatial_q_hybrid classifier",
                    "prob_smoothed": "calibrated conditional posterior of the QUBO at the QAOA solution: "
                                     "p_i(c) ~ [p_classifier_i(c) * exp(-lam_eff * sum_j W(c, y_j))] ** (1/T), "
                                     "j = kNN neighbours, T chosen across donors (temperature_selection)",
                    "prob_qaoa": "QAOA measurement marginals: each block prepared with the transferred angles, "
                                 "neighbours fixed to the final labels",
                    "prob_smoothed_t": "prob_smoothed averaged over the seeds"}}

    def clean(frame):
        frame = frame.copy()
        for c in frame.columns:
            if frame[c].dtype == object:
                frame[c] = frame[c].astype(str)
        return frame.reset_index(drop=True)

    adata.uns["quantum_layer_model"] = {
        "description": "spatial_q_hybrid classifier -> ordinal QUBO spatial smoothing (k=50) solved by QAOA",
        "layers": list(layers),
        "runs": clean(pd.DataFrame(run_names, columns=["run", "seed", "train_fraction"])),
        "per_section_metrics": clean(per_section),
        "per_run": clean(per_run),
        "summary": clean(summary),
        "paired_test_qaoa_vs_classifier": clean(tests),
        "per_layer": clean(layers_mean),
        **({"lambda_selection": clean(lam)} if len(lam) else {}),
        "test_metrics_by_section": clean(test_by_section),
        "test_metrics_by_run": clean(test_by_run),
        "test_metrics_summary": clean(test_summary),
        "test_metrics_final_vs_refined": clean(test_compare),
        **({"temperature_selection": clean(temperature_table)} if len(temperature_table) else {}),
        "qaoa_angles_json": json.dumps(angles),
        "settings_json": json.dumps(settings, default=str),
    }
    for frame, filename in ((test_by_section, "test_metrics_by_section.csv"), (test_by_run, "test_metrics_by_run.csv"),
                            (test_summary, "test_metrics_summary.csv"),
                            (test_summary_mean, "test_metrics_summary_mean.csv"),
                            (test_compare, "test_metrics_final_vs_refined.csv"),
                            (per_section, "per_section_metrics.csv"), (per_run, "per_run.csv"),
                            (summary, "summary.csv"), (tests, "paired_test_qaoa_vs_classifier.csv"),
                            (layers_mean, "per_layer.csv"), (layers_per_seed, "per_layer_per_seed.csv"),
                            (lam, "lambda_selection.csv"), (temperature_table, "temperature_selection.csv")):
        frame.to_csv(out / filename, index=False)
    path = out / args.name
    adata.write_h5ad(path, compression="gzip")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(4).to_string(index=False))
        print(tests.round(5).to_string(index=False))
    print(f"wrote {path} ({adata.n_obs} cells, {len(run_names)} runs) and the csv tables in {out}")


if __name__ == "__main__":
    main()
