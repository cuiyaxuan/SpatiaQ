#!/usr/bin/env python3
"""Step 3: whole-Section ordinal-QUBO smoothing solved by QAOA.

For every Section of one run (seed) and every train fraction:
  * the QUBO uses the (lambda, w2) chosen for that Section in step 2 and k = 50 neighbours;
  * QAOA angles (depth 3, one set per block size) are trained once per train fraction and class set
    on blocks of several Sections (no labels used) and transferred to every block;
  * block-coordinate descent with QAOA samples (blocks of <= 3 cells, 16 shots, 3 sweeps).

Outputs (results/qaoa/):
  per_section_<config>_seed<N>[_t<pct>].csv      metrics of the classifier output and of the final labels
  labels_<config>_seed<N>/<tag>_<section>.csv.gz   final label of EVERY cell of the Section
  labels_<config>_seed<N>/<tag>_<section>_prob.npz per-cell layer probabilities of EVERY cell:
        logp_smoothed  log of the conditional posterior of the QUBO at the QAOA solution (T = 1)
                       p_i(c) ~ p_classifier_i(c) * exp(-lam * sum_j W(c, y_j));
                       step 4 calibrates it with a temperature chosen across donors
        prob_qaoa      QAOA measurement marginals (each block prepared with the transferred angles,
                       neighbours fixed to the final labels)
  qaoa_angles_<config>_seed<N>.json     the transferred angles
Each Section is written as soon as it is done; --resume skips finished Sections (Sections finished by an
older version without the _prob.npz file get only their probabilities computed, with the saved angles).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatiaq.predictions_io import discover_runs, iter_sections, ratio_dirs, read_qaoa_labels, read_run_config
from spatiaq.qaoa_solver import (SectionData, angles_to_json, partition, probability_scores, qaoa_descent,
                         qaoa_marginals, smoothed_log_probabilities, tempered_probabilities,
                         train_angles)
from spatiaq.qubo import DEFAULT_ORDER, energy, score
from step2_select_lambda import run_suffix


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", default="results/train")
    parser.add_argument("--lambda-dir", default="results/lambda")
    parser.add_argument("--config", default="spatial_q_hybrid")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ratios", nargs="*", type=float, default=None)
    parser.add_argument("--adata", default=None)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--shots", type=int, default=16)
    parser.add_argument("--sweeps", type=int, default=3)
    parser.add_argument("--angle-sections", type=int, default=8)
    parser.add_argument("--max-sections", type=int, default=0, help="0 = all (smoke tests use a few)")
    parser.add_argument("--out", default="results/qaoa")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = list(discover_runs([args.train_dir], [args.config], [args.seed]))
    if not runs:
        raise SystemExit(f"{args.config}_seed{args.seed} not found in {args.train_dir}")
    config, seed, run_dir = runs[0]
    name = f"{config}_seed{seed}"
    suffix = run_suffix(args.ratios)  # one output file per job when the train fractions run in parallel
    cfg = read_run_config(run_dir)
    order = cfg.get("ordinal_labels", DEFAULT_ORDER)
    ranks_of = {str(label): i for i, label in enumerate(order)}
    lambda_files = sorted(Path(args.lambda_dir).glob(f"lambda_selection_{name}.csv")) + \
        sorted(Path(args.lambda_dir).glob(f"lambda_selection_{name}_t*.csv"))
    if not lambda_files:
        raise SystemExit(f"no lambda_selection_{name}*.csv in {args.lambda_dir} (run step 2 first)")
    table = pd.concat([pd.read_csv(f) for f in lambda_files], ignore_index=True)
    lam_of = {(round(float(f), 2), str(s)): (float(l), float(w))
              for f, s, l, w in zip(table["train_fraction"], table["Section"], table["lam_eff"], table["w2"])}
    import anndata

    adata = anndata.read_h5ad(args.adata or cfg["resolved_adata_path"])
    rng = np.random.default_rng(seed)
    csv_path = out / f"per_section_{name}{suffix}.csv"
    rows, done = [], set()
    if args.resume and csv_path.exists():
        rows = pd.read_csv(csv_path).to_dict("records")
        done = {(round(float(r["train_fraction"]), 2), str(r["Section"])) for r in rows}
        print(f"resume: {len(done)} Sections already done")
    label_dir = out / f"labels_{name}"
    label_dir.mkdir(exist_ok=True)
    angles_path = out / f"qaoa_angles_{name}{suffix}.json"
    angle_log = json.loads(angles_path.read_text()) if args.resume and angles_path.exists() else {}

    for tag, fraction, directory in ratio_dirs(run_dir, args.ratios):
        items = list(iter_sections(directory, cfg.get("label_key", "Layer annotation")))
        if args.max_sections:
            items = items[: args.max_sections]

        def finished(item):
            return (round(float(fraction), 2), str(item["section"])) in done

        def prob_file(item):
            return label_dir / f"{tag}_{item['prefix']}_prob.npz"

        if all(finished(it) and prob_file(it).exists() for it in items):
            print(f"{name} {tag}: all Sections done")
            continue

        def make(item):
            lam, w2 = lam_of[(round(float(fraction), 2), str(item["section"]))]
            return SectionData(item, adata, cfg, order, args.k, lam, w2, seed=seed)

        cache = {}

        def prepare(item):
            if item["section"] not in cache:
                cache[item["section"]] = make(item)
            return cache[item["section"]]

        by_key = {}
        for item in items:
            by_key.setdefault(tuple(item["classes"]), []).append(item)
        angles, used = {}, set()
        for key, group in by_key.items():
            saved = angle_log.get(tag, {}).get("|".join(key))
            if saved is not None:  # resume: keep the angles the finished Sections were solved with
                angles[key] = {int(size): np.asarray(v, dtype=float) for size, v in saved["angles"].items()}
                used |= set(saved.get("trained_on", [])) | set(saved.get("validated_on", []))
                print(f"{name} {tag}: reuse saved angles for {len(key)} layers", flush=True)
                continue
            started = time.time()
            angles[key], log = train_angles(group, prepare, args.block_size, args.depth, args.shots, rng,
                                            angle_sections=args.angle_sections)
            used |= set(log["trained_on"]) | set(log["validated_on"])
            angle_log.setdefault(tag, {})["|".join(key)] = angles_to_json(angles[key], log)
            print(f"{name} {tag}: angles for {len(key)} layers trained in {time.time() - started:.0f}s", flush=True)
        angles_path.write_text(json.dumps(angle_log, indent=1))
        cache.clear()

        for item in items:
            if finished(item) and prob_file(item).exists():
                continue
            started = time.time()
            data = make(item)
            blocks = partition(data.graph, args.block_size, rng)
            names = np.array(data.classes, dtype=object)
            label_file = label_dir / f"{tag}_{item['prefix']}.csv.gz"
            backfill = finished(item) and label_file.exists()
            if backfill:  # finished by an older version: only add the probabilities
                saved = read_qaoa_labels(label_file, item["cells"])
                index = {c: i for i, c in enumerate(data.classes)}
                final = np.array([index[c] for c in saved])
            else:
                final, hit, hit_sizes = qaoa_descent(data.start, blocks, data, angles[data.key], args.sweeps,
                                                     args.shots, rng)
            logp_smoothed = smoothed_log_probabilities(data, final)
            prob_smoothed = tempered_probabilities(logp_smoothed, 1.0)
            prob_qaoa = qaoa_marginals(data, final, blocks, angles[data.key])
            test = np.flatnonzero(item["split"] == "test")
            truth = item["truth"][test].astype(object)
            prob_row = {"smoothed_prob_argmax_is_final": float(np.mean(prob_smoothed.argmax(axis=1) == final)),
                        "qaoa_prob_argmax_is_final": float(np.mean(prob_qaoa.argmax(axis=1) == final))}
            for prefix, prob in (("classifier", item["probabilities"]), ("smoothed_T1", prob_smoothed),
                                 ("qaoa_measure", prob_qaoa)):
                for key, value in probability_scores(truth, data.classes, prob[test]).items():
                    prob_row[f"{prefix}_{key}"] = value
            np.savez_compressed(prob_file(item), cells=np.asarray(item["cells"]).astype(str),
                                classes=np.asarray(data.classes).astype(str), final=final.astype(np.int16),
                                logp_smoothed=logp_smoothed, prob_qaoa=prob_qaoa)
            if backfill:
                for row in rows:
                    if (round(float(row["train_fraction"]), 2), str(row["Section"])) == \
                            (round(float(fraction), 2), str(item["section"])):
                        row.update(prob_row)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"{name} {tag} {item['section']}: probabilities added {time.time() - started:.0f}s", flush=True)
                continue
            row = {"config": config, "seed": seed, "train_fraction": fraction, "Section": item["section"],
                   "donor": data.donor, "n_cells": len(final), "n_layers": len(data.classes),
                   "lam_eff": data.lam, "w2": data.w2, "n_blocks": len(blocks),
                   "qaoa_optimum_hit_rate": hit, "angles_trained_on_section": item["section"] in used,
                   "energy_classifier": energy(data.unary, data.graph, data.weights, data.lam, data.start),
                   "energy_qaoa": energy(data.unary, data.graph, data.weights, data.lam, final),
                   "changed_cells": int(np.sum(final != data.start)), "seconds": time.time() - started}
            for size, value in hit_sizes.items():
                row[f"hit_rate_block_size{size}"] = value
            for prefix, labels in (("classifier", data.start), ("qaoa", final)):
                for key, value in score(truth, names[labels][test], ranks_of).items():
                    row[f"{prefix}_{key}"] = value
            row.update(prob_row)
            rows.append(row)
            pd.DataFrame({"cell": item["cells"], "qaoa": names[final]}).to_csv(label_file, index=False)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"{name} {tag} {item['section']}: cells={len(final)} hit={hit:.3f} "
                  f"acc {row['classifier_accuracy']:.4f} -> {row['qaoa_accuracy']:.4f} "
                  f"logloss {row['classifier_log_loss']:.3f} -> {row['smoothed_T1_log_loss']:.3f} "
                  f"{row['seconds']:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
