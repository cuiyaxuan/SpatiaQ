#!/usr/bin/env python3
"""Step 5: figures of the final results (PNG).

Spatial maps with sc.pl.spatial, one folder per Section (results/figures/spatial/<Section>/):
  <Section>_original.png                       ground-truth layers
  <Section>_train<pct>_split.png               train / test split of that train fraction
  <Section>_train<pct>_s<seed>_classified.png  ground truth | classifier (final) | QUBO + QAOA (refined),
                                               titles give the test Accuracy / ARI of the Section
and the metric curves (results/figures/):
  test_metrics_vs_train_fraction.png           the 12 test metrics, final vs refined, mean +- sd over seeds

Every layer has the same colour in every figure.

  python step5_plots.py                                  # seed 42, all train fractions, all Sections
  python step5_plots.py --seeds 42 43 44 --fractions 10 30
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from spatiaq.metrics import METRIC_NAMES  # noqa: E402

# Categorical colours in a fixed order (adjacent layers get adjacent slots, which are the validated pairs).
LAYER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SPLIT_COLORS = {"train": "#eb6834", "test": "#2a78d6", "unlabeled": "#c3c2b7"}
NA_COLOR = "#e6e5e0"
STAGE_COLORS = {"final": "#2a78d6", "refined": "#eb6834"}
STAGE_NAMES = {"final": "Classifier (final)", "refined": "QUBO + QAOA (refined)"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5ad", default="results/final/SEAAD_MTG_MERFISH_quantum_layer_model.h5ad")
    parser.add_argument("--metrics-dir", default="results/final", help="folder with test_metrics_*.csv")
    parser.add_argument("--out", default="results/figures")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="default: the first seed")
    parser.add_argument("--fractions", nargs="*", type=int, default=None, help="train %% (default: all)")
    parser.add_argument("--sections", nargs="*", default=None, help="default: all Sections")
    parser.add_argument("--spot-size", type=float, default=150.0, help="as in the original pipeline")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--skip-existing", action="store_true", help="do not redraw PNGs that exist")
    return parser.parse_args()


def safe(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def load(path):
    """obs + spatial coordinates of the final h5ad (the expression matrix is not needed)."""
    import anndata

    full = anndata.read_h5ad(path, backed="r")
    obs = full.obs.copy()
    coords = np.asarray(full.obsm["spatial"])[:, :2].astype(np.float32)
    uns = full.uns["quantum_layer_model"]
    layers = [str(x) for x in uns["layers"]]
    settings = json.loads(uns["settings_json"]) if "settings_json" in uns else {}
    if getattr(full, "file", None) is not None:
        try:
            full.file.close()
        except Exception:  # pragma: no cover
            pass
    return obs, coords, layers, settings.get("classifier", {})


def section_adata(obs, coords, mask, columns, layers):
    import anndata

    sub = obs.loc[mask, columns].copy()
    uns = {}
    for column in columns:
        if column.startswith("split_"):
            values = sub[column].astype(object).where(sub[column].notna(), "unlabeled").astype(str)
            values = values.replace({"nan": "unlabeled", "None": "unlabeled", "other": "unlabeled"})
            cats = [c for c in SPLIT_COLORS if c in set(values)] + sorted(set(values) - set(SPLIT_COLORS))
            sub[column] = pd.Categorical(values, categories=cats)
            uns[f"{column}_colors"] = [SPLIT_COLORS.get(c, "#7f7f7f") for c in cats]
        else:
            values = sub[column].astype(object).where(sub[column].notna(), None)
            values = values.map(lambda v: None if v is None or str(v) in ("nan", "None", "") else str(v))
            extra = sorted({v for v in values.dropna()} - set(layers))
            cats = [c for c in layers if c in set(values.dropna())] + extra
            sub[column] = pd.Categorical(values, categories=cats)
            palette = {c: LAYER_COLORS[i % len(LAYER_COLORS)] for i, c in enumerate(layers + extra)}
            uns[f"{column}_colors"] = [palette[c] for c in cats]
    adata = anndata.AnnData(X=np.zeros((int(mask.sum()), 1), dtype=np.float32), obs=sub,
                            obsm={"spatial": coords[mask]})
    adata.uns.update(uns)
    return adata


def draw(adata, colors, titles, path, spot_size, dpi):
    import scanpy as sc

    plt.close("all")
    sc.pl.spatial(adata, color=colors, title=titles, spot_size=spot_size, ncols=len(colors),
                  na_color=NA_COLOR, frameon=False, show=False, wspace=0.35)
    fig = plt.gcf()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.png")
    fig.savefig(temp, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    temp.replace(path)


def metric_text(metrics, seed, pct, section, stage):
    if metrics is None:
        return ""
    row = metrics[(metrics["seed"] == seed) & (metrics["train_pct"] == pct) & (metrics["Section"] == section)]
    if row.empty:
        return ""
    row = row.iloc[0]
    return (f"\ntest Acc {row[f'test_{stage}_Accuracy']:.3f} | "
            f"ARI {row[f'test_{stage}_ARI']:.3f}")


def plot_metric_curves(by_run, path, dpi):
    """12 small multiples: test metric vs train %, final vs refined (mean +- sd over seeds)."""
    by_run = by_run.copy()
    by_run["train_pct"] = (by_run["train_fraction"] * 100).round().astype(int)
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True)
    for ax, name in zip(axes.ravel(), METRIC_NAMES):
        for stage in ("final", "refined"):
            column = f"test_{stage}_{name}"
            stats = by_run.groupby("train_pct")[column].agg(["mean", "std"]).reset_index()
            x, y, sd = stats["train_pct"], stats["mean"], stats["std"].fillna(0.0)
            color = STAGE_COLORS[stage]
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.2, label=STAGE_NAMES[stage])
        ax.set_title(name, fontsize=11, color="#0b0b0b")
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b4b2a9")
        ax.tick_params(colors="#52514e", labelsize=9)
        ax.set_xticks(sorted(by_run["train_pct"].unique()))
    for ax in axes[-1]:
        ax.set_xlabel("training cells (%)", color="#52514e")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Test metrics vs training fraction (mean ± sd over seeds; each seed = mean over Sections)",
                 y=1.035, fontsize=12, color="#0b0b0b")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_dir) / "test_metrics_by_section.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else None
    if metrics is not None:
        metrics["Section"] = metrics["Section"].astype(str)
        metrics["train_pct"] = (metrics["train_fraction"] * 100).round().astype(int)
    by_run_path = Path(args.metrics_dir) / "test_metrics_by_run.csv"
    if by_run_path.exists():
        plot_metric_curves(pd.read_csv(by_run_path), out / "test_metrics_vs_train_fraction.png", args.dpi)
        print(f"wrote {out / 'test_metrics_vs_train_fraction.png'}")

    obs, coords, layers, cfg = load(args.h5ad)
    section_key = cfg.get("section_key", "Section")
    label_key = cfg.get("label_key", "Layer annotation")
    runs = sorted({(int(m.group(1)), int(m.group(2))) for c in obs.columns
                   for m in [re.match(r"pred_qaoa_s(\d+)_t(\d+)$", c)] if m})
    if not runs:
        raise SystemExit("no pred_qaoa_s<seed>_t<pct> columns in the h5ad (run step 4 first)")
    seeds = args.seeds or [runs[0][0]]
    fractions = sorted({p for _, p in runs if args.fractions is None or p in args.fractions})
    sections = [s for s in pd.unique(obs[section_key].astype(str)) if not args.sections or s in args.sections]
    section_values = obs[section_key].astype(str).to_numpy()
    print(f"{len(sections)} Sections x train {fractions} % x seeds {seeds}")

    count = 0
    for section in sections:
        mask = section_values == section
        folder = out / "spatial" / safe(section)
        path = folder / f"{safe(section)}_original.png"
        if not (args.skip_existing and path.exists()):
            draw(section_adata(obs, coords, mask, [label_key], layers), [label_key],
                 [f"Ground truth  {section}"], path, args.spot_size, args.dpi)
            count += 1
        for pct in fractions:
            split_column = next((f"split_s{s}_t{pct}" for s in seeds if f"split_s{s}_t{pct}" in obs), None)
            if split_column is not None:
                path = folder / f"{safe(section)}_train{pct}_split.png"
                if not (args.skip_existing and path.exists()):
                    sub = section_adata(obs, coords, mask, [split_column], layers)
                    counts = sub.obs[split_column].value_counts()
                    draw(sub, [split_column],
                         [f"Train / test  (train {pct}%: {counts.get('train', 0)} train, "
                          f"{counts.get('test', 0)} test)"], path, args.spot_size, args.dpi)
                    count += 1
            for seed in seeds:
                final, refined = f"pred_classifier_s{seed}_t{pct}", f"pred_qaoa_s{seed}_t{pct}"
                if final not in obs or refined not in obs:
                    continue
                path = folder / f"{safe(section)}_train{pct}_s{seed}_classified.png"
                if args.skip_existing and path.exists():
                    continue
                sub = section_adata(obs, coords, mask, [label_key, final, refined], layers)
                titles = ["Ground truth",
                          f"Classifier (final)  train {pct}%" + metric_text(metrics, seed, pct, section, "final"),
                          f"QUBO + QAOA (refined)  train {pct}%"
                          + metric_text(metrics, seed, pct, section, "refined")]
                draw(sub, [label_key, final, refined], titles, path, args.spot_size, args.dpi)
                count += 1
        print(f"{section}: done ({count} figures so far)", flush=True)
    print(f"wrote {count} PNGs to {out / 'spatial'}")


if __name__ == "__main__":
    main()
