#!/usr/bin/env python
"""Plot reproduced SpatiaQ results with ``scanpy.pl.spatial`` and save one PNG per section.

Every PNG has three panels with one shared colour per label:
    ground truth | classifier (spatial_q_hybrid) | QAOA-smoothed

Run on the cluster (the PRAD and Slice_SEAAD coordinates are read from the original data h5ad),
from this ``experiments/`` folder, with a Python that has scanpy and anndata:

    python plot_spatial_results.py prad                      # mid30, seed 42, all three labels
    python plot_spatial_results.py xenium                    # Replicate1 / Replicate2 / Situ
    python plot_spatial_results.py slice --max-sections 5    # SEA-AD, train 10 % (test90)
    python plot_spatial_results.py donor --tag train10       # SEA-AD donor split, one train fraction
    python plot_spatial_results.py loso                      # spatialLIBD, every finished fold
    python plot_spatial_results.py all                       # everything that has results

Add ``--dry-run`` to only check that every input is found and aligned (prints cell counts).
PNGs go to ``<experiment>/results/figures_spatial_seed<seed>/`` unless ``--out`` is given.
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FOLDERS = {
    "prad": "PRAD_QAOA_MetricsSpatial",
    "xenium": "BreastXenium_QAOA_v2_metrics",
    "slice": "Slice_SEAAD",
    "donor": "Donor_SEAAD",
    "loso": "spatialLIBD_LOSO_HVG3000",
}
PANELS = ("truth", "classifier", "qaoa")
TITLES = {"truth": "Ground truth", "classifier": "Classifier (spatial_q_hybrid)", "qaoa": "QAOA smoothed"}
PREFERRED_ORDER = ["L1", "L2", "L2/3", "L3", "L4", "L5", "L6", "WM"]


# --------------------------------------------------------------------------- helpers
def safe(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")


def natural_key(value):
    value = str(value)
    if value in PREFERRED_ORDER:
        return (0, PREFERRED_ORDER.index(value), "")
    parts = re.split(r"(\d+)", value)
    return (1, 0, [int(p) if p.isdigit() else p.lower() for p in parts])


def as_label(series):
    """String labels with real missing values (NaN/''/'nan'/'unlabeled') turned into NaN."""
    out = pd.Series(series, dtype="object").astype(str)
    return out.where(~out.str.strip().str.lower().isin({"", "nan", "none", "<na>", "unlabeled"}), np.nan)


def read_h5ad(path):
    import anndata

    return anndata.read_h5ad(path, backed="r")


def coords_from_h5ad(adata, cells, spatial_key="spatial"):
    positions = adata.obs_names.astype(str).get_indexer(pd.Index(np.asarray(cells, dtype=str)))
    if np.any(positions < 0):
        missing = np.asarray(cells, dtype=str)[positions < 0][:5].tolist()
        raise KeyError(f"{int((positions < 0).sum())} cells not found in h5ad, e.g. {missing}")
    return np.asarray(adata.obsm[spatial_key])[positions, :2].astype(float)


class Panel:
    """One PNG: a table with truth/classifier/qaoa columns plus 2-D coordinates."""

    def __init__(self, name, frame, coords, subtitle=""):
        self.name, self.frame, self.coords, self.subtitle = name, frame, np.asarray(coords, float), subtitle
        if len(frame) != len(self.coords):
            raise ValueError(f"{name}: {len(frame)} labels but {len(self.coords)} coordinates")
        for key in PANELS:
            self.frame[key] = as_label(self.frame[key])

    def summary(self):
        f = self.frame
        labelled = f["truth"].notna()
        acc = lambda col: (f.loc[labelled, col] == f.loc[labelled, "truth"]).mean() if labelled.any() else float("nan")
        # quick sanity check over every labelled cell drawn (not the paper metric: no split filtering)
        return (f"{self.name}: cells={len(f)} labelled={int(labelled.sum())} "
                f"match_truth classifier={acc('classifier'):.4f} qaoa={acc('qaoa'):.4f}")


# --------------------------------------------------------------------------- collectors
def collect_prad(root, args):
    panels, adata, cache = [], None, {}
    for label in args.labels or ("celltypes", "cellsubtypes", "region_annotation"):
        run = root / "results" / "qaoa" / args.subset / label / f"seed{args.seed}"
        path = run / "qaoa_predictions.csv.gz"
        if not path.exists():
            print(f"[prad] skip {label}: {path} not found"); continue
        meta = json.loads((root / "results/train" / args.subset / label / f"seed{args.seed}" / "run_metadata.json").read_text())
        frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
        if adata is None or cache.get("path") != meta["full_path"]:
            adata, cache["path"] = read_h5ad(meta["full_path"]), meta["full_path"]
        coords = coords_from_h5ad(adata, frame["cell_id"], meta.get("spatial_key", "spatial"))
        if args.evaluation_only:
            keep = frame["evaluation_role"].astype(str).eq("evaluation").to_numpy()
            frame, coords = frame[keep].reset_index(drop=True), coords[keep]
        table = pd.DataFrame({"truth": frame[label], "classifier": frame["prediction_classifier"],
                              "qaoa": frame["prediction_qaoa"]})
        panels.append(Panel(f"PRAD_{args.subset}_{label}_seed{args.seed}", table, coords,
                            f"PRAD {args.subset} | {label} | seed {args.seed}"))
    return panels


def collect_xenium(root, args):
    panels = []
    for dataset in args.datasets or ("Replicate1", "Replicate2", "Situ"):
        pred = root / "results/qaoa" / dataset / f"seed{args.seed}" / "predictions.csv.gz"
        npz = root / "results/train" / dataset / f"seed{args.seed}" / "classifier_output.npz"
        if not (pred.exists() and npz.exists()):
            print(f"[xenium] skip {dataset}: missing {pred if not pred.exists() else npz}"); continue
        frame = pd.read_csv(pred, keep_default_na=False, na_values=[""])
        z = np.load(npz, allow_pickle=True)
        lookup = pd.Index(np.asarray(z["cells"], dtype=str))
        positions = lookup.get_indexer(frame["cell"].astype(str))
        if np.any(positions < 0):
            raise KeyError(f"[xenium] {dataset}: {(positions < 0).sum()} cells missing from classifier_output.npz")
        table = pd.DataFrame({"truth": frame["Annotation"].where(frame["labeled"].astype(bool)),
                              "classifier": frame["classifier"], "qaoa": frame["qaoa"]})
        panels.append(Panel(f"Xenium_{dataset}_seed{args.seed}", table, np.asarray(z["coordinates"])[positions, :2],
                            f"Breast Xenium | {dataset} | seed {args.seed}"))
    return panels


def collect_slice(root, args):
    tag = args.test_tag
    run = root / "results/train" / f"spatial_q_hybrid_seed{args.seed}"
    config = json.loads((run / "experiment_config.json").read_text())
    label_dir = root / "results/qaoa" / f"labels_spatial_q_hybrid_seed{args.seed}"
    files = sorted((run / tag).glob("*_cell_results.csv"))
    sections = [f.name[: -len("_cell_results.csv")] for f in files]
    if args.sections:
        sections = [s for s in sections if s in set(args.sections)]
    sections = sections[: args.max_sections] if args.max_sections else sections
    adata = read_h5ad(config.get("resolved_adata_path") or config["adata_path"]) if sections else None
    panels = []
    for section in sections:
        qaoa_file = label_dir / f"{tag}_{section}.csv.gz"
        if not qaoa_file.exists():
            print(f"[slice] skip {section}: QAOA labels not found ({qaoa_file.name})"); continue
        cells = pd.read_csv(run / tag / f"{section}_cell_results.csv", index_col=0, keep_default_na=False, na_values=[""])
        cells.index = cells.index.astype(str)
        qaoa = pd.read_csv(qaoa_file, keep_default_na=False, na_values=[""])
        qaoa["cell"] = qaoa["cell"].astype(str)
        qaoa = qaoa.set_index("cell")["qaoa"].reindex(cells.index)
        table = pd.DataFrame({"truth": cells[config.get("label_key", "Layer annotation")].to_numpy(),
                              "classifier": cells[f"Layer_prediction_{tag}_final"].to_numpy(),
                              "qaoa": qaoa.to_numpy()})
        coords = coords_from_h5ad(adata, cells.index, config.get("spatial_key", "spatial"))
        panels.append(Panel(f"SliceSEAAD_{tag}_{safe(section)}", table, coords,
                            f"SEA-AD slice split | {section} | {tag} | seed {args.seed}"))
    return panels


def collect_donor(root, args):
    path = root / "results" / f"seed{args.seed}" / "final_predictions.h5ad"
    if not path.exists():
        print(f"[donor] skip: {path} not found"); return []
    adata = read_h5ad(path)
    tag = args.tag
    keys = {"truth": "Layer annotation", "classifier": f"v11_spatial_q_hybrid_label_{tag}",
            "qaoa": f"v11_qaoa_label_{tag}"}
    missing = [k for k in keys.values() if k not in adata.obs]
    if missing:
        raise KeyError(f"[donor] {path.name} lacks obs {missing}; available tags: "
                       f"{sorted({c.rsplit('_', 1)[-1] for c in adata.obs if c.startswith('v11_qaoa_label_')})}")
    obs = adata.obs
    sections = [str(s) for s in pd.unique(obs["Section"].dropna())]
    if args.sections:
        sections = [s for s in sections if s in set(args.sections)]
    sections = sections[: args.max_sections] if args.max_sections else sections
    coords_all = np.asarray(adata.obsm["spatial"])[:, :2]
    panels = []
    for section in sections:
        mask = (obs["Section"].astype(str) == section).to_numpy()
        table = pd.DataFrame({k: obs.loc[mask, v].astype("object").to_numpy() for k, v in keys.items()})
        panels.append(Panel(f"DonorSEAAD_{tag}_{safe(section)}", table, coords_all[mask],
                            f"SEA-AD donor split | {section} | {tag} | seed {args.seed}"))
    return panels


def collect_loso(root, args):
    panels = []
    for path in sorted(glob.glob(str(root / "results/folds" / "*" / f"seed{args.seed}" / "final_predictions.h5ad"))):
        fold = Path(path).parent.parent.name
        adata = read_h5ad(path)
        obs = adata.obs
        table = pd.DataFrame({"truth": obs["ground_truth"].astype("object").to_numpy(),
                              "classifier": obs["loso_classifier_label"].astype("object").to_numpy(),
                              "qaoa": obs["loso_qaoa_label"].astype("object").to_numpy()})
        panels.append(Panel(f"spatialLIBD_{safe(fold)}_seed{args.seed}", table,
                            np.asarray(adata.obsm["spatial"])[:, :2], f"spatialLIBD LOSO | {fold} | seed {args.seed}"))
    if not panels:
        print(f"[loso] no final_predictions.h5ad found under {root / 'results/folds'}")
    return panels


COLLECTORS = {"prad": collect_prad, "xenium": collect_xenium, "slice": collect_slice,
              "donor": collect_donor, "loso": collect_loso}


# --------------------------------------------------------------------------- plotting
def spot_size_for(coords, scale):
    from scipy.spatial import cKDTree

    if len(coords) < 2:
        return 1.0
    sample = coords if len(coords) <= 20000 else coords[np.random.default_rng(0).choice(len(coords), 20000, replace=False)]
    distance, _ = cKDTree(coords).query(sample, k=2)
    nearest = np.median(distance[:, 1])
    return float(nearest * scale) if nearest > 0 else 1.0


def plot_panel(panel, out_dir, args):
    import anndata
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scanpy as sc

    matplotlib.rcParams["figure.figsize"] = (args.panel_size, args.panel_size)
    categories = sorted({v for key in PANELS for v in panel.frame[key].dropna().unique()}, key=natural_key)
    palette = (sc.pl.palettes.default_20 if len(categories) <= 20 else sc.pl.palettes.default_102)[: len(categories)]
    obs = pd.DataFrame(index=[str(i) for i in range(len(panel.frame))])
    for key in PANELS:
        obs[key] = pd.Categorical(panel.frame[key].to_numpy(), categories=categories)
    adata = anndata.AnnData(obs=obs, obsm={"spatial": panel.coords})
    for key in PANELS:
        adata.uns[f"{key}_colors"] = list(palette)

    axes = sc.pl.spatial(
        adata, color=list(PANELS), title=[TITLES[k] for k in PANELS],
        spot_size=spot_size_for(panel.coords, args.spot_scale), img_key=None,
        ncols=3, wspace=0.35, frameon=False, na_color="#d9d9d9", show=False,
        legend_fontsize=args.legend_fontsize,
    )
    axes = axes if isinstance(axes, (list, tuple, np.ndarray)) else [axes]
    if args.flip_y:
        for ax in axes:
            ax.invert_yaxis()
    fig = axes[0].figure
    fig.suptitle(panel.subtitle, y=1.02, fontsize=12)
    out = out_dir / f"{panel.name}.png"
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(COLLECTORS) + ["all"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="output folder (default: <experiment>/results/figures_spatial_seed<seed>)")
    parser.add_argument("--dry-run", action="store_true", help="only load and align inputs, print a summary")
    parser.add_argument("--max-sections", type=int, default=0, help="slice/donor: plot at most this many sections")
    parser.add_argument("--sections", nargs="+", help="slice/donor: only these Section names")
    parser.add_argument("--subset", default="mid30", help="prad: training subset")
    parser.add_argument("--labels", nargs="+", help="prad: label keys (default: all three)")
    parser.add_argument("--evaluation-only", action="store_true", help="prad: drop the 20%% calibration cells")
    parser.add_argument("--datasets", nargs="+", help="xenium: datasets (default: all three)")
    parser.add_argument("--test-tag", default="test90", help="slice: test90 = train 10%%, test50 = train 50%% ...")
    parser.add_argument("--tag", default="train10", help="donor: train10 ... train70")
    parser.add_argument("--spot-scale", type=float, default=1.0, help="spot diameter / median neighbour distance")
    parser.add_argument("--panel-size", type=float, default=5.5)
    parser.add_argument("--legend-fontsize", type=float, default=8)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--flip-y", action="store_true", help="flip the y axis (scanpy draws y increasing downwards, like an image)")
    args = parser.parse_args(argv)

    names = sorted(COLLECTORS) if args.experiment == "all" else [args.experiment]
    written, failed = 0, 0
    for name in names:
        root = HERE / FOLDERS[name]
        print(f"===== {name}  ({root})")
        try:
            panels = COLLECTORS[name](root, args)
        except Exception as exc:  # keep going with the other experiments under "all"
            failed += 1
            print(f"[{name}] ERROR while reading inputs: {type(exc).__name__}: {exc}")
            if args.experiment != "all":
                raise
            continue
        out_dir = Path(args.out) / FOLDERS[name] if args.out and args.experiment == "all" else \
            Path(args.out) if args.out else root / "results" / f"figures_spatial_seed{args.seed}"
        for panel in panels:
            print("  " + panel.summary())
            if args.dry_run:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"    -> {plot_panel(panel, out_dir, args)}")
            written += 1
    print(f"done: {written} PNG(s) written" + (f", {failed} experiment(s) failed" if failed else "")
          + (" (dry run)" if args.dry_run else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
