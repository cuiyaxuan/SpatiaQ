#!/usr/bin/env python3
"""Re-render v11/v12 spatial results with fixed colors and visible borders."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from utils import safe_name


LAYER_COLORS = {
    "L1": "#1f77b4",       # blue
    "L2/3": "#ff7f0e",     # orange
    "L4": "#2ca02c",       # green
    "L5": "#d62728",       # red
    "L6": "#9467bd",       # purple
    "WM": "#8c564b",       # brown
    "L2": "#e377c2",       # pink, if present
    "L3": "#7f7f7f",       # grey, if present
}
EXTRA_COLORS = (
    "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896"
)
SPLIT_COLORS = {
    "train": "#ff7f0e",
    "test": "#1f77b4",
    "unlabeled": "#d9d9d9",
    "unassigned": "#bdbdbd",
}


def spot_size(coords, scale):
    coords = np.asarray(coords, dtype=float)
    if len(coords) < 2:
        return 20.0 * scale
    span = np.ptp(coords, axis=0)
    positive = span[span > 0]
    if not len(positive):
        return 20.0 * scale
    return max(float(positive.min()) / max(np.sqrt(len(coords)), 1.0), 1.0) * scale


def categorical_palette(adata, key, preferred_colors):
    values = adata.obs[key].astype("string")
    present = set(values.dropna().astype(str))
    preferred = [label for label in preferred_colors if label in present]
    extras = sorted(present - set(preferred))
    categories = preferred + extras
    adata.obs[key] = pd.Categorical(values, categories=categories)
    palette = []
    for index, label in enumerate(categories):
        palette.append(preferred_colors.get(label, EXTRA_COLORS[index % len(EXTRA_COLORS)]))
    adata.uns[f"{key}_colors"] = np.asarray(palette, dtype=object)
    return palette


def axes_list(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(np.asarray(value, dtype=object).flat)
    return [value]


def style_axes(axes, spot_edges):
    for axis in axes:
        axis.set_facecolor("white")
        axis.set_frame_on(True)
        axis.set_xlabel("spatial1", fontsize=11)
        axis.set_ylabel("spatial2", fontsize=11)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.tick_params(bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#222222")
            spine.set_linewidth(1.25)
        if spot_edges:
            for collection in axis.collections:
                if isinstance(collection, PathCollection):
                    collection.set_edgecolor("#555555")
                    collection.set_linewidths(0.12)


def save_plot(adata, colors, path, title, panel_titles, args):
    colors = [colors] if isinstance(colors, str) else list(colors)
    figure_width = args.panel_size * len(colors)
    with plt.rc_context({"figure.figsize": (figure_width, args.panel_size)}):
        axes = sc.pl.spatial(
            adata,
            color=colors,
            basis=args.spatial_key,
            img=None,
            spot_size=spot_size(adata.obsm[args.spatial_key], args.spot_scale),
            ncols=len(colors),
            frameon=True,
            legend_loc="right margin",
            legend_fontsize=9,
            na_color="#d9d9d9",
            title=panel_titles,
            show=False,
        )
    axes = axes_list(axes)
    style_axes(axes, args.spot_edges)
    figure = axes[0].figure
    figure.patch.set_facecolor("white")
    figure.suptitle(title, fontsize=13, y=1.01)
    figure.savefig(path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def parse_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="final/QuantumReuploadST_v11_consensus.h5ad",
        help="consensus h5ad produced by collect.py",
    )
    parser.add_argument(
        "--output-dir",
        default="final/spatial_png_scanpy_framed",
        help="new output directory; existing spatial_png is never modified",
    )
    parser.add_argument("--section-key", default="Section")
    parser.add_argument("--label-key", default="Layer annotation")
    parser.add_argument("--spatial-key", default="spatial")
    parser.add_argument(
        "--train-tags", default="train10,train20,train30,train40,train50,train60,train70"
    )
    parser.add_argument(
        "--sections", default="", help="optional comma-separated Section names; default is all"
    )
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--panel-size", type=float, default=6.2)
    parser.add_argument("--spot-scale", type=float, default=0.72)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--spot-edges", dest="spot_edges", action="store_true",
        help="add a thin grey border around each spot (off by default)",
    )
    parser.add_argument(
        "--no-spot-edges", dest="spot_edges", action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(spot_edges=False)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"reading {input_path}", flush=True)
    adata = ad.read_h5ad(input_path)
    for key in (args.section_key, args.label_key):
        if key not in adata.obs:
            raise KeyError(f"adata.obs lacks {key!r}")
    if args.spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm lacks {args.spatial_key!r}")

    requested_sections = set(parse_csv(args.sections))
    sections = [str(value) for value in pd.unique(adata.obs[args.section_key].dropna())]
    if requested_sections:
        missing = sorted(requested_sections - set(sections))
        if missing:
            raise ValueError(f"unknown Sections: {missing}")
        sections = [value for value in sections if value in requested_sections]

    tags = parse_csv(args.train_tags)
    manifest = []
    total = len(tags) * len(sections) * 3
    completed = 0
    for tag in tags:
        split_key = f"v11_consensus_split_{tag}"
        final_key = f"v11_consensus_spatial_q_hybrid_label_{tag}"
        refined_key = f"v11_consensus_qaoa_label_{tag}"
        missing_keys = [key for key in (split_key, final_key, refined_key) if key not in adata.obs]
        if missing_keys:
            raise KeyError(f"{tag} missing obs keys: {missing_keys}")
        tag_dir = output_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)

        for section in sections:
            mask = np.asarray(adata.obs[args.section_key].astype(str) == section)
            subset = adata[mask].copy()
            stem = safe_name(section)
            categorical_palette(subset, args.label_key, LAYER_COLORS)
            categorical_palette(subset, final_key, LAYER_COLORS)
            categorical_palette(subset, refined_key, LAYER_COLORS)
            categorical_palette(subset, split_key, SPLIT_COLORS)
            jobs = [
                (
                    "original", args.label_key,
                    tag_dir / f"{stem}__original.png",
                    f"{section} | original annotation", ["Original annotation"],
                ),
                (
                    "train_test", split_key,
                    tag_dir / f"{stem}__train_test.png",
                    f"{section} | {tag} train/test split", ["Train / test"],
                ),
                (
                    "classified", [final_key, refined_key],
                    tag_dir / f"{stem}__classified.png",
                    f"{section} | {tag} final vs refined", ["Final classifier", "Refined QAOA"],
                ),
            ]
            for kind, colors, path, title, panel_titles in jobs:
                status = "skipped"
                if args.overwrite or not path.exists():
                    save_plot(subset, colors, path, title, panel_titles, args)
                    status = "written"
                completed += 1
                manifest.append({
                    "train_tag": tag,
                    "Section": section,
                    "kind": kind,
                    "n_spots": subset.n_obs,
                    "status": status,
                    "path": str(path),
                })
                print(f"[{completed}/{total}] {status}: {path}", flush=True)

    manifest_path = output_dir / "plot_manifest.csv"
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    print(f"complete: {completed} plots; manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
