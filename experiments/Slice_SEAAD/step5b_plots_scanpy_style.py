#!/usr/bin/env python3
"""Redraw the step-5 spatial figures in the default scanpy look:
scanpy's default categorical palette (blue, orange, green, red, purple, brown, pink, ...) and a frame
around every panel with the axis labels spatial1 / spatial2.

Same figures and file names as step5_plots.py, written to a separate folder (default results/figures_scanpy2):
  spatial/<Section>/<Section>_original.png
  spatial/<Section>/<Section>_train<pct>_split.png
  spatial/<Section>/<Section>_train<pct>_s<seed>_classified.png
  test_metrics_vs_train_fraction.png

Every layer keeps the same colour in every panel (L1 blue, L2/3 orange, L4 green, L5 red, L6 purple, WM brown).

Drawing call (per figure):
  sc.pl.spatial(adata, color=colors, basis="spatial", img=None, spot_size=<per Section>, ncols=len(colors),
                frameon=True, legend_loc="right margin", na_color="#d9d9d9", title=panel_titles, show=False)
spot_size is computed for every Section from its coordinate range and number of spots:
  span = np.ptp(coords, axis=0)
  spot_size = max(min(span[span > 0]) / np.sqrt(len(coords)), 1.0) * spot_scale      (spot_scale = 0.72)
i.e. (shorter coordinate span / sqrt(number of spots)) x 0.72.
--spot-scale changes the factor; --spot-size <value> uses one fixed size for every figure instead.

  python step5b_plots_scanpy_style.py                          # seed 42, all fractions, all Sections
  python step5b_plots_scanpy_style.py --seeds 42 43 44 --fractions 10 30 --out results/figures_scanpy2
  python step5b_plots_scanpy_style.py --spot-scale 1.0                         # bigger spots
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402

import step5_plots  # noqa: E402

SPOT_SCALE = 0.72  # --spot-scale

# scanpy's default categorical palette (sc.pl.palettes.default_20) - used if scanpy cannot be imported here
SCANPY_DEFAULT_20 = ["#1f77b4", "#ff7f0e", "#279e68", "#d62728", "#aa40fc", "#8c564b", "#e377c2", "#b5bd61",
                     "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2",
                     "#dbdb8d", "#9edae5", "#ad494a", "#8c6d31"]


def scanpy_palette():
    try:
        from scanpy.plotting import palettes

        return list(palettes.default_20)
    except Exception:  # pragma: no cover
        return list(SCANPY_DEFAULT_20)


def section_spot_size(coords, spot_scale):
    """spot_size = max(shorter coordinate span / sqrt(number of spots), 1) x spot_scale."""
    coords = np.asarray(coords, dtype=np.float64)[:, :2]
    if len(coords) == 0:
        return float(spot_scale)
    span = np.ptp(coords, axis=0)
    span = span[span > 0]
    if len(span) == 0:
        return float(spot_scale)
    return float(max(span.min() / np.sqrt(len(coords)), 1.0) * spot_scale)


def draw_framed(adata, colors, titles, path, spot_size, dpi):
    """sc.pl.spatial in the requested style; spot_size <= 0 means 'compute it for this Section'."""
    import scanpy as sc

    if spot_size is None or spot_size <= 0:
        spot_size = section_spot_size(adata.obsm["spatial"], SPOT_SCALE)
    plt.close("all")
    sc.pl.spatial(
        adata,
        color=colors,
        basis="spatial",
        img=None,
        spot_size=spot_size,
        ncols=len(colors),
        frameon=True,
        legend_loc="right margin",
        na_color="#d9d9d9",
        title=titles,
        show=False,
    )
    fig = plt.gcf()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.png")
    fig.savefig(temp, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    temp.replace(path)


def main():
    palette = scanpy_palette()
    step5_plots.LAYER_COLORS = palette
    step5_plots.SPLIT_COLORS = {"train": palette[1], "test": palette[0], "unlabeled": "#d9d9d9"}
    step5_plots.NA_COLOR = "#d9d9d9"
    step5_plots.draw = draw_framed
    global SPOT_SCALE
    argv = sys.argv[1:]
    if "--spot-scale" in argv:  # our own option; step5_plots does not know it
        i = argv.index("--spot-scale")
        SPOT_SCALE = float(argv[i + 1])
        del argv[i:i + 2]
    if not any(a == "--out" or a.startswith("--out=") for a in argv):
        argv += ["--out", "results/figures_scanpy2"]
    if not any(a == "--spot-size" or a.startswith("--spot-size=") for a in argv):
        argv += ["--spot-size", "0"]  # 0 = per-Section size from the formula above
    sys.argv = [sys.argv[0]] + argv
    step5_plots.main()


if __name__ == "__main__":
    main()
