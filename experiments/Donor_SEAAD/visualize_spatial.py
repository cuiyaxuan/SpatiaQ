"""Save ground-truth, train/test, and classified spatial PNGs with Scanpy."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from utils import safe_name


def _spot_size(coords):
    if len(coords) < 2:
        return 20.0
    span = np.ptp(np.asarray(coords, dtype=float), axis=0)
    positive = span[span > 0]
    return max(float(positive.min()) / max(np.sqrt(len(coords)), 1.0), 1.0)


def _save_plot(adata, colors, path, title):
    axes = sc.pl.spatial(
        adata,
        color=colors,
        basis="spatial",
        img=None,
        spot_size=_spot_size(adata.obsm["spatial"]),
        ncols=2,
        frameon=False,
        show=False,
    )
    if isinstance(axes, (list, np.ndarray)):
        first_axis = np.asarray(axes, dtype=object).flat[0]
    else:
        first_axis = axes
    figure = first_axis.figure
    figure.suptitle(title)
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_spatial_figures(adata, schema, output_dir, cfg):
    """Write three PNGs per Section and training fraction."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for tag in sorted(schema, key=lambda value: int(value[5:])):
        tag_dir = output_dir / tag
        tag_dir.mkdir(exist_ok=True)
        split_key = f"v11_consensus_split_{tag}"
        final_key = f"v11_consensus_spatial_q_hybrid_label_{tag}"
        refined_key = f"v11_consensus_qaoa_label_{tag}"
        for section in pd.unique(adata.obs[cfg.section_key].dropna()):
            mask = np.asarray(adata.obs[cfg.section_key] == section)
            subset = adata[mask].copy()
            if not subset.n_obs:
                continue
            stem = safe_name(section)
            _save_plot(
                subset, cfg.label_key, tag_dir / f"{stem}__original.png",
                f"{section} | original annotation",
            )
            _save_plot(
                subset, split_key, tag_dir / f"{stem}__train_test.png",
                f"{section} | {tag} train/test split",
            )
            _save_plot(
                subset, [final_key, refined_key], tag_dir / f"{stem}__classified.png",
                f"{section} | {tag} final vs refined",
            )
