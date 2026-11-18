#!/usr/bin/env python3
import argparse

import anndata as ad
import numpy as np

from data import PROJECT_KEY


parser = argparse.ArgumentParser()
parser.add_argument("path")
args = parser.parse_args()
adata = ad.read_h5ad(args.path, backed="r")
print(adata)
print("\nLOSO observation columns:")
print("\n".join(str(key) for key in adata.obs.columns if str(key).startswith("loso_")))
print("\nLOSO probability matrices:")
print("\n".join(str(key) for key in adata.obsm.keys() if str(key).startswith("loso_")))
print("\nProject metadata:")
print(adata.uns.get(PROJECT_KEY, "MISSING"))
for key in (
    "loso_consensus_calibrated_probabilities", "loso_calibrated_probabilities"
):
    if key in adata.obsm:
        values = np.asarray(adata.obsm[key])
        print(
            f"\n{key}: shape={values.shape} finite={np.isfinite(values).all()} "
            f"max_row_sum_error={np.max(np.abs(values.sum(1) - 1)):.3g}"
        )
adata.file.close()

