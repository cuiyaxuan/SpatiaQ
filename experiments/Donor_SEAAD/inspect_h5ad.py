#!/usr/bin/env python3
import argparse
import anndata as ad
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("path")
args = parser.parse_args()
adata = ad.read_h5ad(args.path, backed="r")
print(adata)
print("\nPrediction columns:")
print("\n".join(x for x in adata.obs.columns if str(x).startswith("v11_")))
print("\nProbability matrices:")
print("\n".join(x for x in adata.obsm.keys() if str(x).startswith("v11_")))
print("\nMetadata:")
metadata = adata.uns["QuantumReuploadST_v11"]
print(metadata)

print("\nProbability validation:")
for tag, schema in metadata.get("schema", {}).items():
    key = schema.get("classifier_probability_obsm_key")
    if key not in adata.obsm:
        print(f"{tag}: MISSING {key}")
        continue
    values = np.asarray(adata.obsm[key])
    valid = np.isfinite(values).any(axis=1)
    finite = bool(np.isfinite(values[valid]).all())
    row_sum_error = float(np.max(np.abs(values[valid].sum(1) - 1.0))) if valid.any() else 0.0
    expected_classes = len(schema["classes"])
    shape_ok = values.ndim == 2 and values.shape[1] == expected_classes
    status = "PASS" if finite and shape_ok and row_sum_error < 1e-4 else "FAIL"
    print(
        f"{tag}: {status}, shape={values.shape}, valid_spots={int(valid.sum())}, "
        f"max_row_sum_error={row_sum_error:.3g}"
    )
