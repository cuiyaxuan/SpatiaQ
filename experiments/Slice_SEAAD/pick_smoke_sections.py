#!/usr/bin/env python3
"""Print two small Sections from different donors (comma-separated) for the smoke test."""
import sys

import anndata

path = sys.argv[1]
adata = anndata.read_h5ad(path, backed="r")
obs = adata.obs
sizes = obs.groupby("Section", observed=True).size().sort_values()
donor = obs.groupby("Section", observed=True)["Donor ID"].first()
first = sizes.index[0]
second = next(s for s in sizes.index[1:] if donor[s] != donor[first])
print(f"{first},{second}")
