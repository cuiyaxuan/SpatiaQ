#!/usr/bin/env python3
"""Print the exact class order that ordinal QUBO will use for each PRAD label."""

import argparse
import os
import json

import anndata

from prad_io import LABEL_KEYS, resolve_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adata",
        default=os.path.join(os.environ.get("DATA_ROOT", ""), "preprocessed_PRAD.h5ad"),
    )
    parser.add_argument("--order-file", default="label_orders.json")
    args = parser.parse_args()
    adata = anndata.read_h5ad(args.adata, backed="r")
    result = {}
    for label_key in LABEL_KEYS:
        classes = adata.obs[label_key].dropna().astype(str).unique().tolist()
        order, source = resolve_order(adata, label_key, classes, args.order_file)
        result[label_key] = {"source": source, "order": order}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
