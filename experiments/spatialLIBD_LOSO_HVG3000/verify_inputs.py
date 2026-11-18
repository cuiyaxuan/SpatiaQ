#!/usr/bin/env python3
"""Validate the 12 strict LOSO folds before requesting GPU jobs."""

import argparse
from pathlib import Path

import anndata as ad

from config import Config
from data import all_folds, clean_labels, load_donor_map, match_diag_to_full, validate_adata


def label_set(values):
    return {str(item) for item in clean_labels(values) if item is not None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=Config().data_dir)
    parser.add_argument("--donor-map", default=Config().donor_map_path)
    args = parser.parse_args()
    cfg = Config(data_dir=args.data_dir, donor_map_path=args.donor_map)
    mapping = load_donor_map(cfg.donor_map_path)
    cache, rows = {}, []
    reference_genes = None
    for donor, sections in mapping.items():
        for section in sections:
            full_path = Path(cfg.data_dir) / f"{section}.h5ad"
            diag_path = Path(cfg.data_dir) / f"{section}_diag10.h5ad"
            full = ad.read_h5ad(full_path, backed="r")
            diag = ad.read_h5ad(diag_path, backed="r")
            validate_adata(full, full_path, cfg.label_key, cfg.spatial_key)
            validate_adata(diag, diag_path, cfg.label_key, cfg.spatial_key)
            if not full.var_names.equals(diag.var_names):
                raise ValueError(f"{section}: full and diag10 gene order differs")
            if reference_genes is None:
                reference_genes = full.var_names.copy()
            elif not reference_genes.equals(full.var_names):
                raise ValueError(f"{section}: gene order differs from other sections")
            positions, method = match_diag_to_full(full, diag, cfg.spatial_key)
            cache[section] = {
                "full_classes": label_set(full.obs[cfg.label_key]),
                "diag_classes": label_set(diag.obs[cfg.label_key]),
            }
            rows.append((
                donor, section, full.n_obs, diag.n_obs, len(positions), method,
                "|".join(sorted(cache[section]["full_classes"])),
                "|".join(sorted(cache[section]["diag_classes"])),
            ))
            full.file.close()
            diag.file.close()
    print(
        "donor\tsection\tfull_spots\tdiag10_spots\tmatched\tmatch_method"
        "\tfull_classes\tdiag10_classes"
    )
    for row in rows:
        print("\t".join(map(str, row)))
    folds = all_folds(mapping)
    for fold in folds:
        training_classes = set().union(*(
            cache[section]["diag_classes"] for section in fold["train_sections"]
        ))
        missing = sorted(cache[fold["test_section"]]["full_classes"] - training_classes)
        if missing:
            raise ValueError(
                f"{fold['fold_id']}: test classes absent from the other three diag10 files: {missing}"
            )
        print(
            f"FOLD_COVERAGE_OK index={fold['fold_index']} id={fold['fold_id']} "
            f"train={','.join(fold['train_sections'])} test={fold['test_section']}"
        )
    print(f"INPUT_VALIDATION_OK donors={len(mapping)} sections={len(rows)} folds={len(folds)}")


if __name__ == "__main__":
    main()

