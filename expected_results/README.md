# Reference metrics (seed 42)

Metric tables of the reference run, seed 42, laid out like each experiment's `results/` folder, so
a re-run can be compared directly:

```bash
python -m spatiaq compare expected_results/<experiment> experiments/<experiment>/results \
    --pattern '*.csv' --atol 0.01 --report compare_<experiment>.csv
```

| Folder | Configuration covered |
|---|---|
| `PRAD_QAOA_MetricsSpatial` | training subset `mid30`; labels `celltypes`, `cellsubtypes`, `region_annotation` |
| `BreastXenium_QAOA_v2_metrics` | `Replicate1`, `Replicate2`, `Situ` |
| `Slice_SEAAD` | 10 % training cells (`test90`), all 69 sections |
| `Donor_SEAAD` | all donors, train fractions 10–70 % (one file per fraction) |
| `spatialLIBD_LOSO_HVG3000` | fold 0 (`donor_151673_151676__test_151673`) |

Only summary tables are included. Per-cell predictions, probabilities, model weights and h5ad files
are not, because of their size.

## Differences to expect

GPU training is not bit-for-bit reproducible, and a fresh environment has newer library versions,
so a re-run from training does not reproduce these tables exactly. In the re-runs made to check this
package (seed 42, a new Python 3.11 environment):

| Experiment | Mean difference of the headline metrics | Notes |
|---|---|---|
| PRAD (`mid30` / `celltypes`) | < 0.001 | same λ selected |
| BreastXenium (3 datasets) | < 0.001 | same λ selected |
| Donor_SEAAD (train 10 %) | ≈ 0.001 | per-section median difference 0.0002; λ switched to its neighbour in one of two folds |
| spatialLIBD (fold 0) | accuracy < 0.006, F1/ARI up to 0.02 | small test set (3,611 spots); λ switched to its neighbour |
| Slice_SEAAD (10 %) | < 0.006 | one model per section trained on 10 % of its cells, so single sections vary more (median 0.016); λ moved up one grid step in both folds |

The selected λ can change because neighbouring λ values often score within 0.001 of each other in
the QUBO selection, so a tiny change in the classifier can tip the choice. Quantities fixed by the
data and the seed (train/test splits, the number of training and test cells per section, the
selected genes) are identical.

Given the classifier outputs of an earlier run, the QUBO selection and QAOA stages are deterministic;
see "GPU non-determinism" in [`../REPRODUCE.md`](../REPRODUCE.md).
