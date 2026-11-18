"""End-to-end smoke test of the whole model on a tiny synthetic dataset (CPU, a few epochs):
train spatial_q_hybrid -> choose lambda -> QAOA smoothing -> h5ad export."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tests import _paths  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]

try:
    import anndata
    import scanpy  # noqa: F401
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    anndata = None


def synthetic_adata(n_sections=4, n_per_section=240, n_genes=16, seed=0):
    rng = np.random.default_rng(seed)
    layers = ["L1", "L2/3", "L4", "L5", "L6", "WM"]
    frames, matrices, coords = [], [], []
    for s in range(n_sections):
        xy = rng.uniform(0, 600, size=(n_per_section, 2))
        band = np.minimum((xy[:, 1] // 100).astype(int), len(layers) - 1)
        means = np.linspace(0, 3, len(layers))[band][:, None] * rng.uniform(0.5, 1.5, n_genes)[None, :]
        matrices.append(rng.poisson(np.exp(means * 0.5)).astype(np.float32))
        coords.append(xy)
        frames.append(pd.DataFrame({"Section": f"S{s}", "Donor ID": f"D{s % 2}",
                                    "Layer annotation": [layers[b] for b in band]}))
    obs = pd.concat(frames, ignore_index=True)
    obs.index = [str(1019171907102340000 + i) for i in range(len(obs))]  # numeric ids, as in SEA-AD
    adata = anndata.AnnData(X=np.vstack(matrices), obs=obs)
    adata.obsm["spatial"] = np.vstack(coords)
    return adata


def run(*args):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(f"{args[0]} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
    return result.stdout


@unittest.skipIf(anndata is None, "anndata/scanpy/torch not installed")
class PipelineSmokeTest(unittest.TestCase):
    def test_whole_model(self):
        from main import parse_args, run_analysis

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "toy.h5ad"
            synthetic_adata().write_h5ad(data)
            train = tmp / "train"
            for test_fraction, train_fraction in (("0.5", 0.5), ("0.7", 0.3)):  # one job per fraction
                cfg, sections = parse_args([
                    "--adata", str(data), "--output-dir", str(train / "spatial_q_hybrid_seed42"), "--epochs", "3",
                    "--device", "cpu", "--test-fractions", test_fraction, "--seed", "42", "--no-h5ad",
                    "--train-chunk-size", "100",
                ])
                cfg.log_every = 1
                run_analysis(cfg, sections)
                run("step2_select_lambda.py", "--train-dir", train, "--seed", 42, "--ratios", train_fraction,
                    "--k", 10, "--lams", 1, 4, "--sweeps", 5, "--out", tmp / "lambda")
                run("step3_qaoa_smoothing.py", "--train-dir", train, "--lambda-dir", tmp / "lambda", "--seed", 42,
                    "--ratios", train_fraction, "--k", 10, "--block-size", 2, "--depth", 1, "--angle-sections", 4,
                    "--out", tmp / "qaoa")
            run("step4_export_h5ad.py", "--train-dir", train, "--qaoa-dir", tmp / "qaoa",
                "--lambda-dir", tmp / "lambda", "--out", tmp / "final", "--name", "model.h5ad")
            result = anndata.read_h5ad(tmp / "final" / "model.h5ad")
            self.assertEqual(result.n_obs, 4 * 240)
            for column in ("split_s42_t50", "pred_classifier_s42_t50", "pred_qaoa_s42_t50", "pred_qaoa_t50"):
                self.assertIn(column, result.obs)
            self.assertEqual(int(result.obs["pred_qaoa_s42_t50"].notna().sum()), 4 * 240)
            self.assertIn("prob_classifier_s42_t50", result.obsm)
            for key in ("prob_smoothed_s42_t50", "prob_qaoa_s42_t50", "prob_smoothed_t50"):
                self.assertIn(key, result.obsm)
                np.testing.assert_allclose(np.asarray(result.obsm[key]).sum(1), 1.0, atol=1e-4)
            self.assertIn("summary", result.uns["quantum_layer_model"])
            self.assertTrue((tmp / "final" / "temperature_selection.csv").exists())
            summary = pd.read_csv(tmp / "final" / "summary.csv")
            self.assertGreater(float(summary["qaoa_accuracy_mean"].iloc[0]), 0.2)
            from spatiaq.metrics import METRIC_NAMES

            table = pd.read_csv(tmp / "final" / "test_metrics_summary_mean.csv")
            expected = [f"test_{stage}_{m}" for stage in ("final", "refined") for m in METRIC_NAMES]
            self.assertEqual(list(table.columns), ["train_fraction"] + expected)
            self.assertEqual(sorted(table["train_fraction"].round(2)), [0.3, 0.5])
            by_section = pd.read_csv(tmp / "final" / "test_metrics_by_section.csv")
            self.assertEqual(len(by_section), 2 * 4)
            # test_final_* must equal the classifier metrics that main.py wrote for the same Section
            saved = pd.read_csv(train / "spatial_q_hybrid_seed42" / "test50" / "test_metrics_by_section.csv")
            row = by_section[by_section["train_fraction"].round(2) == 0.5].set_index("Section")
            for _, ref in saved.iterrows():
                for m in ("Accuracy", "ARI", "F1", "PR-AUC"):
                    self.assertAlmostEqual(row.loc[str(ref["Section"]), f"test_final_{m}"],
                                           ref[f"test_final_{m}"], places=4)
            run("step5_plots.py", "--h5ad", tmp / "final" / "model.h5ad", "--metrics-dir", tmp / "final",
                "--out", tmp / "figures", "--spot-size", 20, "--sections", "S0")
            pngs = sorted((tmp / "figures").rglob("*.png"))
            self.assertEqual(len(pngs), 1 + 1 + 2 * 2)  # curves + original + (split, classified) x 2 fractions


if __name__ == "__main__":
    unittest.main()
