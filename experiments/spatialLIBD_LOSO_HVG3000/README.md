> **SpatiaQ note.** Originally the standalone project `QuantumReuploadST_spatialLIBD_LOSO_HVG3000`. The shared method code now comes from the installed `spatiaq` package (v11: `spatiaq.hybrid.model`, `spatiaq.hybrid.qaoa_core`); everything else in this folder is the original pipeline. Run every script from inside this folder. Interpreter: `export PYTHON_BIN=/path/to/python`; if unset, this folder's `.venv` (from `setup_env.sh`) is used when present, otherwise `python` on `PATH`. Data path: `DATA_DIR` (required; see the Data section of the top-level README). See `../../REPRODUCE.md` (中文: `../../REPRODUCE_zh.md`).

# QuantumReuploadST SpatialLIBD — strict donor LOSO, 3,000 HVG

这是一个可独立上传到服务器运行的新项目。它对每个 donor 做 4-fold leave-one-section-out
（LOSO）：每次完整留出 1 张 slice，只读取同 donor 另外 3 张 `*_diag10.h5ad` 训练，最后预测
被留出的完整 slice。3 个 donor 共 12 folds，每个 fold 使用 seed 42、43、44。

## 预先定义的假设

结果产生前固定以下假设和检验方向；完整机器可读定义写入
`results/final/hypothesis_definitions.json`，统计结果写入 `hypothesis_tests.csv`。

1. **H1：跨切片泛化**：只使用同 donor 另外三张局部切片训练，可以预测完全未参与训练的
   第四张完整切片。主要终点为 classifier macro-F1 减去由训练集决定的 majority baseline；
   次要终点为 accuracy 差和 ARI > 0。
2. **H2：QAOA 空间优化**：不使用测试标签选择 QUBO/QAOA 参数时，refined QAOA 相比
   classifier 提高 ARI、macro-F1，并降低空间邻居标签不一致率。
3. **H3：概率具有定量价值**：校准概率应能预测错误、识别真实层边界，并且 soft
   probability-weighted layer expression 应比 hard label 在同 donor 切片间有更高复现性。

所有推断检验均先在 donor 内平均各 fold，再做 donor 配对、单侧 Wilcoxon；
`hypothesis_tests.csv` 同时给出 Holm 多重校正结果。只有 3 个独立 donor，因此统计功效很低，
必须同时报告效应大小，不能把 slice 当成独立生物学重复来夸大显著性。
`test_full` 是预先指定的主要分析，`test_outside_original_diag10` 仅用于和旧项目比较。

## 严格无泄漏设计

每个 outer fold 的执行顺序是：

```text
另外 3 张 *_diag10.h5ad
  ├─ 全部 spots：选择 3,000 HVG、MGM、空间损失
  ├─ 有标签的 85%：监督训练
  └─ 有标签的 15%：temperature calibration + QUBO 参数选择
                       │
                       ▼
                 训练完成并冻结
                       │
                       ▼
被留出的 full h5ad：只做 inference + label-blind QAOA + 最终评估
```

- 不读取测试 slice 的 full/diag10 表达用于 HVG、模型拟合、temperature、QUBO 或 QAOA angle
  选择。
- 测试 slice 的 `*_diag10.h5ad` 只用于在最终预测上标记 `original_diag10` 区域，生成第二套
  可比指标；它不进入训练。
- 空间邻居只在同一 slice 内构建。
- `ground_truth` 缺失、`"nan"`、`"unknown"` 等统一视为无标签。
- 每个 fold 必须满足：测试 slice 的所有真实 layer 都至少出现在另外三张 diag10 中，否则
  `verify_inputs.py` 会在提交 GPU 作业前终止。

输入目录用 `DATA_DIR` 指定（必须设置）：

```bash
export DATA_DIR=/path/to/spatialLIBD
```

donor 分组：

```text
donor_151673_151676: 151673, 151674, 151675, 151676
donor_151669_151672: 151669, 151670, 151671, 151672
donor_151507_151510: 151507, 151508, 151509, 151510
```

每张 slice 必须同时存在 `{section}.h5ad` 和 `{section}_diag10.h5ad`，并包含
`obs["ground_truth"]` 与 `obsm["spatial"]`。diag10 优先用 `obs_names` 映射到 full；名称不一致
时严格按二维坐标匹配。

## 两套评估范围

- `test_full`：被留出完整 slice 的所有有标签 spots，**主要结果**。
- `test_outside_original_diag10`：从上述集合排除该 slice 的原 diag10 区域，和旧项目结果可比。

两套范围均报告 classifier 和 refined QAOA 的 ARI、NMI、AMI、FMI、Completeness、
Homogeneity、Accuracy、macro Precision/Recall/F1、MCC、macro PR-AUC 和 refined-minus-classifier
差值。另有逐 layer、逐 fold、pooled 及 donor 分层结果。

## 环境与提交

两种环境任选其一：

```bash
cd SpatiaQ/experiments/spatialLIBD_LOSO_HVG3000
# A. 已有环境（推荐）：用装了 spatiaq 的 python
export PYTHON_BIN=/path/to/python
# B. 新建本文件夹自己的 .venv（需要联网；按 requirements.txt 安装，包括 spatiaq 本身）
bash setup_env.sh

"${PYTHON_BIN:-.venv/bin/python}" verify_inputs.py
bash submit_with_smoke.sh
```

脚本选解释器的顺序：`PYTHON_BIN` → 本文件夹的 `.venv/bin/python` → `PATH` 上的 `python`。

推荐始终先用 `submit_with_smoke.sh`。依赖图为：

```text
1-fold / 1-seed / 2-epoch smoke
  └─ 36 train tasks（12 folds × 3 seeds，最多同时 3 个）
       └─ 36 对应 QAOA tasks
            └─ collect + output validation
```

smoke 为节省时间仅使用 fold 0、seed 42、2 epochs 和 256 HVG；正式任务固定使用 3,000 HVG。

smoke 已经成功时可直接：

```bash
bash submit_all.sh
```

覆盖路径或 Python 环境：

```bash
export DATA_DIR=/another/path/spatialLIBDGroundtruth
export PYTHON_BIN=/path/to/python
bash submit_with_smoke.sh
```

Slurm 默认使用 partition `h100-single`（IU Quartz 的 GPU 分区，其他集群用 `sbatch -p` 覆盖）、1 GPU、8 CPU、200 GB。训练支持
checkpoint、USR1 requeue。查看状态和日志：

```bash
squeue -u "$USER"
sacct -j TRAIN_ID,QAOA_ID,COLLECT_ID --format=JobID,JobName,State,ExitCode,Elapsed,Reason
tail -F logs/slibd-loso-smoke-JOBID.log
tail -n 150 logs/slibd-loso-train-ARRAYID_TASK.log
```

## 最终目录

```text
results/
├── folds/<donor>__test_<section>/seed{42,43,44}/
│   ├── calibration_predictions.h5ad
│   ├── classifier_test_predictions.h5ad
│   ├── final_predictions.h5ad
│   ├── classifier_metrics.csv
│   ├── classifier_calibration_metrics.csv
│   ├── selected_genes.csv
│   ├── fold_manifest.json
│   ├── qubo_tuning.csv
│   ├── qubo_selection.json
│   ├── qaoa_angles.json
│   ├── qaoa_metrics.csv
│   ├── qaoa_per_layer.csv
│   ├── checkpoints/
│   └── qaoa_sections/
└── final/
    ├── QuantumReuploadST_spatialLIBD_LOSO_HVG3000_OOF.h5ad
    ├── all_spot_probabilities.csv.gz
    ├── fold_metrics.csv
    ├── fold_metrics_summary.csv
    ├── pooled_and_donor_metrics.csv
    ├── final_metrics.csv（pooled_and_donor_metrics 的兼容别名）
    ├── final_per_section.csv（fold_metrics 的兼容别名）
    ├── final_per_layer.csv
    ├── fold_per_layer_metrics.csv
    ├── pooled_and_donor_per_layer.csv
    ├── calibration_metrics.csv
    ├── reliability_bins.csv
    ├── selective_prediction.csv
    ├── boundary_uncertainty.csv
    ├── spatial_continuity.csv
    ├── expression_reproducibility.csv
    ├── expression_reproducibility_summary.csv
    ├── independent_expression_genes.csv
    ├── hypothesis_definitions.json
    ├── hypothesis_tests.csv
    └── folds/<fold_id>/
        ├── predictions.h5ad
        ├── spot_probabilities.csv.gz
        ├── metrics/per-layer/calibration 等 CSV
        └── figures/（每 fold 8 张完整 slice 图）
```

## 每个 spot 的概率与实际用途

最终 OOF h5ad 中：

```text
obs["loso_consensus_classifier_label"]
obs["loso_consensus_qaoa_label"]
obs["loso_probability_Layer_1"] ... obs["loso_probability_WM"]
obs["loso_max_probability"]
obs["loso_probability_margin"]
obs["loso_predictive_entropy_normalised"]
obs["loso_classifier_seed_disagreement"]
obs["loso_qaoa_vote_support"]
obsm["loso_consensus_calibrated_probabilities"]  # n_spots × 7
```

概率的证明不只依赖可视化：

- `calibration_metrics.csv`：log loss、Brier、ECE，以及“不确定性识别错误”的 AUROC/AUPRC。
- `selective_prediction.csv`：按置信度保留 100/90/80/70/50% spots 后的 accuracy/F1，量化人工
  复核预算的收益。
- `boundary_uncertainty.csv`：entropy 是否识别真实 layer boundary。
- `expression_reproducibility.csv`：排除所有模型 HVG 后，用独立的 1,000 个高变基因比较
  soft probability、hard classifier、hard refined 的跨切片 layer-expression 相关性，并标出相邻
  slice 对。

注意：QAOA 输出的是 hard label，不是 posterior。`loso_qaoa_vote_support` 是 3 个 seeds 的投票
支持率；`loso_qaoa_classifier_support` 是分类器赋给 QAOA 所选 label 的校准概率，均不得表述为
“QAOA 概率”。

完成后可再次验证：

```bash
"${PYTHON_BIN:-.venv/bin/python}" verify_outputs.py --root results/final --expected-folds 12
"${PYTHON_BIN:-.venv/bin/python}" inspect_h5ad.py \
  results/final/QuantumReuploadST_spatialLIBD_LOSO_HVG3000_OOF.h5ad
```

