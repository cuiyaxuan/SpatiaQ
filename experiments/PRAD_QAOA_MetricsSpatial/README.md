> **SpatiaQ note.** Originally the standalone project `QuantumReuploadST_PRAD_QAOA_MetricsSpatial`. The shared method code now comes from the installed `spatiaq` package (v10: `spatiaq.qubo`, `spatiaq.qaoa_solver`, `spatiaq.models`, …); everything else in this folder is the original pipeline. Run every script from inside this folder. Interpreter: `export PYTHON_BIN=/path/to/python` (default: `python` on `PATH`). Data path: `DATA_ROOT` (required; see the Data section of the top-level README). See `../../REPRODUCE.md` (中文: `../../REPRODUCE_zh.md`).

# PRAD 最终量子流程增强版：完整指标比较 + Scanpy 空间图

这是独立的新项目，参考 `QuantumReuploadST_v10` 实现完整链路：

```text
经典分支 + 空间量子分支并联分类头 spatial_q_hybrid
  → 带类别顺序惩罚的 QUBO 空间平滑（k=50）
  → 约束保持 XY 路径混合器的 QAOA 求解
```

最终结果只比较分类器原始输出与 QAOA 平滑输出；训练代码内部历史遗留的 kNN refined 文件不进入 QUBO、QAOA 或最终汇总。

本增强版固定命名：

- `test_final`：原始 `spatial_q_hybrid` 分类器结果；
- `test_refined`：ordinal QUBO(k=50) 经 QAOA 求解后的空间平滑结果。

## 数据与有效实验

数据目录用 `DATA_ROOT` 指定（必须设置）：

```bash
export DATA_ROOT=/path/to/PRAD
```

| 名称 | 训练文件 | 独立测试集 |
|---|---|---|
| `mid30` | `preprocessed_PRAD_mid30.h5ad` | `preprocessed_PRAD.h5ad` 剔除 55,861 个训练细胞 |
| `annotation_covered_roi5_subset` | `preprocessed_PRAD_annotation_covered_roi5_subset.h5ad` | `preprocessed_PRAD.h5ad` 剔除 18,621 个训练细胞 |

分别训练 `celltypes`、`cellsubtypes`、`region_annotation`，每种组合运行 seeds 42、43、44，共 18 套完整实验。

`preprocessed_PRAD_annotation_covered_roi5_full.h5ad` 不参与：它与 `preprocessed_PRAD.h5ad` 都是 `186207 × 9984`、三个标签全部非空、`obs_names` 完全一致。若剔除训练细胞，测试集为 0；将它纳入会造成泄漏。

## 类别“层序”定义

PRAD 的三个标签不像脑皮层 L1→WM 那样天然具有统一层序。本项目仍按要求使用 ordinal QUBO，但顺序来源必须可审计：

1. 若 `label_orders.json` 中为某标签填写非空列表，使用该显式顺序；
2. 否则使用全量 AnnData 中该列的 categorical categories 顺序；
3. 若该列不是 categorical，才使用字典序，并标记 `lexical fallback`。

默认 `label_orders.json` 留空，使程序读取数据自身顺序。实际顺序及来源写入每项实验的 `selection_metadata.json`。如有明确生物学顺序，建议提交前填写；列表必须包含训练集中全部类别且不能重复。

提交前查看将要使用的准确顺序：

```bash
export PYTHON_BIN=/path/to/python   # 装了 spatiaq 的 python
"$PYTHON_BIN" inspect_label_orders.py
```

## 四步流程

### 1. GPU 分类器

- `spatial_q_hybrid`：经典 logits + gated spatial quantum circuit logits；
- 中心细胞 + 8 邻居的 star-entanglement 空间电路；
- quantum-inspired walk，200 epochs；
- 输出 full-minus-train 测试细胞的分类概率。

### 2. QUBO 选参

```text
E(y) = Σ_i -log p_classifier(i, y_i)
       + λ_eff Σ_(i,j∈50NN) W(y_i, y_j)
```

`W=0` 为同类，`W=1` 为顺序相邻，`W=w2` 为相距至少两级。搜索 `lambda={0.25,0.5,1,2,4,8}`、`w2={1,3}`，且 `lambda_eff=lambda×8/50`。

PRAD 没有多个 donor/Section，不能照搬 v10 的跨 donor 选参。因此独立测试细胞按类别确定性拆为：

- 20% calibration：只选择 `(lambda,w2)` 和概率温度；
- 80% evaluation：不参与选参，是最终主要报告集合。

参数网格用经典模拟退火快速选择；最终报告的平滑标签只由第 3 步 QAOA 产生。

### 3. QAOA

- 整个 full-minus-train 测试空间图，k=50；
- connected blocks ≤ 3 cells；为控制精确 statevector 规模，自动要求 `类别数^block_size ≤ 512`，因此 11 类 `cellsubtypes` 使用 2-cell blocks，6/7 类任务仍使用 3-cell blocks；
- depth=3、16 shots、3 sweeps；
- ordinal XY path mixer 保持每个细胞 one-hot 约束；
- QAOA 角度在无标签 QUBO patches 上训练，不读取 evaluation 标签；
- 保存最终标签、校准后 QUBO posterior 和 QAOA measurement marginals。

### 4. 汇总

只在 80% evaluation 上汇总三个 seeds，比较 `classifier`、`qaoa` 及 `qaoa_measurement`。指标包括 Accuracy、Balanced Accuracy、macro/weighted F1、MCC、ARI、跨两级及以上顺序错误率、log loss 和 Brier score。

## 服务器运行

```bash
cd SpatiaQ/experiments/PRAD_QAOA_MetricsSpatial
export PYTHON_BIN=/path/to/python    # 装了 spatiaq 的 python；不设置则用 PATH 上的 python
mkdir -p logs
bash submit_all.sh
```

数据目录可用 `DATA_ROOT=...` 覆盖（默认见上文）。

任务链：

```text
18 GPU classifier tasks → 18 QUBO-selection tasks → 18 QAOA tasks → final collection
```

脚本申请 16 CPUs、128G、24 小时。GPU 训练用 `h100-single` 分区；QUBO/QAOA 是 CPU 精确模拟任务，不申请 GPU，用 `general` 分区（IU Quartz 的分区名；其他集群提交时用 `-p` 覆盖）。

```bash
cat submitted_jobs.txt
squeue -u "$USER"
```

数组编号：

```text
0-8   mid30：三个标签 × seeds 42/43/44
9-17  annotation_covered_roi5_subset：相同顺序
```

QAOA 支持续跑：

```bash
sbatch --array=5 run_qaoa.sh
```

## 输出

```text
results/train/<subset>/<label>/seed<seed>/
results/selection/<subset>/<label>/seed<seed>/
results/qaoa/<subset>/<label>/seed<seed>/
results/final/
```

每个 QAOA 目录包含：

- `comparison_metrics.csv`：evaluation 子集的一行宽表，包含下面 24 个精确指标字段；
- `comparison_metrics_by_scope.csv`：calibration、evaluation、all_test 三种范围；
- `metrics.csv`：原有长表；
- `qaoa_predictions.csv.gz`、`probabilities.npz`；
- `spatial_all_test.png`；
- `spatial_evaluation.png`；
- `qaoa_angles.json`、`temperature_selection.csv` 和 `complete.json`。

宽表字段：

```text
test_final_ARI test_final_NMI test_final_AMI test_final_FMI
test_final_Completeness test_final_Homogeneity test_final_Accuracy
test_final_Precision test_final_Recall test_final_F1 test_final_MCC test_final_PR-AUC
test_refined_ARI test_refined_NMI test_refined_AMI test_refined_FMI
test_refined_Completeness test_refined_Homogeneity test_refined_Accuracy
test_refined_Precision test_refined_Recall test_refined_F1 test_refined_MCC test_refined_PR-AUC
```

其中 Precision、Recall、F1 使用 weighted average；PR-AUC 使用分类概率的 macro average。测试中若出现训练阶段未见类别，hard-label 指标仍将其计为错误，PR-AUC 仅在训练阶段已见类别上计算。

PNG 使用 `sc.pl.spatial` 绘制三联图：真实标签、`test_final`、`test_refined`。两张图分别覆盖全部 full-minus-train 测试细胞与不参与调参的 80% evaluation 细胞。

最终汇总包含：

- `all_metrics.csv`；
- `evaluation_metrics_per_seed.csv`；
- `summary_evaluation.csv`；
- `paired_accuracy.csv`（每个 seed 的 QAOA − classifier Accuracy）；
- `test_final_vs_refined_metrics_per_seed.csv`：18 个实验的精确宽表；
- `test_final_vs_refined_metrics_summary.csv`：按训练子集和标签汇总 mean/std；
- `spatial_plot_manifest.csv`：36 张 PNG 的路径索引。

## 运行前测试

```bash
export PYTHON_BIN=/path/to/python   # 装了 spatiaq 的 python
"$PYTHON_BIN" -m unittest -v tests.test_prad tests.test_models tests.test_quantum_circuit tests.test_qubo_qaoa
bash -n run_train_test.sh run_select_qubo.sh run_qaoa.sh run_collect.sh submit_all.sh
```
