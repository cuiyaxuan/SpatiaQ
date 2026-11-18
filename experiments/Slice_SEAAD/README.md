> **SpatiaQ note.** Originally the standalone project `QuantumReuploadST_Slice_SEAAD`. The shared method code now comes from the installed `spatiaq` package (v10: `spatiaq.qubo`, `spatiaq.qaoa_solver`, `spatiaq.models`, …); everything else in this folder is the original pipeline. Run every script from inside this folder. Interpreter: `export PYTHON_BIN=/path/to/python`; if unset, the scripts `module load conda` and activate `CONDA_ENV` (default `pipeline`). Data path: `DATA_PATH` (required; see the Data section of the top-level README). See `../../REPRODUCE.md` (中文: `../../REPRODUCE_zh.md`).

# Slice_SEAAD — SEA-AD MTG MERFISH，按 Section 划分，训练比例 10–70 %，24 项测试指标 + 空间图

> 命名说明：本文中的 “v11” 指原项目自己的迭代版本（作业名 `v11train`、日志里的 `SMOKE_V11_OK` 都沿用它），**不是**包里的 v11 代码（`spatiaq.hybrid`）。本实验使用的是包里的 v10 代码（`spatiaq.qubo` 等）。

模型与 v10 相同（参数完全一致），不读取任何旧版本的结果，从头训练：

> 经典 + 空间量子并联分类头（`spatial_q_hybrid`） → 带层序约束的 QUBO 空间平滑（k = 50） → 由 QAOA 求解（稳健的可迁移角度）

v11 新增：
- 训练比例 **10 / 20 / 30 / 40 / 50 / 60 / 70 %**（test = 其余细胞），3 个种子。
- 每张 Section 的 24 项测试指标 `test_final_*`（分类器）和 `test_refined_*`（QUBO + QAOA 平滑），12 项为 ARI, NMI, AMI, FMI, Completeness, Homogeneity, Accuracy, Precision, Recall, F1, MCC, PR-AUC（计算方式与原始代码完全相同：Precision / Recall / F1 为 weighted，PR-AUC 为 macro）。
- `sc.pl.spatial` 空间图 PNG：原始图、训练/测试图、分类后的图；以及指标随训练比例变化的曲线图。

## 名词：final 与 refined

| 前缀 | 预测 | PR-AUC 用的概率 |
|---|---|---|
| `test_final_*` | 分类器 `spatial_q_hybrid` 的 argmax | 分类器概率 `prob_classifier` |
| `test_refined_*` | QUBO 平滑（k = 50）由 QAOA 求解后的最终层 | 校准后的平滑概率 `prob_smoothed` |

原始流程里的 refined 是 kNN 多数投票；本项目里的 refined 换成了 QUBO + QAOA。`main.py` 内部仍保留 kNN refine 列（没有删，以免改动已验证的训练代码），但它不计算指标、不导出、不画图。

## 流程

所有步骤都按 **3 个种子 × 7 个训练比例 = 21 个数组任务** 并行（`array_task.sh`：任务号 i → 种子 = [42,43,44][i / 7]，训练比例 = [10,…,70][i % 7] %）。后一步的任务 i 只等前一步的任务 i 完成。

| 步骤 | 脚本 | 资源 | 内容 |
|---|---|---|---|
| 1 | `main.py`（`run_train.sh`） | GPU，数组 0-20 | 每个 Section 从头训练 `spatial_q_hybrid`（star 纠缠，9 量子比特邻域电路 + quantum-inspired walk） |
| 2 | `step2_select_lambda.py`（`run_lambda.sh`） | CPU，数组 0-20 | 跨供体选 QUBO 权重：λ ∈ {0.25,…,8} × w2 ∈ {1,3}，k = 50，λ_eff = λ·8/k |
| 3 | `step3_qaoa_smoothing.py`（`run_qaoa.sh`） | CPU，数组 0-20 | 整张 Section 的 QUBO 由 QAOA 求解（块 ≤ 3 细胞，深度 3，16 shots，3 轮，稳健迁移角度）+ 每个细胞的概率 |
| 4 | `step4_export_h5ad.py`（`run_export.sh`） | CPU | h5ad + 24 项测试指标 + 汇总表 |
| 5 | `step5_plots.py`（`run_plots.sh`） | CPU | `sc.pl.spatial` 空间图 + 指标曲线 |

第 2 步里的模拟退火只用来挑选 λ，报告的平滑结果全部来自第 3 步的 QAOA。

## 服务器运行

```bash
cd SpatiaQ/experiments/Slice_SEAAD
export PYTHON_BIN=/path/to/python          # 装了 spatiaq 的 python；不设置则激活 conda 环境 $CONDA_ENV（默认 pipeline）
mkdir -p logs
sbatch run_smoke.sh                       # 冒烟测试（约 1-2 小时）：单元测试 + 2 张小 Section 跑完 1→5 步
grep SMOKE_V11_OK logs/v11smoke-*.log     # 出现才继续
bash submit_all.sh                        # 21 个训练任务 → λ → QAOA → 导出 → 画图，自动依赖
```

断点续跑：任何任务中断，重新提交同一个任务号即可（训练跳过已完成的 Section；QAOA 用 `--resume`；画图跳过已存在的 PNG）。

```bash
sbatch --array=9 run_train.sh            # 只重跑任务 9（种子 43、训练 30 %）
sbatch --array=0-20 run_qaoa.sh          # 继续所有 QAOA
sbatch run_export.sh && sbatch run_plots.sh
PLOT_ARGS="--seeds 42 43 44" sbatch run_plots.sh   # 三个种子都画分类图（默认只画种子 42）
```

数据路径可用 `DATA_PATH=...` 覆盖；不复制表达矩阵：`EXPORT_ARGS=--no-expression sbatch run_export.sh`。如果集群限制同时运行的 GPU 任务数，可在 `submit_all.sh` 里把 `--array=0-20` 改成 `--array=0-20%6`。

## 输出

```
results/train/spatial_q_hybrid_seed{42,43,44}/   分类器的逐 Section 预测与概率
results/lambda/lambda_selection_*.csv           每张 Section 选中的 (λ, w2)
results/train/.../test<XX>/                     每个训练比例一个文件夹（test90 = 训练 10 %）
results/qaoa/per_section_*_t<pct>.csv           每张 Section 的指标（分类器 vs QAOA 平滑）
results/qaoa/labels_*/*.csv.gz                  每个细胞的 QAOA 最终层标签
results/qaoa/labels_*/*_prob.npz                每个细胞的 log 后验（T = 1，第 4 步校准）和 QAOA 测量概率
results/qaoa/qaoa_angles_*.json                 迁移使用的 QAOA 角度
results/final/SEAAD_MTG_MERFISH_quantum_layer_model.h5ad   ← 最终结果
results/final/test_metrics_by_section.csv       ★ 24 项测试指标：每个种子 × 训练比例 × Section 一行
results/final/test_metrics_by_run.csv           每个种子 × 训练比例：Section 平均
results/final/test_metrics_summary.csv          每个训练比例：三种子的 mean 和 sd
results/final/test_metrics_summary_mean.csv     ★ 每个训练比例一行，列顺序 = test_final_ARI … test_refined_PR-AUC
results/final/test_metrics_final_vs_refined.csv 每项指标 refined − final，Section 配对 Wilcoxon 检验
results/final/*.csv                             其它汇总表（温度校准、λ、逐层 F1 等）
results/figures/test_metrics_vs_train_fraction.png   12 项指标随训练比例的曲线（final vs refined）
results/figures/spatial/<Section>/              空间图（见下）
for_claude_v11.tar.gz                           汇总表打包（发给我评估）
```

### h5ad 结构

细胞与原始 h5ad 完全一致（同顺序，保留原有 X / obs / obsm / var）。每个运行 = 一个种子 × 一个训练比例，命名 `s{seed}_t{百分比}`，例如 `s42_t30`。不在该运行中的细胞为 NaN / 缺失。

| 位置 | 名称 | 含义 |
|---|---|---|
| obs | `split_{run}` | train / test 划分（层感知空间留出） |
| obs | `pred_classifier_{run}` | 分类器预测层（argmax） |
| obs | `conf_classifier_{run}` | 该层的分类器概率 |
| obs | `pred_qaoa_{run}` | **最终层**（QUBO 平滑，QAOA 求解） |
| obs | `conf_qaoa_{run}` | 最终层的平滑后概率（= `prob_smoothed` 在最终层上的值） |
| obs | `changed_by_qaoa_{run}` | 1 = 被平滑改变，0 = 未变，NaN = 不在运行中 |
| obs | `pred_qaoa_t{10,…,70}` | 三个种子的多数投票（平票取第一个种子） |
| obs | `agreement_qaoa_t{10,…,70}` | 与多数投票一致的种子比例 |
| obs | `conf_qaoa_t{10,…,70}` | 投票层的种子平均平滑概率 |
| obsm | `prob_classifier_{run}` | 分类器对每一层的概率（平滑前） |
| obsm | `prob_smoothed_{run}` | **平滑后每一层的概率**（推荐使用，见下） |
| obsm | `prob_qaoa_{run}` | QAOA 电路测量得到的每一层概率 |
| obsm | `prob_smoothed_t{10,…,70}` | `prob_smoothed` 的三种子平均 |
| uns | `quantum_layer_model` | `test_metrics_by_section`, `test_metrics_by_run`, `test_metrics_summary`, `test_metrics_final_vs_refined`, `layers`, `runs`, `per_section_metrics`, `per_run`, `summary`, `paired_test_qaoa_vs_classifier`（Wilcoxon）, `per_layer`, `lambda_selection`, `qaoa_angles_json`, `settings_json` |

所有 `prob_*` 矩阵的列顺序都 = `uns['quantum_layer_model']['layers']`，每行和为 1；该 Section 没有的层概率为 0；不在该运行中的细胞为 NaN。

### 每个 spot 属于各层的概率

- `prob_classifier`：分类器 softmax，p_cls,i(c)。
- `prob_smoothed`（推荐）：QUBO 在 QAOA 解处的条件后验，并做了温度校准。把其它细胞固定为 QAOA 的最终层：
  p_i(c) ∝ [p_cls,i(c) · exp(−λ_eff · Σ_{j∈kNN(i)} W(c, y_j))]^(1/T)。
  - T = 1 时，就是分类器概率被 50 个邻居的层序惩罚重新加权（λ = 0 时完全等于分类器概率）。但 50 个邻居的惩罚累加起来很大，T = 1 的后验几乎是 one-hot，平滑错的细胞会"错得很自信"（冒烟测试里 log-loss 达到 2–4）。
  - 所以第 4 步用和选 λ 相同的跨供体两折选温度 T：每一折用另一折 test 细胞的 log-loss 来选，不用本 Section 的标签。网格 T = 0.25…64，结果存在 `temperature_selection.csv` 和 `uns[...]['temperature_selection']`。
  - 温度缩放不改变 argmax，所以最终层、准确率都不变，只让概率大小更可信。
  - 未校准的 T = 1 版本只作为对照指标保留：`smoothed_T1_log_loss` / `smoothed_T1_brier`。
- `prob_qaoa`：真正从量子电路得到的概率。每个块（邻居固定为最终层）用迁移角度制备 QAOA 态，取 |ψ|² 对每个细胞的边缘分布。低深度 QAOA 的分布较分散，所以它反映的是"电路测量概率"，不是校准过的置信度；做下游分析请用 `prob_smoothed`。

per-Section 表和 summary 里另外给出 test 细胞上的 log-loss 和 Brier 分数（`classifier_*` / `smoothed_*`（校准后）/ `smoothed_T1_*` / `qaoa_measure_*`），以及每张 Section 用的温度 `smoothed_temperature`。

所有指标只在每次运行的 **test 细胞**上计算。除 24 项指标外，`per_section_metrics.csv` 里还有 macro-F1、跨层错误率（预测与真值相差 ≥ 2 层的比例）和 QAOA 每块命中最优解的比例。

### 空间图（`results/figures/spatial/<Section>/`）

| 文件 | 内容 |
|---|---|
| `<Section>_original.png` | 原始图：真实层 |
| `<Section>_train<pct>_split.png` | 训练/测试图：该训练比例的 train / test / unlabeled（划分与种子无关） |
| `<Section>_train<pct>_s<seed>_classified.png` | 分类后的图：真实层 \| 分类器（final）\| QUBO + QAOA（refined），标题给出该 Section 的 test Accuracy 和 ARI |

每张 Section 共 1 + 7 + 7 = 15 张（默认只画种子 42），69 张 Section 约 1000 张 PNG。所有图里同一层颜色固定；点大小 `--spot-size 150` 与原始代码一致。

### 读取示例

```python
import scanpy as sc, pandas as pd
a = sc.read_h5ad("results/final/SEAAD_MTG_MERFISH_quantum_layer_model.h5ad")
m = a.uns["quantum_layer_model"]
print(pd.DataFrame(m["summary"]))
P = pd.DataFrame(a.obsm["prob_smoothed_t30"], index=a.obs_names, columns=m["layers"])  # 每个 spot × 每层概率
test = a.obs["split_s42_t30"] == "test"
acc = (a.obs.loc[test, "pred_qaoa_s42_t30"].astype(str) == a.obs.loc[test, "Layer annotation"].astype(str)).mean()
print(pd.DataFrame(m["test_metrics_summary"]))      # 24 项指标的汇总
```

## 文件

- 本文件夹：`config.py`, `main.py`（训练驱动）, `step2_select_lambda.py`, `step3_qaoa_smoothing.py`, `step4_export_h5ad.py`, `step5_plots.py`, `step5b_plots_scanpy_style.py`
- 来自 `spatiaq` 包（v10）：`engine`, `models`, `quantum_circuit`, `utils`, `spatial_split`, `soft_evaluation`, `metrics`, `predictions_io`, `qubo`, `qaoa_angles`, `qaoa_solver`
- 测试：`tests/`（`test_pipeline_smoke.py` 在合成数据上跑完整 1→5 步，并核对 `test_final_*` 与 `main.py` 自己算的一致）；`pick_smoke_sections.py` 为冒烟测试挑两张小 Section
- Slurm：`array_task.sh`, `run_smoke.sh`, `run_train.sh`, `run_lambda.sh`, `run_qaoa.sh`, `run_export.sh`, `run_plots.sh`, `submit_all.sh`；可选的 `run_plots_scanpy.sh`（用 scanpy 默认风格重画空间图到 `results/figures_scanpy2`，需先完成第 4 步）
