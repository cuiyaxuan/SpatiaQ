> **SpatiaQ note.** Originally the standalone project `QuantumReuploadST_BreastXenium_QAOA_v2_metrics`. The shared method code now comes from the installed `spatiaq` package (v10: `spatiaq.qubo`, `spatiaq.qaoa_solver`, `spatiaq.models`, …); everything else in this folder is the original pipeline. Run every script from inside this folder. Interpreter: `export PYTHON_BIN=/path/to/python` (default: `python` on `PATH`). Data path: `DATA_ROOT` (required; see the Data section of the top-level README). See `../../REPRODUCE.md` (中文: `../../REPRODUCE_zh.md`).

# QuantumReuploadST BreastXenium QAOA v2 Metrics

这是按 `QuantumReuploadST_BreastXenium_QAOA_v1` 扩展的独立项目，最终模型仍严格为：

> 经典 + 空间量子并联分类头 `spatial_q_hybrid`（star 纠缠） → 带层序约束的 QUBO 空间平滑（k=50） → QAOA 求解

三组数据分别用各自的 `diag20` 训练分类器，并在各自 `full` 中严格去除 diag20 细胞后测试，不跨数据集共享训练细胞或分类器。

## 四个步骤

1. `run_train.sh`：3 数据集 × 3 seeds（42/43/44），GPU 训练 `spatial_q_hybrid`，保存 full-minus-diag20 的分类概率。
2. `run_lambda.sh`：扫描 λ={0.25,0.5,1,2,4,8}、w2={1,3}，k=50。每个目标数据集只用另外两个数据集的测试准确率选择参数；模拟退火只用于快速选参。
3. `run_qaoa.sh`：QAOA 深度 3、块最多 3 个细胞、16 shots、3 sweeps，产生最终 QUBO 平滑标签。最终报告的平滑结果不来自模拟退火。
4. `run_collect.sh`：分别汇总三个数据集、三个 seed 的 classifier 与 QAOA 指标。
5. `run_export_h5ad.sh`：把所有标签、概率、共识预测和指标写入三个新的 full h5ad。
6. `run_visualize.sh`：使用 `sc.pl.spatial` 生成空间标签、错误、置信度和各 seed 对比 PNG。

## v2 新增的指定指标

`test_final` 表示 `spatial_q_hybrid` 原始分类；`test_refined` 表示 QUBO + QAOA 最终分类。每个数据集、每个 seed 输出以下精确列名：

```text
test_final_ARI
test_final_NMI
test_final_AMI
test_final_FMI
test_final_Completeness
test_final_Homogeneity
test_final_Accuracy
test_final_Precision
test_final_Recall
test_final_F1
test_final_MCC
test_final_PR-AUC
test_refined_ARI
test_refined_NMI
test_refined_AMI
test_refined_FMI
test_refined_Completeness
test_refined_Homogeneity
test_refined_Accuracy
test_refined_Precision
test_refined_Recall
test_refined_F1
test_refined_MCC
test_refined_PR-AUC
```

Precision、Recall 和 F1 使用 weighted average，与项目原有 `compute_all_metrics` 定义一致。`test_final_PR-AUC` 使用分类器 softmax；`test_refined_PR-AUC` 使用 QUBO 条件平滑概率，不使用离散标签伪造概率。

输出表：

- `results/final/requested_metrics_per_seed.csv`：3 数据集 × 3 seeds 的完整指定指标；
- `results/final/requested_metrics_summary.csv`：每个数据集的 mean ± std；
- `results/final/requested_metrics_comparison.csv`：每个 seed 的 refined − final 差值；
- `results/final/requested_metrics_comparison_summary.csv`：差值的分数据集汇总。

## Annotation 的层序

QUBO 的层序惩罚必须知道 Annotation 的先后顺序。最推荐在服务器建立文本文件，每行一个标签，例如：

```text
Normal
InSitu
Invasive
```

然后提交：

```bash
ANNOTATION_ORDER_FILE=/absolute/path/annotation_order.txt bash submit_all.sh
```

同一个文件可以包含某个数据集没有的标签，但必须包含每个 diag20 中出现的全部标签。

如果不提供该文件，程序会**仅使用相应 diag20 训练数据**：计算空间坐标 PC1，并按每个 Annotation 的 PC1 中位数产生稳定顺序。该顺序和来源写入每个运行的 `run_metadata.json`、`classifier_output.npz` 和 QAOA 输出，便于审计。自动空间顺序是可运行的默认方案，但若 Annotation 有明确生物学顺序，应提供文本文件。

## 服务器运行

数据目录用 `DATA_ROOT` 指定（必须设置）：

```bash
export DATA_ROOT=/path/to/BreastXenium
```

Python：`export PYTHON_BIN=/path/to/python`（装了 spatiaq 的 python；不设置则用 PATH 上的 python）。

运行：

```bash
cd SpatiaQ/experiments/BreastXenium_QAOA_v2_metrics
export PYTHON_BIN=/path/to/python
mkdir -p logs
bash submit_all.sh
```

任务依赖为：9 个训练任务 → 3 个 λ 选择任务 → 3 个 QAOA 任务 → 汇总 → h5ad 导出 → PNG 可视化。所有脚本申请 16 CPU、128 GB、24 小时；训练任务申请 1 张 GPU，用 `h100-single` 分区，其余步骤用 `general` 分区（IU Quartz 的分区名；其他集群提交时用 `-p` 覆盖）。

可覆盖路径：

```bash
DATA_ROOT=/new/data/path PYTHON_BIN=/new/venv/bin/python bash submit_all.sh
```

## 输出

- `results/train/<dataset>/seed<seed>/classifier_output.npz`：测试细胞坐标、真值、类别、分类概率和层序。
- `results/lambda/lambda_selection_seed<seed>.csv`：跨数据集选择的 λ、w2。
- `results/qaoa/<dataset>/seed<seed>/predictions.csv.gz`：每个测试细胞的 classifier 与最终 QAOA 标签。
- `results/qaoa/<dataset>/seed<seed>/probabilities.npz`：分类概率、QUBO 条件后验和 QAOA 测量边缘概率。
- `results/qaoa/<dataset>/seed<seed>/metrics.csv`：Accuracy、Balanced Accuracy、macro/weighted Precision、Recall、F1、MCC、Kappa、ARI/NMI/AMI/FMI、Completeness、Homogeneity、跨层错误率、log-loss、Brier、QUBO 能量和 QAOA 最优命中率。
- `results/final/per_dataset_per_seed.csv` 与 `summary_by_dataset.csv`：三个数据集分开汇总。

## 导出带标签和概率的 h5ad

QAOA 运行完成后执行：

```bash
sbatch run_export_h5ad.sh
```

或直接运行：

```bash
$PYTHON_BIN export_results_h5ad.py --data-root "$DATA_ROOT"
```

生成 `results/final/h5ad/<dataset>_full_quantum_qaoa_predictions.h5ad`。文件保留原始 full h5ad 的表达矩阵和元数据，并新增：

- `obs['quantum_model_split']`：`train_diag20` 或 `test_full_minus_diag20`；
- 每个 seed 的 `pred_classifier_s*`、`pred_qaoa_s*`、置信度及是否被 QAOA 改变；
- `obs['pred_classifier_ensemble']`：三 seed 平均分类概率的 argmax；
- `obs['pred_qaoa_consensus']`：三 seed QAOA 多数投票；
- `obs['agreement_qaoa_consensus']` 与 `conf_qaoa_consensus`；
- 每个 seed 及三 seed 平均的 `obsm['prob_classifier_*']`、`prob_smoothed_*`、`prob_qaoa_measure_*`；
- `uns['breastxenium_quantum_model']`：类别顺序、层序、指标、λ 选择和导出说明。

所有概率矩阵的列顺序均为 `uns['breastxenium_quantum_model']['classes']`。diag20 训练细胞的新增预测和概率为缺失值，防止将训练细胞误当作独立测试结果。

## sc.pl.spatial PNG

自动生成在 `results/final/spatial_png/`，每个数据集四张：

- `<dataset>_labels_spatial.png`：Annotation 真值、test_final、test_refined；
- `<dataset>_errors_spatial.png`：final 正误、refined 正误、QAOA 是否改变标签；
- `<dataset>_confidence_spatial.png`：final 置信度、refined 置信度、三 seed 一致率；
- `<dataset>_all_seeds_spatial.png`：seed 42/43/44 的 final 与 refined 六面板对比。

所有图片仅绘制 `full - diag20` 独立测试细胞，避免把训练区与测试结果混在一起。

## 复用已经完成的 v1 结果（无需重新训练/QAOA）

将 v1 的完整 `results/` 复制到本项目目录后运行：

```bash
sbatch run_postprocess_existing.sh
```

该任务依次执行：重新计算 24 个指定指标 → 汇总比较表 → 导出三个 h5ad → `sc.pl.spatial` PNG。它不会修改模型、重新训练或重新执行 QAOA；只利用已有逐细胞标签和概率生成新增结果。

细胞匹配仍执行严格防泄漏检查：优先唯一 `obs_names`，失败才用唯一空间坐标；diag20 不能全部一一匹配到 full 时任务直接停止。基因集合必须相同，顺序不同会自动对齐。
