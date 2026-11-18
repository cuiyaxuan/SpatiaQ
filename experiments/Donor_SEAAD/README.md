> **SpatiaQ note.** Originally the standalone project `QuantumReuploadST_Donor_SEAAD`. The shared method code now comes from the installed `spatiaq` package (v11: `spatiaq.hybrid.model`, `spatiaq.hybrid.qaoa_core`); everything else in this folder is the original pipeline. Run every script from inside this folder. Interpreter: `export PYTHON_BIN=/path/to/python` (default: `python` on `PATH`). Data path: `DATA_PATH` (required; see the Data section of the top-level README). See `../../REPRODUCE.md` (中文: `../../REPRODUCE_zh.md`).

# QuantumReuploadST v11：10%–70% 训练比例、完整测试指标与空间图

这是一个从零训练、只保留最终方法的独立项目：

```text
Donor 级共享 Spatial Transformer
  + 经典与空间量子并联分类头 spatial_q_hybrid
  + 带层序约束的 Section 级 QUBO（k=50）
  + 分块 QAOA 求解
```

项目不读取 v3–v8、donor_v1 或其他目录中的模型、checkpoint、CSV 或 h5ad。代码中不包含 linear、GNN、纯量子头、kNN 平滑、exact-block、SA baseline 等对照模型。经典退火只在 `qaoa.py` 内部用于跨 Donor 选择 QUBO 的 `(lambda, w2)`，不会作为预测方法输出。

## 模型和实验设计

- 同一 Donor 的多个 Section 共享一套 `spatial_q_hybrid` 参数。
- 每个 Section 独立标准化坐标、构建 8 邻居图，不产生跨 Section 空间边。
- 9 个 qubit 分别对应中心 spot 和 8 个邻居，使用三层星形 RZZ 电路。
- 经典中心分支与量子分支通过可学习 gate 并联。
- 损失包含类别加权交叉熵、掩码基因重建和空间一致性。
- 训练比例依次为 10%、20%、30%、40%、50%、60%、70%，随机种子为 42、43、44。
- QUBO 使用 k=50，层序惩罚参数由另一组 Donor 选择。
- QAOA 使用不超过 3 个 spot 的连通块、深度 3、每块 16 次采样。

分类头和 QAOA 默认都是 statevector 模拟，不代表真实量子硬件运行。

## h5ad 输出

每个种子产生：

```text
results/seed42/classifier_predictions.h5ad
results/seed42/final_predictions.h5ad
results/seed43/final_predictions.h5ad
results/seed44/final_predictions.h5ad
```

最终三种子共识文件为：

```text
results/final/QuantumReuploadST_v11_consensus.h5ad
```

对每个训练比例（例如 `train10`），最终共识 h5ad 包含：

```text
obs["v11_consensus_split_train10"]
obs["v11_consensus_spatial_q_hybrid_label_train10"]
obs["v11_consensus_qaoa_label_train10"]
obs["v11_qaoa_label_seed42_train10"]
obs["v11_qaoa_label_seed43_train10"]
obs["v11_qaoa_label_seed44_train10"]
obsm["v11_consensus_spatial_q_hybrid_probabilities_train10"]
```

概率矩阵每行对应一个 spot，每列对应一个类别。类别顺序和字段含义记录在：

```text
uns["QuantumReuploadST_v11"]["schema"]["train10"]
```

为了便于不读取 `obsm` 的程序使用，每个类别的概率也同时保存为 `obs` 列：

```text
v11_consensus_probability_train10_L1
v11_consensus_probability_train10_L2_3
...
v11_consensus_probability_train10_WM
```

这些概率是 `spatial_q_hybrid` 在 QUBO/QAOA 之前输出的 softmax 概率。QAOA 输出的是空间平滑后的最终硬标签，并不天然产生经过校准的全局类别后验概率。字段：

```text
v11_consensus_qaoa_label_classifier_probability_train10
```

给出分类头对最终 QAOA 标签的支持概率，但不能解释为 QAOA 后验概率。

## 数据路径

数据文件用 `DATA_PATH` 指定（必须设置）：

```bash
export DATA_PATH=/path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad
```

AnnData 必须包含：

- `obs["Section"]`
- `obs["Donor ID"]`
- `obs["Layer annotation"]`
- `obsm["spatial"]`

## 环境

所有 Slurm 脚本都使用 `PYTHON_BIN` 指定的解释器（默认是 `PATH` 上的 `python`），不需要 Conda，也不会创建 `.venv`。提交前先检查环境：

```bash
cd SpatiaQ/experiments/Donor_SEAAD
export PYTHON_BIN=/path/to/python    # 装了 spatiaq 的 python
bash check_env.sh                    # 导入依赖和 spatiaq，并运行单元测试；不安装任何东西
```

## Smoke test

Smoke test 使用两个较小 Donor、50% 训练比例和 3 epochs，执行完整训练、QUBO、QAOA、h5ad 写入和共识汇总：

```bash
mkdir -p logs
sbatch run_smoke_v11.sh
tail -f logs/v11smoke-*.log
```

成功标志：

```text
V11_SMOKE_OK
```

## 正式运行

推荐使用 smoke 门禁提交：

```bash
bash submit_with_smoke_v11.sh
```

该脚本先提交完整的 smoke test。只有 smoke 成功产生全部指标列、共识 h5ad 和
三类空间 PNG 后，正式训练才会因 `afterok` 依赖而开始。若 smoke 失败，正式训练
保持 `DependencyNeverSatisfied`，不会消耗大规模训练资源。

如果已经单独完成并检查过 smoke，也可以直接提交正式任务：

```bash
bash submit_all_v11.sh
```

任务链：

```text
v11train seed42/43/44
  -> v11qaoa seed42/43/44
  -> v11collect 三种子共识 h5ad
```

训练脚本使用指定的 H100 配置：

```bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
```

为避免依赖服务器上未确认的 CPU 分区名称，训练、QAOA 和汇总脚本全部按 `h100-single`（IU Quartz 的 GPU 分区）、8 CPU、200G 配置提交；在其他集群上用 `sbatch -p` 覆盖分区。QUBO/QAOA 本身主要使用 CPU，分配到的 GPU 不参与这一阶段；如果之后确认了可用的 CPU 分区，可再把 `run_qaoa_v11.sh` 和 `run_collect_v11.sh` 改到 CPU 分区以节省 GPU 资源。

训练 checkpoint 每 20 epochs 保存；重新提交同一种子会从本项目自己的 checkpoint 续跑。训练任务在 48 小时到期前收到 USR1 后会自动重新排队。QAOA 每完成一个 Section 保存一个 `.npz`，重新提交会跳过已经完成的 Section。

## 查看最终 h5ad

```bash
"$PYTHON_BIN" inspect_h5ad.py \
  results/final/QuantumReuploadST_v11_consensus.h5ad
```

## 测试集指标

`final` 表示神经分类头的原始预测，`refined` 表示经过 Section 级
QUBO/QAOA 空间优化后的预测。`results/final/final_metrics.csv` 每个训练比例一行，
包含以下字段：

```text
test_final_ARI test_final_NMI test_final_AMI test_final_FMI
test_final_Completeness test_final_Homogeneity test_final_Accuracy
test_final_Precision test_final_Recall test_final_F1 test_final_MCC
test_final_PR-AUC
test_refined_ARI test_refined_NMI test_refined_AMI test_refined_FMI
test_refined_Completeness test_refined_Homogeneity test_refined_Accuracy
test_refined_Precision test_refined_Recall test_refined_F1 test_refined_MCC
test_refined_PR-AUC
```

Precision、Recall、F1 和 PR-AUC 使用 macro 平均。`test_final_PR-AUC` 使用分类头
softmax 概率进行 one-vs-rest average precision；QAOA 只输出硬标签，因此
`test_refined_PR-AUC` 使用 refined 标签的 one-hot 分数计算，属于硬预测 PR-AUC。

结果文件：

```text
results/final/final_metrics.csv
results/final/final_per_layer.csv
```

每个种子的 QUBO 选择、QAOA 命中率和逐 Section 指标保存在各自的 `results/seedXX/` 中。

## `sc.pl.spatial` PNG

汇总任务会自动调用 `sc.pl.spatial`，在下面目录为每个训练比例、每个 Section
生成三类 PNG：

```text
results/final/spatial_png/train10/<Section>__original.png
results/final/spatial_png/train10/<Section>__train_test.png
results/final/spatial_png/train10/<Section>__classified.png
```

- `original`：原始 `Layer annotation`。
- `train_test`：该比例的 train/test 空间划分。
- `classified`：同一张图中并列展示 final 与 refined 分类结果。

`train20` 到 `train70` 使用相同的目录结构。绘图使用无界面的 `Agg` 后端，适合
Slurm 节点直接保存 PNG。

如需用 scanpy 带边框的风格另外重画一套（输出到 `results/final/spatial_png_scanpy_framed`，不改动 `spatial_png`）：

```bash
bash run_replot_scanpy.sh            # 当前节点直接运行
sbatch submit_replot_scanpy_gpu.sh   # 或作为 Slurm 任务提交
```
