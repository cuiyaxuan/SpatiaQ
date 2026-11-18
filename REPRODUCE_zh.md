# 复现五个实验

本指南假设使用带 NVIDIA GPU 的 Slurm 集群。English: [`REPRODUCE.md`](REPRODUCE.md)。

## `experiments/` 里有什么

| 文件夹 | 数据 | 方法代码 |
|---|---|---|
| `PRAD_QAOA_MetricsSpatial` | 前列腺（PRAD） | v10 → `spatiaq.*` |
| `BreastXenium_QAOA_v2_metrics` | 乳腺 Xenium | v10 → `spatiaq.*` |
| `Slice_SEAAD` | SEA-AD MTG MERFISH，按 Section 划分 | v10 → `spatiaq.*` |
| `spatialLIBD_LOSO_HVG3000` | spatialLIBD DLPFC，留一切片 | v11 → `spatiaq.hybrid.*` |
| `Donor_SEAAD` | SEA-AD MTG MERFISH，按 donor 划分 | v11 → `spatiaq.hybrid.*` |

- `src/spatiaq` 里的模块和原项目中共享的代码逐字节相同，只改了 import 行。用同一组随机输入跑"退火 → QAOA 角度训练 → QAOA 下降"，原始代码与 `spatiaq` 的输出哈希完全一致（v10、v11 各验证一次）。
- 各实验文件夹里的其余文件（配置、训练、QUBO/QAOA 各步骤、汇总、Slurm 脚本、测试）都是原流程。种子、默认参数和输出目录结构都没改。输出 h5ad 里的键名（例如 `uns["QuantumReuploadST_v11"]`）沿用原项目的名字。

## 1. 获取代码和数据

```bash
git clone https://github.com/cuiyaxuan/SpatiaQ.git
cd SpatiaQ
```

按根目录 [`README.md`](README.md) 的 **Data** 一节准备输入文件。每个实验通过一个环境变量找到数据：

| 实验 | 变量 |
|---|---|
| `PRAD_QAOA_MetricsSpatial`、`BreastXenium_QAOA_v2_metrics` | `DATA_ROOT`（文件夹） |
| `Slice_SEAAD`、`Donor_SEAAD` | `DATA_PATH`（SEA-AD MERFISH 的 `.h5ad`） |
| `spatialLIBD_LOSO_HVG3000` | `DATA_DIR`（文件夹） |

变量没有设置时，脚本会立即停止，并提示应该设置什么。

## 2. 准备 Python 环境

两种方式任选其一。

### A. 新建环境（`setup_env.sh` → `activate_env.sh` → `check_env_gpu.sh`）

安装在登录节点上做；所有要导入 PyTorch 的操作都放到计算节点上做。

```bash
bash setup_env.sh               # 1. 建 ./.venv，安装 torch 和 ".[experiments]"（需要联网）
source activate_env.sh          # 2. 启用环境（每个新终端、每次 sbatch 之前都要执行）
sbatch check_env_gpu.sh         # 3. 在 GPU 节点上检查：逐个导入并计时、GPU 计算、包测试和五个实验的单元测试
tail -f logs/spatiaq-check-*.log   # 最后出现 SPATIAQ_ENV_OK 就说明全部通过
```

`setup_env.sh` 的可选设置：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `PY_MODULE` | （无） | 提供 Python ≥ 3.9 的 Lmod 模块，例如 `python/gpu/3.11.5` |
| `VENV_DIR` | `.venv` | 环境放在哪里（`activate_env.sh` 读取同一个变量） |
| `TORCH_SPEC` | `torch` | 例如 `TORCH_SPEC="torch==2.4.1"` |
| `TORCH_INDEX_URL` | （无） | 指定 CUDA 版本的 PyTorch 安装源，例如 `https://download.pytorch.org/whl/cu121` |

- `activate_env.sh` 必须用 `source` 执行。它会设置 `PYTHON_BIN`，并让 `LD_LIBRARY_PATH` 只保留基础解释器的 `lib/` 目录。集群的 Python 模块常常把自己的 CUDA、NCCL 库加进 `LD_LIBRARY_PATH`，这些库会盖过 PyTorch 自带的 CUDA 库，导致 `import torch` 卡住。所以启用环境之后，不要再加载 Python 模块。
- 从这个终端提交的 Slurm 任务都会继承这个环境。
- `check_env_gpu.sh` 默认申请 `h100-single` 分区；在其他集群上用 `sbatch -p <GPU 分区> check_env_gpu.sh`。
- 新环境里 NumPy、pandas、scanpy、PyTorch 的版本比原来的新，所以重跑的指标会比单纯 GPU 随机性带来的差别稍大一点。要最接近原结果，请用方式 B。

### B. 装进已有的环境

`--no-deps` 不会改动环境里已有的任何包：

```bash
export PYTHON_BIN=/path/to/python
"$PYTHON_BIN" -m pip install --no-deps .          # 或者用 GitHub Release 里的 wheel
"$PYTHON_BIN" -m spatiaq info
"$PYTHON_BIN" -m unittest discover -s tests -v
```

替换之前装过的 SpatiaQ 时，加上 `--force-reinstall`。

## 3. 运行实验

每个实验都要**进入它自己的文件夹**再运行。没有设置 `PYTHON_BIN` 时：

| 实验 | 使用的解释器 |
|---|---|
| PRAD、BreastXenium、Donor_SEAAD | `PATH` 上的 `python` |
| Slice_SEAAD | `module load conda`，再激活 `$CONDA_ENV`（默认 `pipeline`） |
| spatialLIBD | 本文件夹有 `.venv` 就用它，否则用 `PATH` 上的 `python` |

Slurm 头部写的是原集群的分区：GPU 任务用 `h100-single`，CPU 任务用 `general`。在其他集群上，可以给 `sbatch` 加 `-p` 和 `-A`，或者设置 `SBATCH_PARTITION` / `SBATCH_ACCOUNT`，也可以直接改脚本头部。

| 实验 | 先检查 / 冒烟测试 | 完整运行 |
|---|---|---|
| PRAD | — | `bash submit_all.sh` |
| BreastXenium | — | `bash submit_all.sh` |
| Slice_SEAAD | `sbatch run_smoke.sh`（日志末尾出现 `SMOKE_V11_OK`） | `bash submit_all.sh` |
| spatialLIBD LOSO | `bash submit_with_smoke.sh`（冒烟通过后自动提交全部） | `bash submit_all.sh` |
| Donor_SEAAD | `bash check_env.sh`，再 `bash submit_with_smoke_v11.sh` | `bash submit_all_v11.sh` |

示例：

```bash
source activate_env.sh
export DATA_ROOT=/path/to/PRAD
cd experiments/PRAD_QAOA_MetricsSpatial
"$PYTHON_BIN" -m unittest discover -s tests -t .
bash submit_all.sh
```

冒烟测试只用很小的一部分数据（两张 Section 或两个 donor，几个 epoch），只用来确认每一步都能跑通，它的指标不能和论文结果比较。

### 只跑一组配置

只想检查一组配置、不跑完整网格时（都是种子 42）：

```bash
# PRAD：mid30 / celltypes / 种子 42：训练 → QUBO 选参 → QAOA
cd experiments/PRAD_QAOA_MetricsSpatial
T=$(sbatch --parsable --array=0 run_train_test.sh)
S=$(sbatch --parsable --array=0 --dependency=afterok:$T run_select_qubo.sh)
sbatch --array=0 --dependency=afterok:$S run_qaoa.sh

# BreastXenium：种子 42 的 3 个数据集（数组任务 0、3、6）→ λ 选择 → QAOA
cd ../BreastXenium_QAOA_v2_metrics
T=$(sbatch --parsable --array=0,3,6 run_train.sh)
L=$(sbatch --parsable --array=0 --dependency=afterok:$T run_lambda.sh)
sbatch --array=0 --dependency=afterok:$L run_qaoa.sh

# Slice_SEAAD：种子 42、训练 10%、全部 Section
cd ../Slice_SEAAD
T=$(sbatch --parsable --array=0 run_train.sh)
L=$(sbatch --parsable --array=0 --dependency=afterok:$T run_lambda.sh)
sbatch --array=0 --dependency=afterok:$L run_qaoa.sh

# Donor_SEAAD：种子 42、只跑训练比例 10%、全部 donor
cd ../Donor_SEAAD
export TRAIN_FRACTIONS=0.1
T=$(sbatch --parsable --array=0 run_train_v11.sh)
sbatch --array=0 --dependency=afterok:$T run_qaoa_v11.sh
unset TRAIN_FRACTIONS

# spatialLIBD：第 0 折（测试切片 151673）、种子 42
cd ../spatialLIBD_LOSO_HVG3000
T=$(sbatch --parsable --array=0 run_train.sh)
sbatch --array=0 --dependency=afterok:$T run_qaoa.sh
```

`TRAIN_FRACTIONS` 必须是 `0.1,0.2,…,0.7` 的前缀。Donor 只在开头设一次种子，然后按这个顺序训练各个比例，所以只有前缀才能和完整运行中对应的部分对上。

训练会沿用已经完成的 Section 和检查点。要全新重跑时，先把旧的 `results/` 文件夹挪走，否则已完成的部分会被直接沿用，而不会重新计算。

## 4. 和参考结果对比

```bash
python -m spatiaq compare expected_results/<实验名> experiments/<实验名>/results \
    --pattern '*.csv' --atol 0.01 --report compare_<实验名>.csv
```

最后一行的 summary 会统计一致（`OK`）、有差别（`DIFF`）以及只在一边存在的文件数。预期会有多大的差别，见 [`expected_results/README.md`](expected_results/README.md)。

### 关于 GPU 训练的随机性

分类器在 GPU 上训练。即使代码和种子完全相同，cuDNN 和原子加法也会带来 1e-6 量级的浮点差异，这些差异会传到后面的 QUBO/QAOA 阶段。QUBO 选参和 QAOA 是 CPU 上的 NumPy 计算，在输入相同的前提下是确定的。要逐位检查包里的代码：

1. 把之前一次运行的分类器输出（例如 `results/train/`）复制到一个新的 `results/` 文件夹，只提交后续步骤（去掉 `--dependency`），例如 PRAD 用 `sbatch --array=0 run_select_qubo.sh`：
   - PRAD：`run_select_qubo.sh` → `run_qaoa.sh` → `run_collect.sh`
   - BreastXenium、Slice_SEAAD：`run_lambda.sh` → `run_qaoa.sh` → 后续步骤
   - spatialLIBD：`run_qaoa.sh` → `run_collect.sh`
   - Donor_SEAAD：`run_qaoa_v11.sh` → `run_collect_v11.sh`

   这样 QUBO/QAOA 的输出应该和那次运行完全相同（记录运行时间的列除外）。
2. 从训练开始全部重跑。指标会有微小差别；如果 QUBO 选参时两个 λ 的得分几乎相同，选出的 λ 可能会换成相邻的那一个。
