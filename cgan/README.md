# Conductive Fiducial Marker cGAN 工具包（训练 + 导出可视化）中文超详细教程

> 目标：训练一个 **条件 GAN（cGAN）**，完成 **Template / Marker（128×128）→ Blob（32×32）** 的映射；训练后保存生成器权重，并从测试集抽样导出 **Template / Real / Fake** 三联图，便于快速检查效果或发给同学/师兄。

本仓库核心文件：

- `train_cgan.py`：训练 cGAN，并保存生成器权重到 `models/generator_weights_latest.h5`
- `export_cgan_samples.py`：加载权重，抽样生成 Fake Blob，并把三联图保存到 `samples_cgan/`
- `submit_train.sbatch`：SLURM 提交训练任务（超算/集群）
- `submit_export.sbatch`：SLURM 提交导出任务（超算/集群）

---

## 0. 你需要先知道的关键点（避免踩坑）

### 0.1 本版本训练脚本与“旧版本”的核心区别（非常重要）

`train_cgan.py` 开头已经说明了这个版本的设计目的：**降低内存占用**、**减少磁盘 I/O**。具体区别如下：

1. **不再在 DataFrame 里保存 Marker 列**（旧版本通常会把 marker 图像写进 df，容易占用几十 GB 内存）。
2. **DataGenerator 在每个 batch 内动态调用 `simulate.load_tag(...)` 生成 Marker**（训练时即时生成，内存压力小）。
3. **不再保存巨大的 `df_used.pkl`**，训练结束只保存 `generator_weights_latest.h5`。  
   因此：**评估/导出阶段需要重新从 `data/` 读入并按同样随机种子重建 train/test 划分**（本仓库的导出脚本已做到一致划分）。

### 0.2 你必须准备的两类数据（缺一不可）

1. **训练数据（pkl）**：只会读取 `data/` 下的两份文件，并且使用全部样本：  
   - `data/16h5_training.pkl`  
   - `data/36h11_training.pkl`

2. **Marker 图片/资源**：脚本会在运行时调用 `simulate.load_tag(..., MARKER_PATH="./markers_official/")`  
   因此你必须准备好：  
   - `markers_official/` 目录及其内部结构（要与 `simulate.load_tag` 的读取规则一致）

> 常见报错：`File ... does not exist`  
> 这几乎一定是 **MARKER_PATH 路径不对** 或 **markers_official 里的文件结构/命名不符合 simulate.load_tag 规则**（详见本文的“故障排查”章节）。

---

## 1. 推荐的仓库目录结构（强烈建议按这个放）

在仓库根目录（项目根目录）建议至少包含：

```
.
├── train_cgan.py
├── export_cgan_samples.py
├── submit_train.sbatch
├── submit_export.sbatch
├── simulate.py
├── process.py
├── data/
│   ├── 16h5_training.pkl
│   └── 36h11_training.pkl
├── markers_official/
│   └── ...（你的 marker 资源文件，结构需与 simulate.load_tag 一致）
├── models/
│   └── generator_weights_latest.h5   （训练后生成；也可手动放入用于推理）
├── samples_cgan/
│   └── sample_00.png ...             （导出脚本生成）
├── training_checkpoints/             （预留目录：当前脚本主要存权重到 models/）
└── logs/                             （预留目录：当前脚本主要打印到 stdout）
```

> 说明：`train_cgan.py` 会自动创建以下目录（若不存在）：`training_checkpoints/`, `models/`, `logs/`。  
> `export_cgan_samples.py` 会自动创建 `samples_cgan/`。

---

## 2. 环境安装（本地 / 服务器通用）

### 2.1 Python 与 TensorFlow 版本建议

- Python：建议 `3.8 ~ 3.11`（与你现有环境保持一致即可）
- TensorFlow：使用你现有可跑通训练的版本即可（本项目代码使用 `tf.keras`，通常 TF2.x）

### 2.2 Conda（推荐）创建环境

```bash
conda create -n cfm python=3.10 -y
conda activate cfm
```

安装依赖（示例）：

```bash
pip install numpy pandas tqdm matplotlib tensorflow
```

> 如果你已经有可用环境（如你在 sbatch 里用的 `conda activate cfm`），直接跳过即可。

### 2.3 检查 GPU（可选，但推荐）

在环境里运行：

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.experimental.list_physical_devices('GPU'))"
```

- 如果能看到 GPU 列表，说明 TF 能用 GPU
- 看不到也没关系：脚本会自动退回 CPU（只是训练慢很多）

> 训练/导出脚本都包含 GPU 配置逻辑：  
> - 如果检测到 GPU：使用第 0 块 GPU，并开启 memory growth  
> - 如果配置失败或无 GPU：自动使用 CPU

---

## 3. 数据准备（必须）

### 3.1 准备训练 pkl 文件

把以下两个文件放到仓库根目录的 `data/` 下：

- `data/16h5_training.pkl`
- `data/36h11_training.pkl`

**脚本只会读这两份**，并且 **两份里的样本全部使用**。

### 3.2 pkl 数据格式要求（你必须确认）

训练与导出脚本都会假设 DataFrame 至少包含以下列（字段名区分大小写）：

- `Blob`：32×32 的图（通常为 0~255 的 uint8 / int / float 都行，脚本会转 float32 并归一化）
- `Size`
- `MarkerType`
- `Id`
- `Angle`

其中：
- `Blob` 用于真实目标（Real Blob）
- `Size / MarkerType / Id / Angle` 用于 `simulate.load_tag(...)` 动态生成 Marker（Template）

如果你的 pkl 列名不同，你需要：
- 要么在 pkl 里改列名；
- 要么在脚本里改 `row.Blob`、`row.Size` 等访问方式。

---

## 4. Marker 资源准备（必须）

### 4.1 目录要求

确保仓库根目录存在：

```
markers_official/
```

并且其内部文件结构能被 `simulate.load_tag(...)` 正确找到。

### 4.2 如何验证 markers_official 没问题（强烈建议先做）

在仓库根目录运行一个最小测试（需你替换成实际存在的一条配置）：

```bash
python - << 'PY'
import simulate
MARKER_PATH = "./markers_official/"
# 下面参数需替换为你的数据中真实会出现的组合：
img = simulate.load_tag(Size=4, MarkerType="tag16h5", Id=0, Angle=0, MARKER_PATH=MARKER_PATH)
print("ok, marker shape:", getattr(img, "shape", None))
PY
```

如果这里就报 `File ... does not exist`：
- 说明你的 `markers_official/` 不符合 `simulate.load_tag` 的读取规则（详见“故障排查”章节）。

---

## 5. 训练 cGAN（本地运行教程）

### 5.1 一条命令训练

在仓库根目录执行：

```bash
python -u train_cgan.py
```

### 5.2 训练流程发生了什么（按脚本逻辑逐步解释）

1. 读取 `data/16h5_training.pkl` 与 `data/36h11_training.pkl`，合并成一个大 DataFrame
2. 用固定随机种子 `np.random.seed(420)` 在合并后的大池子里做 **7:3 的 train/test 划分**
3. 构建一个 DataGenerator：每个 batch 内：
   - 从 df 取出 `Blob` 作为目标（32×32）
   - 用 `simulate.load_tag(Size, MarkerType, Id, Angle, MARKER_PATH)` 动态生成 Marker（128×128）作为输入
   - 训练时会做小幅随机移位增强（Blob 小移位，Marker 对应更大比例移位）
   - 输入与目标都会被归一化到 `[-1, 1]`
4. 构建网络：
   - Generator：U-Net 风格编码-解码结构（输入 128×128×1，输出 32×32×1）
   - Discriminator：同时看 (Template, Blob) 组合，输出 patch logits
5. 训练损失：
   - Generator loss = GAN loss + `LAMBDA * L1 loss`（脚本里 `LAMBDA = 100`）
   - Discriminator loss = real BCE + fake BCE（logits 形式）
6. 训练结束：保存生成器权重到：
   - `models/generator_weights_latest.h5`

### 5.3 你最可能需要改的训练参数（新手必看）

打开 `train_cgan.py`，你可以安全地改这些：

- `batch_size = 64`：显存不够就改小，例如 32/16
- `EPOCHS = 5`：目前默认只跑 5 个 epoch（方便先跑通流程）；要更好效果就加大
- 学习率：`Adam(learning_rate=2e-4, beta_1=0.5)` 通常是 cGAN 常用设置
- `LAMBDA = 100`：L1 项的权重，影响生成图是否更贴近真实 Blob

> 建议：第一次跑通先保持默认；确认流程 OK 后，再逐步调 EPOCHS 和 batch_size。

### 5.4 训练输出在哪里看？

训练时会把 loss 打到标准输出（终端/日志）：

- 每 50 step 打印一次：`Gen` 和 `Disc` loss
- 每个 epoch 结束会打印 epoch 平均 loss
- 训练完成会打印：权重保存路径

你也可以在超算上通过 `train_<jobid>.out` 查看日志（见 SLURM 部分）。

---

## 6. 导出样本三联图（本地运行教程）

### 6.1 一条命令导出

确保 `models/generator_weights_latest.h5` 存在后，在仓库根目录执行：

```bash
python -u export_cgan_samples.py
```

### 6.2 导出脚本做了什么（按逻辑解释）

1. 再次读取同样两份 pkl，并用相同 seed=420 做 **一致的 7:3 划分**
2. 只从 `test` 子集抽样（如果 test 为空，会退回使用全部数据）
3. 默认抽样 `N_SAMPLES = 16` 条（可在脚本中修改）
4. 对每条样本：
   - 读取 `row.Blob` 作为 Real Blob（32×32）
   - 用 `simulate.load_tag(...)` 动态生成 Marker Template（128×128）
   - 把 Marker 输入归一化到 `[-1,1]`，喂给 generator 推理得到 Fake Blob（范围约为 `[-1,1]`）
   - 保存一张三联图：Template / Real / Fake
5. 输出目录：
   - `samples_cgan/sample_00.png` ... `sample_15.png`

### 6.3 如何调整导出数量 / 随机性

在 `export_cgan_samples.py` 里：

- `N_SAMPLES = 16`：想导出更多就改大
- `df_test.sample(..., random_state=123)`：想换一批样本就改 `random_state`

---

## 7. 在超算 / SLURM 上运行（强烈推荐按此做）

本仓库给了两份 sbatch：

- `submit_train.sbatch`：训练
- `submit_export.sbatch`：导出

### 7.1 训练：提交任务

```bash
sbatch submit_train.sbatch
```

它做了 4 件事：

1. `cd` 到你的工程目录（示例里是 `/scratch/liujunwei/...`）
2. `source conda.sh` 并 `conda activate cfm`
3. 把各种缓存目录指向 scratch（避免 /home quota 被塞爆）：
   - `XDG_CACHE_HOME`
   - `TORCH_HOME`
   - `HF_HOME`
   - `TFHUB_CACHE_DIR`
4. 用指定 python 执行：`train_cgan.py`

训练日志会输出到：
- `train_<jobid>.out`
- `train_<jobid>.err`

查看：

```bash
tail -n 200 train_<jobid>.out
```

### 7.2 导出：提交任务

```bash
sbatch submit_export.sbatch
```

导出日志会输出到：
- `export_<jobid>.out`
- `export_<jobid>.err`

导出的图在：
- `samples_cgan/`

### 7.3 你必须改 sbatch 里的哪些地方？（换机器必改）

sbatch 文件里写死了你的路径与环境位置，别人用必须改：

- 工程目录：
  - `cd /scratch/liujunwei/cfm_project/Conductive-Fiducial-Marker-Simulation-Toolkit`
- conda 初始化脚本：
  - `source /project/liujunwei/miniconda3/etc/profile.d/conda.sh`
- 环境名：
  - `conda activate cfm`
- python 路径（可选）：
  - `PYTHON=/project/liujunwei/miniconda3/envs/cfm/bin/python`

> 建议做法：如果别人机器上 conda 路径不同，让他们把 `source .../conda.sh` 和 `PYTHON=...` 改成自己的即可。

---

## 8. 输出文件说明（跑完以后你应该看到什么）

训练后：

- `models/generator_weights_latest.h5`（生成器权重）

导出后：

- `samples_cgan/sample_00.png`
- `samples_cgan/sample_01.png`
- ...
- `samples_cgan/sample_15.png`（默认 16 张）

---

## 9. 故障排查（高频问题集合）

### 9.1 报错：`File ... does not exist`（最常见）

这是 marker 文件找不到。优先按下面顺序排查：

1. **确认路径**：脚本里 `MARKER_PATH = "./markers_official/"`  
   你是不是把 markers 放到了别的目录？如果是：  
   - 要么把 markers_official/ 移到仓库根目录  
   - 要么修改脚本里的 `MARKER_PATH`
2. **确认内部结构/命名**：`simulate.load_tag` 一般会按固定规则拼路径（例如 tag 家族、id、角度等）。  
   你的 markers_official 里的文件命名/层级必须一致。
3. **最小复现测试**：用本文第 4.2 节的最小测试，找一条你确定存在的组合去测。

如果你仍不确定 `simulate.load_tag` 在找哪个路径：  
- 直接打开 `simulate.py` 搜索 `load_tag`，看它拼接路径的逻辑；  
- 或者在 `simulate.load_tag` 内部加 `print(filepath)` 输出调试（最有效）。

### 9.2 报错：找不到权重 `models/generator_weights_latest.h5`

说明你还没训练成功，或者训练没有写入 models 目录：

- 确认是否跑过 `python train_cgan.py`
- 确认 `models/` 是否存在
- 确认 `models/generator_weights_latest.h5` 是否存在且大小合理

### 9.3 报错：`AttributeError: 'Series' object has no attribute 'Blob'`

说明你的 pkl 里列名不是 `Blob`（或列名大小写不同）。  
解决：改列名或改脚本字段访问。

### 9.4 显存不够 / OOM

把 `train_cgan.py` 里的：

- `batch_size = 64` 改小为 32/16
- 或减少 `EPOCHS`（只为先跑通流程）

### 9.5 导出的 Fake 全黑/全白 或效果很差

常见原因：

- 训练 epoch 太少（默认只跑 5 个 epoch 是为了先跑通）
- 数据归一化范围不一致（本项目训练/导出均使用 `[-1,1]`，不要乱改）
- marker 生成逻辑有问题（生成的 Template 不对，GAN 学不到正确映射）

---

## 10. 复现实验的随机性（可重复性说明）

- 训练/导出都使用 `np.random.seed(420)` 进行 train/test 划分，因此只要数据顺序一致，划分可复现。
- 导出抽样使用 `random_state=123`，因此默认导出的那 16 张图也是可复现的。

---

## 11. 最小 Quick Start（给第一次使用的人）

### 本地 Quick Start

```bash
# 1) 准备 data/ 与 markers_official/（按本文要求放好）
# 2) 安装环境（略）

# 3) 训练
python -u train_cgan.py

# 4) 导出三联图
python -u export_cgan_samples.py

# 5) 查看输出
ls -lh models/generator_weights_latest.h5
ls -lh samples_cgan/
```

### SLURM Quick Start

```bash
# 先改 submit_train.sbatch / submit_export.sbatch 里的路径与 conda 信息
sbatch submit_train.sbatch
sbatch submit_export.sbatch
```

---

## 12. 维护者备注（可选）

- 如果你希望把训练过程的 loss/图片记录到 `logs/`，可以后续加 TensorBoard 或把 loss 写 CSV。
- 如果未来权重文件变大（>100MB），建议用 Git LFS 或 GitHub Release 分发权重，而不是直接 commit 到仓库。
