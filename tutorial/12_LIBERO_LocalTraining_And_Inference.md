# 12. LIBERO 本地训练和推理（无需 Docker）

## 0. 快速开始

你只需要两个命令（**不需要 Docker**）：

```bash
# 1. 训练（GPU 内存优化，自动从 physical-intelligence/libero 加载数据）
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite

# 2. 推理（启动服务器，自动加载训练好的 checkpoint）
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

**为什么不需要 Docker**？因为：
- ✅ 系统已内置 libero 配置
- ✅ 数据自动从 Hugging Face 下载
- ✅ 推理是纯软件，不涉及图形渲染
- ✅ Docker 只在你想用 GUI 可视化仿真时才需要

---

## 1. 系统如何知道 `pi05_libero`？

### 配置位置

所有预定义配置存在 [src/openpi/training/config.py](../src/openpi/training/config.py) 第 784-820 行：

```python
TrainConfig(
    name="pi05_libero",
    model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    data=LeRobotLiberoDataConfig(
        repo_id="physical-intelligence/libero",
        base_config=DataConfig(prompt_from_task=True),
        extra_delta_transform=False,
    ),
    batch_size=256,
    lr_schedule=_optimizer.CosineDecaySchedule(...),
    num_train_steps=30_000,
)
```

### 系统识别链路

1. 执行 `uv run scripts/train.py pi05_libero` 时
2. 脚本 [scripts/train.py](../scripts/train.py) 查表找到配置对象
3. 配置中 `LeRobotLiberoDataConfig` 告诉系统：
   - 从 `physical-intelligence/libero` dataset 加载数据
   - 启用任务 prompt（"从 A 抓取 B"）
   - 支持语言指令输入
4. 模型使用 `Pi0Config(pi05=True)`，对应 π0.5 架构

所以**你不需要告诉系统任何东西**，"pi05_libero" 这个名字已经包含了所有信息。

---

## 2. 训练详解

### 2.0 训练前先算归一化统计量

在正式训练前，**建议先运行**：

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

这个脚本的作用是：

- 读取 `pi05_libero` 对应的数据集
- 统计训练数据里 `state` 和 `actions` 的分布
- 计算归一化所需的统计量（如均值、方差，或分位数统计）
- 把结果保存到配置会去读取的位置

这一步**默认需要联网**，因为 `pi05_libero` 会从 Hugging Face 上的 `physical-intelligence/libero` 读取数据元信息；如果你的机器当前不能访问 `huggingface.co`，就会像你看到的那样报 DNS / 连接错误。

为什么这一步重要：

- 训练时，模型输入通常会先做归一化
- 如果没有这些统计量，训练脚本会直接报错，或者数据尺度不对
- 所以它是“训练前置条件”，不是可选步骤

如果你只是在做本地调试，或者用很小的离线数据集，也要先确认这个脚本已经跑过，或者你已经准备好了对应的 norm stats 文件。

### 代理环境变量

如果你需要让 `uv`、Hugging Face 或其他命令走代理，可以在当前终端先设置：

```bash
export HTTP_PROXY=http://127.0.0.1:7897
export HTTPS_PROXY=http://127.0.0.1:7897
export NO_PROXY=127.0.0.1,localhost,::1
```

这三行的作用分别是：

- `HTTP_PROXY`：让普通 HTTP 请求走代理
- `HTTPS_PROXY`：让 HTTPS 请求走代理
- `NO_PROXY`：让本机地址不走代理，避免访问本地服务时绕远路

如果只是临时让一条命令走代理，也可以把这三个变量直接写在命令前面。

### 本地原版 LIBERO 数据集（离线计算 norm stats）

如果你已经把原版 LIBERO 数据下载到本地缓存，可以按下面步骤让 `pi05_libero` 直接读本地数据并计算归一化统计量：

```bash
# 1) 让 LeRobot 的根目录指向 datasets
export HF_LEROBOT_HOME=/home/hanyu/.cache/huggingface/datasets

# 2) 把 LeRobot 期望的路径映射到你现有目录
mkdir -p /home/hanyu/.cache/huggingface/datasets/physical-intelligence
ln -sfn /home/hanyu/.cache/huggingface/datasets/physical-intelligence__libero \
    /home/hanyu/.cache/huggingface/datasets/physical-intelligence/libero

# 3) 可选：强制离线，避免再去联网校验
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# 4) 计算 norm stats
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

如果第 4 步仍报错，优先检查：

- `/home/hanyu/.cache/huggingface/datasets/physical-intelligence/libero/meta/info.json` 是否存在
- `data/chunk-000` 和 `data/chunk-001` 下是否有 `episode_*.parquet`

### 离线替代方案

如果你现在没有外网，或者想先用本地 `episode_000000.parquet` 练流程，可以先用本地调试配置：

```bash
uv run scripts/compute_norm_stats.py --config-name debug_local_libero
```

对应的本地数据入口在 [src/openpi/training/local_dataset.py](../src/openpi/training/local_dataset.py)，它会读取 `data/episode_000000.parquet`。

如果你已经把真实数据放在 `data/libero_data/chunk-000/episode_000000.parquet`，可以把 `data/episode_000000.parquet` 软链接到它，这样 `debug_local_libero` 就会直接读到真实文件。

注意：这个本地配置主要用于**理解流程和断点调试**，不是正式的 LIBERO 训练配置。正式训练 `pi05_libero` 还是建议使用联网环境和完整的 LIBERO 数据集。

### 命令拆解

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

| 部分 | 含义 |
|------|------|
| `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` | JAX GPU 内存上限设为 90%，留 10% 给操作系统，避免 OOM |
| `uv run scripts/train.py` | 用 uv 的虚拟环境跑训练脚本 |
| `pi05_libero` | **必须**：告诉系统用预定义的 pi05_libero 配置 |
| `--exp-name=my_experiment` | **可选**：checkpoint 保存目录名，不指定用默认时间戳 |
| `--overwrite` | **可选**：如果目录已存在就覆盖（防止意外中断后的冲突） |

### 输出位置

训练完成后 checkpoint 会存在：
```
checkpoints/pi05_libero/my_experiment/
├── 10000/          # 第 10k 步的 checkpoint
├── 20000/          # 第 20k 步的 checkpoint
└── 30000/          # 第 30k 步的 checkpoint（最终）
```

每个目录里是完整的模型参数和配置。

### 数据从哪来？

- **自动下载**：首次运行时，系统会从 Hugging Face 的 `physical-intelligence/libero` 下载数据（约 XX GB）
- **缓存位置**：`~/.cache/huggingface/datasets/`
- **离线使用**：数据缓存后，后续训练可离线进行

### 关键参数调试

如果想修改训练细节，不需要改代码，用 `--` 传参：

```bash
# 自定义学习率峰值（默认 5e-5）
uv run scripts/train.py pi05_libero --exp-name test --lr-schedule.peak-lr=1e-4

# 调整 batch size（默认 256）
uv run scripts/train.py pi05_libero --exp-name test --batch-size=128

# 改训练步数（默认 30000）
uv run scripts/train.py pi05_libero --exp-name test --num-train-steps=10000
```

---

## 3. 推理详解

### 命令拆解

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

| 部分 | 含义 |
|------|------|
| `policy:checkpoint` | **必须**：告诉脚本用 checkpoint 来初始化策略（vs 随机初始化） |
| `--policy.config=pi05_libero` | **必须**：策略模型配置（对应训练的 pi05_libero 配置） |
| `--policy.dir=checkpoints/...` | **必须**：checkpoint 路径 |

### 输出

启动后，服务器在 `http://localhost:8000/` 监听，可接受：
- WebSocket 连接（实时视频流 + 动作推理）
- HTTP POST 请求（单帧推理）

### 常见用法

```bash
# 加载官方预训练模型（Google Cloud 存储）
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=gs://openpi-assets/checkpoints/pi05_libero/

# 加载你自己的 checkpoint（相对路径）
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=./my_checkpoint/20000

# 带医生指令（对应训练时 prompt_from_task=True）
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=... --task="Pick up the mustard bottle"
```

---

## 4. 什么时候需要 Docker？

### ❌ 不需要 Docker

- 训练：纯 Python + GPU，本地 uv 足够
- 推理服务：WebSocket 服务器，本地运行足够
- 数据处理：离线脚本，本地足够

### ✅ 需要 Docker

- **需要 Mujoco 图形可视化**：LIBERO 仿真环境的 3D 渲染需要 GPU 支持 + Mujoco EGL
  - Docker 可以隔离图形库和 Mujoco 环境
  - 需要 X11 转发或虚拟屏幕
  - 命令：`docker compose -f examples/libero/compose.yml up`
  
- **生产部署**：想要完整容器化的推理服务
  - 一键启动，环境一致
  - 便于在服务器或云平台部署

### 对你来说的建议

- 👉 **现在**：用本地 uv 训练推理，快速迭代
- 👉 **验证**：需要看仿真效果时，才用 Docker（或在服务器上用 Mujoco headless）
- 👉 **生产**：最终系统部署时再打 Docker 镜像

---

## 5. Checkpoint 管理

### 文件结构

```
checkpoints/pi05_libero/my_experiment/20000/
├── params.safetensors      # 模型参数（最大文件）
├── config.json             # 模型配置备份
├── metadata.json           # 训练元数据（学习率、step 等）
└── pytorch_model.bin       # （可选）PyTorch 权重转换
```

### 加载 Checkpoint

```python
# 方式 1：CLI 推理（最常用）
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=./my_dir/20000

# 方式 2：Python 代码
from openpi.policies import load_checkpoint_policy
policy = load_checkpoint_policy(
    config_name="pi05_libero",
    checkpoint_dir="./my_dir/20000"
)
# policy.run(observation) 得到动作
```

### 共享 Checkpoint

- **上传到 Hugging Face**（推荐）：用 `huggingface_hub` 库
- **压缩传输**：`tar czf my_checkpoint.tar.gz checkpoints/...`
- **Google Cloud**：与官方仓库保持一致

---

## 6. 常见问题

### Q: 训练过程中显存爆炸怎么办？

A: 降低 `--batch-size` 或进一步降低 `XLA_PYTHON_CLIENT_MEM_FRACTION`：

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 uv run scripts/train.py pi05_libero --exp-name=test --batch-size=128
```

### Q: 数据下载很慢？

A: 第一次会下载 ~100GB 数据到 `~/.cache/huggingface/`，之后就用本地缓存。可以：
- 在有好网络的地方先跑一遍
- 手动下载后放到缓存目录

### Q: 能用自己的数据训练吗？

A: 理论上可以，需要：
1. 转换成 LeRobot dataset 格式（Parquet）
2. 创建新的 `DataConfig`
3. 在 [config.py](../src/openpi/training/config.py) 中注册

具体步骤参考 [03_Transforms_Design.md](03_Transforms_Design.md)。

### Q: 推理时怎么接入自己的机器人环境？

A: 推理服务已暴露 WebSocket API，你需要：
1. 连接到 `ws://localhost:8000/api/inference`
2. 发送 `{images: [...], state: [...]}`
3. 收取 `{actions: [...]}`

具体 API 文档在 [scripts/serve_policy.py](../scripts/serve_policy.py)。

---

## 7. 推荐学习路径

1. ✅ **本节**：快速跑通训练推理（5min）
2. ✅ [04_Config_System.md](04_Config_System.md)：理解配置系统如何扩展
3. ✅ [08_DataLoading.md](08_DataLoading.md)：理解数据加载和 transform
4. ⚠️ [06_Policy_Inference.md](06_Policy_Inference.md)：推理服务的细节
5. ⚠️ [07_Training_Loop.md](07_Training_Loop.md)：训练循环和损失函数

---

## 附录：一键脚本

新建 `scripts/libero_train_and_infer.sh`：

```bash
#!/bin/bash
set -e

EXPERIMENT_NAME=$(date +%Y%m%d)

echo "=== 开始 LIBERO 训练 ==="
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero \
    --exp-name=$EXPERIMENT_NAME \
    --overwrite

CHECKPOINT_ROOT="checkpoints/pi05_libero/$EXPERIMENT_NAME"
CHECKPOINT_STEP=$(find "$CHECKPOINT_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | grep -E '^[0-9]+$' | sort -n | tail -1)
if [ -z "$CHECKPOINT_STEP" ]; then
    echo "❌ 没有找到 checkpoint 目录: $CHECKPOINT_ROOT"
    exit 1
fi

CHECKPOINT_DIR="$CHECKPOINT_ROOT/$CHECKPOINT_STEP"
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "❌ Checkpoint 不存在: $CHECKPOINT_DIR"
    exit 1
fi

echo ""
echo "=== 开始推理服务 ==="
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_libero \
    --policy.dir=$CHECKPOINT_DIR
```

使用：
```bash
chmod +x scripts/libero_train_and_infer.sh
./scripts/libero_train_and_infer.sh
```

---

**下一步**：去 [04_Config_System.md](04_Config_System.md) 理解如何创建自己的配置！
