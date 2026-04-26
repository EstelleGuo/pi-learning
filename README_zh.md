# openpi 中文 README

openpi 是 Physical Intelligence 团队发布的开源机器人模型与工具包仓库。

目前仓库包含三类模型：
- [π₀ 模型](https://www.physicalintelligence.company/blog/pi0)：一种基于 flow 的视觉-语言-动作模型（VLA）。
- [π₀-FAST 模型](https://www.physicalintelligence.company/research/fast)：基于 FAST 动作 tokenizer 的自回归 VLA。
- [π₀.₅ 模型](https://www.physicalintelligence.company/blog/pi05)：π₀ 的升级版本，具有更好的开放世界泛化能力，并使用 [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation) 训练。注意：当前仓库里，$\pi_{0.5}$ 的训练和推理都只支持 flow matching head。

对于所有模型，我们都提供了预训练好的 _base model_ checkpoint，以及可直接使用或在自定义数据集上微调的示例。

这是一个实验性项目：$\pi_0$ 最初为我们自己的机器人开发，这些机器人与 ALOHA、DROID 等常见平台不同。我们相信研究者和实践者可以基于它做出有创意的新实验，但并不保证每一种适配都一定成功。也就是说，$\pi_0$ 可能适合你，也可能不适合你，但欢迎尝试。

## 更新

- [2025 年 9 月] 发布了 openpi 的 PyTorch 支持。
- [2025 年 9 月] 发布了 pi05，它是 pi0 的升级版，开放世界泛化更强。
- [2025 年 9 月] 为 DROID 训练新增了 [改进版 idle filter](examples/droid/README_train.md#data-filtering)。
- [2025 年 6 月] 增加了使用 openpi 在完整 [DROID 数据集](https://droid-dataset.github.io/) 上训练 VLA 的 [说明](examples/droid/README_train.md)。这是对训练 pi0-FAST-DROID 的开源近似实现。

## 环境要求

运行本仓库中的模型需要 NVIDIA GPU。以下是最低建议配置。这里的估算默认单 GPU；如果通过训练配置中的 `fsdp_devices` 开启模型并行，也可以用多 GPU 分摊显存需求。当前训练脚本暂不支持多机训练。

| 模式 | 显存要求 | 示例 GPU |
| ---- | ---- | ---- |
| 推理 | > 8 GB | RTX 4090 |
| 微调（LoRA） | > 22.5 GB | RTX 4090 |
| 微调（全量） | > 70 GB | A100 (80GB) / H100 |

仓库已经在 Ubuntu 22.04 上测试过，目前不支持其他操作系统。

## 安装

克隆仓库时，请记得更新子模块：

```bash
git clone --recurse-submodules git@github.com:Physical-Intelligence/openpi.git

# 如果你已经克隆过仓库：
git submodule update --init --recursive
```

我们使用 [uv](https://docs.astral.sh/uv/) 管理 Python 依赖。请先查看 [uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) 完成安装。安装好 uv 以后，执行下面的命令初始化环境：

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

注意：`GIT_LFS_SKIP_SMUDGE=1` 用来避免在拉取 LeRobot 依赖时提前下载大文件。

**Docker**：如果你不想直接在本机安装 uv，也可以参考 Docker 安装方式。若你的系统环境比较复杂，Docker 往往更容易把依赖隔离好。更多信息请看 [Docker Setup](docs/docker.md)。

## 模型检查点

### 基础模型

我们提供多个基础 VLA 模型 checkpoint。这些 checkpoint 预训练于 1 万小时以上的机器人数据，可用于微调。

如果你想先看“预训练能力”而不是直接看 LIBERO 微调结果，建议把 `$\pi_{0.5}$-base` 当作零样本基线来观察，再和 `$\pi_{0.5}$-LIBERO` 做对比。前者代表通用预训练能力，后者代表在 LIBERO 上后训练后的效果。

注意：`pi05_base` 不是 LIBERO 专用 checkpoint；它更适合作为“基座能力”的参考，而不是直接替代 LIBERO 微调模型。

| 模型 | 用途 | 说明 | Checkpoint 路径 |
| ---- | ---- | ---- | ---- |
| $\pi_0$ | 微调 | 基础 [π₀ 模型](https://www.physicalintelligence.company/blog/pi0) | `gs://openpi-assets/checkpoints/pi0_base` |
| $\pi_0$-FAST | 微调 | 基础自回归 [π₀-FAST 模型](https://www.physicalintelligence.company/research/fast) | `gs://openpi-assets/checkpoints/pi0_fast_base` |
| $\pi_{0.5}$ | 微调 | 基础 [π₀.₅ 模型](https://www.physicalintelligence.company/blog/pi05) | `gs://openpi-assets/checkpoints/pi05_base` |

### 微调后的模型

我们还提供了一些面向不同机器人平台和任务的“expert” checkpoint。这些模型是在上面的基础模型上微调得到的，通常可直接用于目标机器人。但它们在你的具体机器人上不一定都有效。由于这些 checkpoint 使用的是较小规模的数据集（例如 ALOHA 和 DROID Franka），它们可能无法完全泛化到你的平台，不过我们发现其中一些，尤其是 DROID checkpoint，实际泛化能力相当不错。

| 模型 | 用途 | 说明 | Checkpoint 路径 |
| ---- | ---- | ---- | ---- |
| $\pi_0$-FAST-DROID | 推理 | 微调自 [DROID 数据集](https://droid-dataset.github.io/) 的 π₀-FAST 模型：可在新场景中 0-shot 完成多种桌面操作任务 | `gs://openpi-assets/checkpoints/pi0_fast_droid` |
| $\pi_0$-DROID | 微调 | 微调自 [DROID 数据集](https://droid-dataset.github.io/) 的 π₀ 模型：推理速度更快，但语言跟随能力可能不如 π₀-FAST-DROID | `gs://openpi-assets/checkpoints/pi0_droid` |
| $\pi_0$-ALOHA-towel | 推理 | 微调自内部 [ALOHA](https://tonyzhaozh.github.io/aloha/) 数据：可在 ALOHA 机器人平台上 0-shot 折叠各种毛巾 | `gs://openpi-assets/checkpoints/pi0_aloha_towel` |
| $\pi_0$-ALOHA-tupperware | 推理 | 微调自内部 [ALOHA](https://tonyzhaozh.github.io/aloha/) 数据：可从饭盒中整理食物 | `gs://openpi-assets/checkpoints/pi0_aloha_tupperware` |
| $\pi_0$-ALOHA-pen-uncap | 推理 | 微调自公开 [ALOHA](https://dit-policy.github.io/) 数据：可打开笔帽 | `gs://openpi-assets/checkpoints/pi0_aloha_pen_uncap` |
| $\pi_{0.5}$-LIBERO | 推理 | 微调自 [LIBERO](https://libero-project.github.io/datasets) 基准的 π₀.₅ 模型：在该基准上达到很强的性能（见 [LIBERO README](examples/libero/README.md)） | `gs://openpi-assets/checkpoints/pi05_libero` |
| $\pi_{0.5}$-DROID | 推理 / 微调 | 微调自 [DROID 数据集](https://droid-dataset.github.io/) 的 π₀.₅ 模型，并使用 [knowledge insulation](https://www.physicalintelligence.company/research/knowledge_insulation)：推理快，语言理解也更好 | `gs://openpi-assets/checkpoints/pi05_droid` |

默认情况下，checkpoint 会在需要时自动从 `gs://openpi-assets` 下载，并缓存到 `~/.cache/openpi`。你可以通过设置 `OPENPI_DATA_HOME` 环境变量来覆盖下载路径。

## 推理：使用预训练模型

预训练 checkpoint 可以用几行代码直接运行（下面以 `π₀-FAST-DROID` 为例）：

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")

# 创建一个已训练好的策略。
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# 在一个虚拟样例上做推理。
example = {
    "observation/exterior_image_1_left": ...,
    "observation/wrist_image_left": ...,
    ...,
    "prompt": "pick up the fork"
}
action_chunk = policy.infer(example)["actions"]
```

你也可以在 [示例 notebook](examples/inference.ipynb) 中测试。

我们还为 [DROID](examples/droid/README.md) 和 [ALOHA](examples/aloha_real/README.md) 提供了更详细的逐步推理示例。

**远程推理**：我们提供了 [示例与代码](docs/remote_inference.md)，用于让模型远程运行，并通过 websocket 把动作流式发送给机器人。这样可以把更强的 GPU 放在机器人外部，同时让机器人环境和策略环境分离。

**不接机器人也能测试推理**：我们提供了一个 [脚本](examples/simple_client/README.md)，可以在没有机器人时测试推理。脚本会随机生成观测并运行模型，详情见 [这里](examples/simple_client/README.md)。

## 用自己的数据进行微调

我们将以在 [LIBERO 数据集](https://libero-project.github.io/datasets) 上微调 $\pi_{0.5}$ 为例，说明如何在自定义数据上微调基础模型。流程分三步：

1. 将你的数据转换为 LeRobot 数据集（训练时使用）
2. 定义训练配置并启动训练
3. 启动策略服务并运行推理

### 1. 将数据转换为 LeRobot 数据集

我们提供了一个将 LIBERO 数据转换为 LeRobot 数据集的最小示例脚本：[`examples/libero/convert_libero_data_to_lerobot.py`](examples/libero/convert_libero_data_to_lerobot.py)。你可以很容易地把它改成自己的数据转换脚本！你可以从 [这里](https://huggingface.co/datasets/openvla/modified_libero_rlds) 下载原始 LIBERO 数据集，然后运行：

```bash
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/libero/data
```

**注意：** 如果你只是想在 LIBERO 上微调，可以跳过这一步，因为我们提供的 LIBERO 微调配置已经指向了一个预先转换好的 LIBERO 数据集。这个步骤主要是示例，方便你改成自己的数据。

### 2. 定义训练配置并运行训练

要在自己的数据上微调基础模型，你需要定义数据处理和训练配置。下面这些文件是 LIBERO 的示例配置，带有较详细的注释，你可以按自己的数据集修改：

- [`LiberoInputs` 和 `LiberoOutputs`](src/openpi/policies/libero_policy.py)：定义了 LIBERO 环境与模型之间的数据映射，训练和推理都会用到。
- [`LeRobotLiberoDataConfig`](src/openpi/training/config.py)：定义了如何处理来自 LeRobot 数据集的原始 LIBERO 数据。
- [`TrainConfig`](src/openpi/training/config.py)：定义微调超参数、数据配置和权重加载方式。

我们提供了 [π₀](src/openpi/training/config.py)、[π₀-FAST](src/openpi/training/config.py) 和 [π₀.₅](src/openpi/training/config.py) 在 LIBERO 数据上的示例微调配置。

在开始训练前，需要先计算训练数据的归一化统计量。运行下面的脚本，并传入训练配置名：

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

然后就可以开始训练（这里的 `--overwrite` 表示如果同名 checkpoint 已存在，就覆盖它）：

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero --exp-name=my_experiment --overwrite
```

这条命令会把训练日志输出到控制台，并把 checkpoint 保存到 `checkpoints` 目录。你也可以在 Weights & Biases 仪表盘上查看训练进度。为了尽可能利用 GPU 显存，在训练前设置 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`，让 JAX 最多使用 90% 的 GPU 内存（默认是 75%）。

**注意：** 我们支持从预训练中重新加载用于 state / action 归一化的统计量。如果你在一个曾经参与过预训练混合的数据集上做微调，这会很有帮助。更多细节请看 [norm_stats.md](docs/norm_stats.md)。

### 3. 启动策略服务器并运行推理

训练完成后，可以启动策略服务器，再由 LIBERO 评估脚本来查询它，从而运行推理。启动模型服务很简单（这里示例使用第 20,000 步的 checkpoint，可按需修改）：

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero/my_experiment/20000
```

这会启动一个监听 8000 端口的服务，等待外部发送观测。之后就可以运行评估脚本（或者机器人 runtime）去请求它。

如果是专门跑 LIBERO 评估，我们推荐使用 Docker 化的流程，把策略服务和评估脚本一起管理。详情请看 [LIBERO README](examples/libero/README.md)。

如果你想把策略服务调用集成到你自己的机器人 runtime 中，可以参考 [远程推理文档](docs/remote_inference.md) 的最小示例。

## 更多示例

如果你想了解如何在其他平台上微调和运行推理，可以参考这些 README：
- [ALOHA 模拟器](examples/aloha_sim)
- [ALOHA 真机](examples/aloha_real)
- [UR5](examples/ur5)

## PyTorch 支持

openpi 现在也提供了 π₀ 和 π₀.₅ 的 PyTorch 实现，同时保留了原始 JAX 版本！PyTorch 版本已经在 LIBERO 基准上验证过（包括推理和微调）。不过目前仍有一些功能暂不支持（以后可能会补上）：

- π₀-FAST 模型
- 混合精度训练
- FSDP（fully-sharded data parallelism）训练
- LoRA（low-rank adaptation）训练
- EMA（exponential moving average）训练权重

### 安装与准备

1. 确保已经安装最新版依赖：
   ```bash
   uv sync
   ```

2. 确认 `transformers` 版本是 4.53.2：
   ```bash
   uv pip show transformers
   ```

3. 应用 transformers 补丁：
   ```bash
   cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
   ```

这会覆盖 transformers 库中的若干文件，主要用于：1）支持 AdaRMS；2）正确控制激活的精度；3）允许 KV cache 在不更新的情况下使用。

**警告：** 如果你使用 uv 默认的 link mode（hardlink），这个操作会永久影响 uv cache 中的 transformers 库，甚至可能传播到其他也使用 transformers 的项目。要彻底撤销这些改动，需要运行 `uv cache clean transformers`。

### 将 JAX 模型转成 PyTorch

把 JAX checkpoint 转成 PyTorch 格式：

```bash
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/jax/checkpoint \
    --config_name <config name> \
    --output_path /path/to/converted/pytorch/checkpoint
```

### 用 PyTorch 运行推理

PyTorch 版的 API 与 JAX 版相同，你只需要把 checkpoint 路径换成转换后的 PyTorch 模型即可：

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = "/path/to/converted/pytorch/checkpoint"

# 创建一个已训练好的策略（会自动识别 PyTorch 格式）
policy = policy_config.create_trained_policy(config, checkpoint_dir)

# 推理（API 与 JAX 一致）
action_chunk = policy.infer(example)["actions"]
```

### PyTorch 版策略服务器

PyTorch 模型的策略服务用法与 JAX 完全一致，只需要把 checkpoint 路径指向转换后的目录：

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_droid \
    --policy.dir=/path/to/converted/pytorch/checkpoint
```

### 用 PyTorch 微调

要在 PyTorch 中微调模型：

1. 先把 JAX 基础模型转成 PyTorch 格式：
   ```bash
   uv run examples/convert_jax_model_to_pytorch.py \
       --config_name <config name> \
       --checkpoint_dir /path/to/jax/base/model \
       --output_path /path/to/pytorch/base/model
   ```

2. 在配置中用 `pytorch_weight_path` 指向转换后的 PyTorch 模型路径

3. 使用下面任一方式启动训练：

```bash
# 单 GPU 训练：
uv run scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>

# 示例：
uv run scripts/train_pytorch.py debug --exp_name pytorch_test
uv run scripts/train_pytorch.py debug --exp_name pytorch_test --resume  # 从最新 checkpoint 恢复

# 单机多 GPU 训练：
uv run torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>

# 示例：
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
uv run torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume

# 多机训练：
uv run torchrun \
    --nnodes=<num_nodes> \
    --nproc_per_node=<gpus_per_node> \
    --node_rank=<rank_of_node> \
    --master_addr=<master_ip> \
    --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>
```

### 精度设置

JAX 和 PyTorch 的精度行为如下：

**JAX：**
1. 推理：大多数权重和计算使用 bfloat16，少数计算使用 float32 以保证稳定性
2. 训练：默认混合精度；权重和梯度使用 float32，大多数激活和计算使用 bfloat16。你可以通过把配置里的 `dtype` 设为 float32 来改成全 float32 训练。

**PyTorch：**
1. 推理：与 JAX 一致——大多数权重和计算使用 bfloat16，少数权重转换成 float32 以保证稳定性
2. 训练：支持全 bfloat16（默认）或全 float32。你可以在配置中设置 `pytorch_training_precision`。bfloat16 更省显存，但损失可能比 float32 更高。当前还不支持混合精度。

使用 `torch.compile` 时，PyTorch 和 JAX 的推理速度接近。

## 故障排查

如果遇到问题，请先看这里。若找不到解决方法，再到仓库提 issue（见 [CONTRIBUTING.md](CONTRIBUTING.md) 中的说明）。

| 问题 | 解决办法 |
| ---- | ---- |
| `uv sync` 依赖冲突 | 试着删除虚拟环境目录（`rm -rf .venv`）后重新运行 `uv sync`。如果还有问题，检查 uv 是否是最新版（`uv self update`）。 |
| 训练时显存不足 | 在训练前设置 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`（或更高），让 JAX 使用更多 GPU 内存。你也可以使用 `--fsdp-devices <n>`（`n` 为 GPU 数量）启用 [fully-sharded data parallelism](https://engineering.fb.com/2021/07/15/open-source/fsdp/)，这会降低显存需求，但训练速度会变慢。若仍然不够，可以考虑关闭 EMA。 |
| 策略服务连接错误 | 检查服务是否已启动并监听预期端口，确认客户端和服务端之间的网络连通性与防火墙设置。 |
| 训练时缺少 norm stats | 在开始训练前，先用你的配置名运行 `scripts/compute_norm_stats.py`。 |
| 数据集下载失败 | 检查网络连接。对于 HuggingFace 数据集，确认你已登录（`huggingface-cli login`）。 |
| CUDA / GPU 错误 | 检查 NVIDIA 驱动是否正确安装。若使用 Docker，请确认已安装 nvidia-container-toolkit。检查 GPU 兼容性。你**不需要**在系统层面安装 CUDA 库——它们会通过 uv 安装。如果遇到 CUDA 问题，甚至可以考虑卸载系统中的 CUDA 库，因为它们有时会造成冲突。 |
| 运行示例时导入失败 | 确认你已经通过 `uv sync` 安装了全部依赖。一些示例还可能有各自 README 里的额外依赖。 |
| 动作维度不匹配 | 检查你的数据处理 transform 是否与机器人期望的输入输出维度一致，并确认策略类里的动作空间定义。 |
| 训练 loss 发散 | 检查数据集 `norm_stats.json` 里的 `q01`、`q99`、`std` 值。某些很少使用的维度可能会有很小的统计量，导致归一化后状态和动作值异常放大。必要时可以手动调整 norm stats 作为临时方案。 |
