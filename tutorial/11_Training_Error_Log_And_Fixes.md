# 训练报错与实战修复记录

更新时间：2026-04-09

本文记录本次在 `openpi` 里进行 LIBERO 本地训练（`debug_local_libero`）时遇到的真实报错、根因判断和已验证修复方案。

## 1. 场景与目标

- 仓库：`/home/hanyu/openpi`
- 目标：先跑通本地 smoke 训练，再尝试完整 LIBERO 数据下载
- 当前可用数据：`data/episode_000000.parquet`

---

## 2. HuggingFace 下载失败（DNS 解析失败）

### 现象

运行以下命令失败：

```bash
huggingface-cli download physical-intelligence/libero \
  --repo-type dataset \
  --local-dir ~/.cache/huggingface/datasets/physical-intelligence__libero
```

关键报错：

- `Failed to resolve 'huggingface.co'`
- `NameResolutionError`
- `LocalEntryNotFoundError`

### 根因

不是 Python 包缺失，也不是命令格式问题，而是网络 DNS 无法解析 `huggingface.co`。

### 已验证方案

- 短期：走本地离线训练路径（`debug_local_libero` + 本地 parquet）。
- 长期：修复 DNS/网络后再下载完整数据。

可用网络自检命令：

```bash
nslookup huggingface.co
ping -c 2 huggingface.co
curl -I https://huggingface.co
```

---

## 训练进程崩溃（exit code 134）

### 现象

运行：

```bash
uv run scripts/train.py debug_local_libero --exp-name smoke_test --num-train-steps 100
```

关键报错：

- `ptxas exited with non-zero error code 139`
- 出现在 `xla/service/gpu/autotuning/gemm_fusion_autotuner.cc`

### 根因

JAX/XLA 在 GPU GEMM autotune/Triton 路径触发编译器崩溃。

### 已验证方案

在训练命令前设置：

```bash
XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0'
```

完整示例：

```bash
cd /home/hanyu/openpi
source .venv/bin/activate
XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' \
uv run scripts/train.py debug_local_libero --exp-name smoke_fix --overwrite --num-train-steps 100
```

### 结果
- `smoke_fix` 目录出现 step 子目录（成功保存 checkpoint）。

---

## 5. 看见很多 cuDNN/cuFFT/cuBLAS 警告

### 现象

日志中多次出现：

- `Unable to register cuDNN factory`
- `Unable to register cuFFT factory`
- `Unable to register cuBLAS factory`

### 判断

这类日志在当前流程里不是致命错误，不是本次训练失败主因。
真正导致进程退出的是 `ptxas 139`。

---

## 6. 当前可直接执行的稳定命令

### 6.1 先算 norm stats

```bash
cd /home/hanyu/openpi
source .venv/bin/activate
uv run scripts/compute_norm_stats.py --config-name debug_local_libero --max-frames 100
```

### 6.2 再跑 smoke 训练（带稳定参数）

```bash
cd /home/hanyu/openpi
source .venv/bin/activate
XLA_FLAGS='--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0' \
uv run scripts/train.py debug_local_libero --exp-name smoke_fix --overwrite --num-train-steps 100
```

---

## 7. 结论

- 本地离线 smoke 训练链路已经打通。
- 当前最大阻塞是外网 DNS（影响 HuggingFace 数据下载）。
- 对你当前阶段，优先继续用本地 parquet 做流程验证和代码理解是合理路线。

---

## 8. 终端代理下载 HuggingFace 数据集（已验证方案）

当浏览器能访问 HuggingFace，但终端报 DNS 解析失败时，可以在当前 shell 手动设置代理。

```bash
cd /home/hanyu/openpi
source .venv/bin/activate

export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
export all_proxy=socks5h://127.0.0.1:7897

# 先验证网络
curl -I https://huggingface.co

# 登录（如需要私有数据）
huggingface-cli login

# 下载数据集
huggingface-cli download physical-intelligence/libero \
  --repo-type dataset \
  --local-dir ~/.cache/huggingface/datasets/physical-intelligence__libero \
  --resume-download
```

注意：

- 以上 `export` 仅对当前终端会话生效，开新终端需要重新执行。
- 你的环境里可执行命令是 `huggingface-cli`，不是 `hf`。

---

## 9. 实际下载执行记录（本机已验证）

### 9.1 HuggingFace LIBERO 数据集

执行命令：

```bash
huggingface-cli download physical-intelligence/libero \
  --repo-type dataset \
  --local-dir ~/.cache/huggingface/datasets/physical-intelligence__libero \
  --resume-download
```

结果：

- 命令退出码为 `0`（下载成功）。
- 落盘目录：`/home/hanyu/.cache/huggingface/datasets/physical-intelligence__libero`
- 数据目录：`/home/hanyu/.cache/huggingface/datasets/physical-intelligence__libero/data/chunk-000`
- 当时统计到约 `242` 个 `episode_*.parquet` 文件。

可复查命令：

```bash
du -sh ~/.cache/huggingface/datasets/physical-intelligence__libero
find ~/.cache/huggingface/datasets/physical-intelligence__libero/data -name 'episode_*.parquet' | wc -l
```

### 9.2 pi05_base 预训练权重

目标路径（自动缓存）：

- `gs://openpi-assets/checkpoints/pi05_base/params`
- 本地映射：`/home/hanyu/.cache/openpi/openpi-assets/checkpoints/pi05_base/params`

清理并重下命令（执行过）：

```bash
cd /home/hanyu/openpi
source .venv/bin/activate

TARGET="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_base"
rm -rf "$TARGET/params" "$TARGET/params.partial" "$TARGET/params.lock" "$TARGET/params.partial.lock"

python - <<'PY'
from openpi.shared import download
p = download.maybe_download('gs://openpi-assets/checkpoints/pi05_base/params', force_download=True)
print(p)
PY
```

执行结果说明：

- 下载过程中出现过一次尾阶段 `FileNotFoundError`（`params.partial` 重命名阶段）。
- 检查发现主体数据已落盘，且目录中出现重复嵌套的 `params/params`。
- 已清理重复嵌套目录，保留正确顶层 `params` 结构。
- 最终权重目录可用，体积约 `12G`。

可复查命令：

```bash
ls -lah /home/hanyu/.cache/openpi/openpi-assets/checkpoints/pi05_base/params
du -sh /home/hanyu/.cache/openpi/openpi-assets/checkpoints/pi05_base/params
```

---

## 10. `pi05_base` 权重内容与目录解释

路径：`/home/hanyu/.cache/openpi/openpi-assets/checkpoints/pi05_base/params`

### 10.1 这些权重对应模型的哪些部分

从 `_METADATA` 解析到的顶层参数模块包括：

- `PaliGemma`
- `action_in_proj`
- `action_out_proj`
- `time_mlp_in`
- `time_mlp_out`

其中 `PaliGemma` 下又分成两大分支：

- `PaliGemma.img`：SigLIP 视觉编码器权重
- `PaliGemma.llm`：Gemma 主干（含双分支层权重）

这与 `pi05` 模型结构一致：视觉塔 + 语言/动作主干 + action head + 时间条件 MLP。

### 10.2 文件夹/文件分别是什么意思

常见内容如下：

- `d/`
- `ocdbt.process_0/`
- `array_metadatas/`
- `manifest.ocdbt`
- `_METADATA`
- `_CHECKPOINT_METADATA`
- `_sharding`
- `commit_success.txt`

解释：

- `d/`、`ocdbt.process_0/`：真实张量分片数据（OCDBT 格式）
- `array_metadatas/`：每个数组的 shape、dtype、分片元信息
- `manifest.ocdbt`：OCDBT 索引清单（从键到数据块）
- `_METADATA`：参数树键名与数组写入形状（可用于查看权重对应模块）
- `_CHECKPOINT_METADATA`：checkpoint handler 与提交时间等元信息
- `_sharding`：参数分片布局信息（多设备/分片恢复时用）
- `commit_success.txt`：checkpoint 写入完成标记

### 10.3 如何判断“完整可用”

满足以下条件即可认为权重可用：

- 存在 `commit_success.txt`
- 存在 `_METADATA`、`_CHECKPOINT_METADATA`、`manifest.ocdbt`
- `d/` 与 `ocdbt.process_0/` 存在且非空
- 目录体积与预期接近（本机约 `12G`）

快速检查：

```bash
TARGET=~/.cache/openpi/openpi-assets/checkpoints/pi05_base/params
ls -lah "$TARGET"
du -sh "$TARGET"
```

### 10.4 如何查看“权重键名 -> 模块”映射

```bash
python3 - <<'PY'
import json, ast, pathlib
meta = pathlib.Path.home()/'.cache/openpi/openpi-assets/checkpoints/pi05_base/params/_METADATA'
obj = json.loads(meta.read_text())
roots = set()
for k in obj['tree_metadata'].keys():
  tup = ast.literal_eval(k)
  if len(tup) >= 2:
    roots.add(tup[1])
print('root_modules =', sorted(roots))
print('total_tensors =', len(obj['tree_metadata']))
PY
```

用途：

- 验证当前 checkpoint 是否和目标模型结构匹配
- 快速确认是否包含你关心的分支（如 `PaliGemma.img` 或 `time_mlp_*`）
