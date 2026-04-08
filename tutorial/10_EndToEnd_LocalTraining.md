# 第10课：单文件离线实战（`episode_000000.parquet`）

## 目标
- 只用本地 `episode_000000.parquet` 跑通 openpi 训练链路。
- 不依赖 HuggingFace 网络下载。
- 用最小配置先验证，再进入完整训练。

## 0. 现在仓库里已经做好的改动

本节对应的代码已经落地在仓库：

- 本地数据集：`src/openpi/training/local_dataset.py`
- 本地数据配置：`src/openpi/training/config.py` 中的 `LocalLiberoDataConfig`
- 本地数据分支：`src/openpi/training/data_loader.py` 的 `create_torch_dataset`
- 调试配置：`src/openpi/training/config.py` 中的 `debug_local_libero`
- 轻量验证脚本：`test_local_training.py`

## 1. 先看你的 parquet 结构（已验证）

你的文件是：`data/episode_000000.parquet`

实际列名：
- `image`
- `wrist_image`
- `state`
- `actions`
- `timestamp`
- `frame_index`
- `episode_index`
- `index`
- `task_index`

可以用下面命令复查：

```bash
cd /home/hanyu/openpi
uv run python - <<'PY'
import pandas as pd

df = pd.read_parquet('data/episode_000000.parquet')
print('shape:', df.shape)
print('columns:', list(df.columns))
r = df.iloc[0]
for k in ['image', 'wrist_image', 'state', 'actions']:
    v = r[k]
    print(k, getattr(v, 'shape', type(v)), getattr(v, 'dtype', ''))
PY
```

## 2. 本地数据是如何接入训练的

按“入口脚本 -> 配置 -> 数据加载 -> transforms -> 模型”看：

1. 入口脚本
- `scripts/train.py`
- 你运行 `debug_local_libero` 时，会走配置系统读取本地数据配置。

2. 配置
- `src/openpi/training/config.py`
- `LocalLiberoDataConfig` 把原始键映射到训练期望键：
  - `image -> observation/image`
  - `wrist_image -> observation/wrist_image`
  - `state -> observation/state`
  - `actions -> actions`
  - `prompt -> prompt`

3. 数据加载
- `src/openpi/training/data_loader.py`
- 当 `repo_id == "local_libero"` 时，使用 `LocalParquetDataset`，不走 HuggingFace。

4. transforms
- 先走 `repack_transforms`（字段对齐）
- 再走 `libero_policy.LiberoInputs/LiberoOutputs`
- 再走 `ModelTransformFactory`（resize/tokenize/pad）

5. 模型
- `debug_local_libero` 使用 `Pi0Config(pi05=True, ... , paligemma_variant='dummy', action_expert_variant='dummy')`
- 这是快速验证配置，便于先跑通。

## 3. 最小可运行命令

先做链路验证（已通过）：

```bash
cd /home/hanyu/openpi
uv run test_local_training.py
```

再跑最小训练（10 step）：

```bash
cd /home/hanyu/openpi
uv run scripts/train.py debug_local_libero \
  --exp-name local_test_v1 \
  --overwrite \
  --num-train-steps 10
```

如果显存紧张可加：

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 uv run scripts/train.py debug_local_libero \
  --exp-name local_test_v1 \
  --overwrite \
  --num-train-steps 10
```

## 4. 需要归一化统计时

如果训练报 `Normalization stats not found`，先计算统计量：

```bash
cd /home/hanyu/openpi
uv run scripts/compute_norm_stats.py --config-name debug_local_libero --max-frames 100
```

然后再训练。

## 5. 常见问题

1. 只看到 `actions` 和 `prompt`
- 原因：数据集键名和 parquet 列名不一致。
- 现在已修正为读取 `image/wrist_image/state/actions`。

2. 依赖缺失（直接用 `python3` 报错）
- 请用 `uv run ...` 运行仓库脚本，使用项目依赖环境。

3. 无法访问 HuggingFace
- 本方案已绕过网络依赖，`local_libero` 分支完全本地读取。

## 6. 你现在可以继续做什么

1. 把 `num_train_steps` 从 10 提升到 50/200，观察 loss 曲线是否稳定。
2. 在 `src/openpi/training/local_dataset.py` 加多文件支持（目录下全部 `*.parquet`）。
3. 关闭 dummy 变体，切换到真实权重做小规模微调（网络可用时）。
