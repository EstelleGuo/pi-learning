# 13. 归一化与 Norm Stats（openpi 实战笔记）

## 1. 这份笔记解决什么问题

你在训练 `pi05_libero` 时，最常见的疑问是：

- 为什么训练前要先跑 `compute_norm_stats.py`？
- `pi05_libero` 这个配置名会影响哪些归一化行为？
- LeRobot 的 `global stats / per-episode stats` 警告会不会影响训练？
- 归一化到底在代码的哪一层做？

这份笔记只讲归一化主线，按：
`入口脚本 -> 配置 -> 数据加载 -> transforms -> 模型` 的顺序来梳理。

---

## 2. 入口脚本：先算 stats，再训练

### 2.1 统计入口

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

入口文件：`scripts/compute_norm_stats.py`

核心逻辑：

1. 用 `config_name` 取训练配置
2. 创建 dataloader（按配置决定数据源）
3. 只统计两个键：`state` 和 `actions`
4. 保存 `norm_stats.json`

关键代码：

- 创建 RunningStats：`scripts/compute_norm_stats.py:103`
- 迭代更新：`scripts/compute_norm_stats.py:107`
- 产出统计量：`scripts/compute_norm_stats.py:109`
- 保存到磁盘：`scripts/compute_norm_stats.py:113`

### 2.2 训练入口

```bash
uv run scripts/train.py pi05_libero --exp-name=<你的实验名> --overwrite
```

训练真正使用归一化是在 dataloader transform 链路里，不是在模型 forward 里临时现算。

---

## 3. 配置层：`pi05_libero` 影响了什么

配置文件：`src/openpi/training/config.py`

`pi05_libero` 影响归一化的关键点：

1. 数据源
- `repo_id="physical-intelligence/libero"`

2. 数据变换工厂
- 使用 `LeRobotLiberoDataConfig` 生成 repack/data/model transforms

3. 归一化模式选择
- 在 `DataConfigFactory.create_base_config` 中：
  - `use_quantile_norm = model_type != PI0`
- 对 `pi05_libero`（PI05）来说，默认用 quantile 归一化

关键代码：`src/openpi/training/config.py:187`

---

## 4. 数据加载层：在哪注入 Normalize

文件：`src/openpi/training/data_loader.py`

归一化注入点在 transform pipeline：

```python
[
  *repack_transforms,
  *data_transforms,
  Normalize(norm_stats, use_quantiles=...),
  *model_transforms,
]
```

关键代码：`src/openpi/training/data_loader.py:193`

如果 `norm_stats` 缺失，这里会直接报错并提示先跑 `compute_norm_stats.py`。

---

## 5. transforms 层：公式到底怎么写

文件：`src/openpi/transforms.py`

### 5.1 标准 z-score

```python
(x - mean) / (std + 1e-6)
```

代码：`src/openpi/transforms.py:137`

### 5.2 quantile 归一化（PI05 常用）

```python
(x - q01) / (q99 - q01 + 1e-6) * 2 - 1
```

代码：`src/openpi/transforms.py:141`

说明：
- 这种方式对异常值更稳一些
- 会把特征大致映射到 `[-1, 1]`

---

## 6. 统计量结构：`norm_stats.json` 里有什么

文件：`src/openpi/shared/normalize.py`

每个键（如 `state` / `actions`）都包含：

- `mean`
- `std`
- `q01`
- `q99`

`RunningStats.get_statistics()` 会同时产出这 4 个量。

关键代码：
- `NormStats` 定义：`src/openpi/shared/normalize.py:11`
- `get_statistics`：`src/openpi/shared/normalize.py:73`
- 计算分位数：`src/openpi/shared/normalize.py:85`

---

## 7. LeRobot 警告：global stats vs per-episode stats

你看到的警告大意是：

- 数据集是 v2.0 格式，主要是 global stats
- 新版推荐 v2.1 的 per-episode stats

对 openpi 当前训练链路的实际影响：

1. 这通常是“格式升级建议”，不是立刻阻断训练的致命错误
2. openpi 训练时真正用的是自己生成的 `norm_stats.json`（由 `compute_norm_stats.py` 写出）
3. 但旧格式可能导致更多 warning，或在某些依赖 LeRobot 元信息的流程上表现不一致

所以实操建议：
- 先确保 `compute_norm_stats.py` 能跑通并产出 `norm_stats.json`
- 再考虑是否做 LeRobot v2.0 -> v2.1 转换

---

## 8. 本地数据场景：如何让 `pi05_libero` 吃到本地缓存

如果你已经有本地原版 LIBERO 数据缓存，可以使用：

```bash
export HF_LEROBOT_HOME=/home/hanyu/.cache/huggingface/datasets
mkdir -p /home/hanyu/.cache/huggingface/datasets/physical-intelligence
ln -sfn /home/hanyu/.cache/huggingface/datasets/physical-intelligence__libero \
  /home/hanyu/.cache/huggingface/datasets/physical-intelligence/libero

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

uv run scripts/compute_norm_stats.py --config-name pi05_libero
```

最关键检查：

```bash
ls -l /home/hanyu/.cache/huggingface/datasets/physical-intelligence/libero/meta/info.json
```

如果这条不存在，`pi05_libero` 路径映射仍有问题。

---

## 9. 一条最小正确流程（建议收藏）

```bash
# 0) 代理（如果需要）
export HTTP_PROXY=http://127.0.0.1:7897
export HTTPS_PROXY=http://127.0.0.1:7897
export NO_PROXY=127.0.0.1,localhost,::1

# 1) 让 LeRobot 找到本地数据
export HF_LEROBOT_HOME=/home/hanyu/.cache/huggingface/datasets
mkdir -p /home/hanyu/.cache/huggingface/datasets/physical-intelligence
ln -sfn /home/hanyu/.cache/huggingface/datasets/physical-intelligence__libero \
  /home/hanyu/.cache/huggingface/datasets/physical-intelligence/libero

# 2) 先算归一化统计
uv run scripts/compute_norm_stats.py --config-name pi05_libero

# 3) 再训练
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero \
  --exp-name=$(date +%Y%m%d) \
  --overwrite
```

---

## 10. 常见报错对照

### 报错：`Norm stats file not found`
含义：训练时没找到 `norm_stats.json`
处理：先跑 `compute_norm_stats.py`，并确认输出路径正确

### 报错：`Failed to resolve huggingface.co`
含义：当前走的是在线仓库路径，但网络/DNS 不通
处理：检查代理，或用 `HF_LEROBOT_HOME + 本地路径映射 + 离线环境变量`

### 警告：`dataset is in 2.0 format`
含义：格式升级建议
处理：先保证训练可跑；后续按 LeRobot 提示迁移到 v2.1
