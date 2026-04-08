# 第8课：数据加载与批处理 — 从磁盘到 GPU

## 学习目标
- 理解数据加载器的多线程架构
- 掌握 action_horizon 如何影响样本创建
- 认识数据进程的并行化

## 1. 数据加载流程概览

```
Parquet 文件 (磁盘)
    ↓
LeRobot Dataset（随机访问）
    ↓
Transform Dataset（应用处理链）
    ↓
TorchDataLoader（多线程批处理）
    ↓
Batch（GPU 上的 JAX 数组）
```

## 2. create_data_loader 的整体视图

`src/openpi/training/data_loader.py:223-360`

```python
def create_data_loader(config: TrainConfig, ...) -> DataLoader:
    """创建数据加载器"""
    
    # 第 1 步：创建原始数据集
    dataset = create_torch_dataset(
        data_config,
        action_horizon=config.model.action_horizon,
        model_config=config.model,
    )
    
    # 第 2 步：应用变换链
    dataset = transform_dataset(
        dataset,
        data_config,
        skip_norm_stats=False,  # 使用归一化统计
    )
    
    # 第 3 步：包装成数据加载器（多线程）
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size,
        num_workers=config.num_workers,  # 通常 2-8
        shuffle=True,
        seed=config.seed,
    )
    
    return DataLoaderImpl(data_config, data_loader)
```

## 3. 多线程架构

### 单线程（num_workers=0）

```
主进程：
  for batch in data_loader:
      + 读取 Parquet
      + 应用 transform
      + GPU 转移
      → 这会阻塞主训练循环！
```

**问题**：IO 速度慢，GPU 得不到数据，闲置。

### 多线程（num_workers=4）

```
主进程（训练）：
  train_state = jit_train_step(train_state, batch_n)  ← 用 GPU

工作进程 0:
  batch_0 = load_and_transform(...)  → 预加载到队列

工作进程 1:
  batch_1 = load_and_transform(...)  → 预加载到队列

...

队列：
  [batch_0, batch_1, batch_2, batch_3, ...]
```

**优点**：IO 和计算重叠，GPU 持续运行。

## 4. action_horizon 如何影响数据

```python
# 配置：action_horizon = 10

# LeRobot 返回时
dataset[i] = {
    "observation.image": np.uint8[H, W, 3],      # 当前观测
    "observation.state": np.float32[8],          # 当前状态
    "actions": np.float32[10, 7],  ← action_horizon
    # 是"接下来 10 个"动作的序列
}
```

**好处**：
- 一次加载一个"轨迹片段"（当前 + 未来 10 步）
- 模型学习"多步规划"
- 推理时也用这个逻辑

## 5. 变换链在加载器中应用

`src/openpi/training/data_loader.py:158-170`

```python
class TransformedDataset:
    def __getitem__(self, idx):
        # 获取原始数据
        data = self._dataset[idx]
        # 依次应用变换
        for transform in self._transforms:
            data = transform(data)
        return data
```

**每次调用 `[idx]`**：
1. 从 Parquet 读取
2. 应用 RepackTransform
3. 应用 LiberoInputs
4. 应用 Normalize
5. 应用 TokenizePrompt

**性能**：所有工作进程并行做这个，极大加速。

### 5.1 数据级别 vs 模型级别转换（代码定位）

你选中的代码在 `src/openpi/training/data_loader.py:177`，它把 transform 分成四段按顺序执行：

```python
[
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
]
```

#### A. 数据级别转换（`data_transforms`）

定义位置：`src/openpi/training/config.py` 中各个 `DataConfigFactory.create()`。

- LIBERO 示例：`LeRobotLiberoDataConfig.create()` 里
    - `data_transforms.inputs = [libero_policy.LiberoInputs(...)]`
    - `data_transforms.outputs = [libero_policy.LiberoOutputs()]`
- 语义：做“机器人/数据集相关”的字段和动作空间对齐。
- 特征：
    - 与具体数据源强相关（Aloha/Libero/DROID 可不同）
    - `inputs` 用于训练和推理前处理
    - `outputs` 主要用于推理后把模型动作还原到环境动作空间

#### B. 模型级别转换（`model_transforms`）

定义位置：`src/openpi/training/config.py:107` 的 `ModelTransformFactory`。

- PI0/PI0.5 默认输入链：
    - `InjectDefaultPrompt`
    - `ResizeImages(224, 224)`
    - `TokenizePrompt(...)`
    - `PadStatesAndActions(model_config.action_dim)`
- PI0_FAST 输入链：
    - `InjectDefaultPrompt`
    - `ResizeImages(224, 224)`
    - `TokenizeFASTInputs(...)`
- PI0_FAST 输出链：
    - `ExtractFASTActions(...)`

语义：做“模型接口相关”的统一预处理，确保不同数据源最后都符合当前模型输入规范。

#### C. 两者的职责边界

- 数据级别转换：把“某个数据集长什么样”改成“openpi 通用样子”。
- 模型级别转换：把“openpi 通用样子”改成“某个模型可直接吃的张量格式”。

所以你看到的 `transform_dataset(...)` 本质是一个分层管道：

`repack(键重映射) -> data(任务语义) -> normalize(数值尺度) -> model(模型接口)`

#### D. 对应到具体类实现

在 `src/openpi/transforms.py`：

- 数据/通用层常见类：`RepackTransform`, `Normalize`, `DeltaActions`, `AbsoluteActions`
- 模型层常见类：`TokenizePrompt`, `TokenizeFASTInputs`, `PadStatesAndActions`, `ExtractFASTActions`

这就是为什么你会在同一条链里同时看到“数据级转换”和“模型级转换”，但它们负责的问题不同。

## 6. Batch 的创建与转移到 GPU

```python
# TorchDataLoader 聚合多个样本
batch = [
    sample_0,  # 从进程 0
    sample_1,  # 从进程 1
    sample_2,  # 从进程 2
    sample_3,  # 从进程 3
]

# 堆叠成单个 batch
batch_stacked = jax.tree.map(
    lambda *xs: jnp.stack(xs, axis=0),
    *batch
)
# 结果：
# {
#   "image": {"base_0_rgb": float32[4, 224, 224, 3]},  ← batch_size=4
#   "state": float32[4, 8],
#   "actions": float32[4, 10, 7],
# }

# 转移到 GPU
batch_on_gpu = jax.tree.map(jnp.array, batch_stacked)
```

## 7. 数据加载器配置

| 参数 | 意义 |
|------|------|
| num_workers | 并行数据加载进程数。通常 2-8。太多会 OOM。 |
| batch_size | 每批样本数。通常 32-256。 |
| shuffle | 是否打乱数据。训练时 True。 |
| seed | 随机数种子，保证可复现。 |
| prefetch_factor | 预加载缓冲大小。通常 2。 |

## 8. 特殊情况：RLDS 数据集

某些数据（如 DROID）用 RLDS 格式，需要不同的加载策略。

`src/openpi/training/data_loader.py:305-350`

```python
def create_rlds_data_loader(...):
    """RLDS 数据集的专用加载器"""
    
    # RLDS 已经是混洗流，不需要随机访问
    dataset = create_rlds_dataset(
        data_config,
        batch_size=batch_size,
        shuffle=shuffle,
    )
    
    dataset = transform_iterable_dataset(
        dataset,
        data_config,
        is_batched=True,  # RLDS 返回已批量数据
    )
    
    return RLDSDataLoader(dataset, num_batches=...)
```

**区别**：
- LeRobot：可随机访问单个样本，自己批量化
- RLDS：是一个流，返回已批量的数据

## 9. 数据加载的瓶颈与优化

### 瓶颈检测

```bash
# Monitor CPU 和 GPU 利用率
nvidia-smi  # GPU 如果经常闲置，可能是 IO 瓶颈

# 看数据加载耗时
time uv run scripts/train.py pi05_libero ... --num-train-steps 10
```

### 优化策略

1. **增加 num_workers**
   ```bash
   # 从 2 变成 8
   python train.py ... --num-workers 8
   ```

2. **预 fetch 更多数据**
   ```python
   # 在 DataLoader 配置更改 prefetch_factor
   ```

3. **减小 batch_size**（如果 GPU 内存还充足）
   ```bash
   python train.py ... --batch-size 32
   ```

## 10. 常见坑

### 坑 1：forget 设置 shuffle=True

```python
# 错：数据总是按顺序
data_loader = DataLoader(dataset, shuffle=False)

# 改：随机打乱
data_loader = DataLoader(dataset, shuffle=True, seed=42)
```

### 坑 2：num_workers 太多

```python
# 错：进程数 > 数据样本数
data_loader = DataLoader(dataset, num_workers=100)  # 浪费

# 改：合理范围
data_loader = DataLoader(dataset, num_workers=8)
```

### 坑 3：多卡训练没分割 batch_size

```python
# 错：8 张卡，batch_size=256
# 每张卡的 local_batch_size = 256（没分）

# 改：
# total batch_size = 256，分到 8 张卡
# local_batch_size_per_card = 256 / 8 = 32
```

## 11. 代码追踪

1. `src/openpi/training/data_loader.py:130`：`create_torch_dataset`
2. `src/openpi/training/data_loader.py:172`：`transform_dataset`
3. `src/openpi/training/data_loader.py:273`：`TorchDataLoader` 初始化
4. `scripts/train.py:220`：在 `main` 中的调用

**下一课预告**：检查点怎样保存？如何恢复训练？
