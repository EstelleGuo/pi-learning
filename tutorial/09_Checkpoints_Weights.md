# 第9课：检查点、权重加载、训练恢复

## 学习目标
- 理解训练态与推理态的分离保存
- 掌握 checkpoint manager 的工作原理
- 认识如何恢复训练和加载预训练权重

## 1. 检查点包含什么

openpi 的检查点目录结构：

```
checkpoints/pi05_libero/my_experiment/5000/
├── train_state        # 训练态（模型权重 + 优化器状态 + step）
├── params             # 推理态（只有模型权重）
└── assets/
    └── pi05_libero/   # 归一化统计等资产
        ├── norm_stats.npz
        └── ...
```

**训练继续**时用 `train_state`（包含优化器状态）。  
**部署推理**时用 `params`（只有权重）。

## 2. 保存检查点

`src/openpi/training/checkpoints.py:42-70`

```python
def save_state(checkpoint_manager, state, data_loader, step):
    """保存训练状态和可推理的参数"""
    
    # 分离：params 和 opt_state 分开保存
    train_state, params = _split_params(state)
    
    # 构建保存项
    items = {
        "assets": save_assets,      # 归一化统计等
        "train_state": train_state, # 训练用
        "params": {"params": params},  # 推理用
    }
    
    # 使用 checkpoint manager 异步保存
    checkpoint_manager.save(step, items)
```

**关键点**：
- 异步保存（不阻塞训练）
- EMA 权重优先于普通权重（如果有）

## 3. 恢复训练

`src/openpi/training/checkpoints.py:80-105`

```python
def restore_state(checkpoint_manager, state, data_loader, step=None):
    """恢复训练"""
    
    # 加载最新检查点（或指定 step）
    restored = checkpoint_manager.restore(
        step,
        items={
            "train_state": train_state_template,
            "params": {"params": params_template},
        }
    )
    
    # 合并回 TrainState
    return _merge_params(restored["train_state"], restored["params"])
```

**特点**：
- 恢复包括 `step`，所以不会重复训练
- 恢复包括 `opt_state`，优化器状态连续

## 4. CheckpointManager 的职责

`src/openpi/training/checkpoints.py:11-41`

```python
checkpoint_manager = ocp.CheckpointManager(
    checkpoint_dir,
    item_handlers={
        "assets": CallbackHandler(),  # 自定义（保存 assets）
        "train_state": PyTreeCheckpointHandler(),
        "params": PyTreeCheckpointHandler(),
    },
    options=ocp.CheckpointManagerOptions(
        max_to_keep=1,          # 只保留最新 1 个
        keep_period=keep_period,  # 但每 keep_period 步保留一个
        async_options=...,      # 异步保存
    ),
)
```

**作用**：
- 自动管理多个检查点版本
- 删除旧检查点节省空间
- 异步保存不阻塞训练

## 5. 权重加载器

推理或微调时，从其他地方加载权重。

`src/openpi/training/weight_loaders.py`

### 5.1 CheckpointWeightLoader（加载完整权重）

```python
@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    """从检查点加载所有权重"""
    
    params_path: str  # 本地或 GCS 路径
    
    def load(self, params_shape):
        loaded = restore_params(download.maybe_download(self.params_path))
        return _merge_params(loaded, params_shape, missing_regex=".*lora.*")
```

**使用场景**：
- fine-tune：从 base model 加载大部分权重
- LoRA：加载预训练权重，但 LoRA 参数新初始化

### 5.2 PaliGemmaWeightLoader（加载官方模型）

```python
class PaliGemmaWeightLoader(WeightLoader):
    """从官方 PaliGemma checkpoint 加载"""
    
    def load(self, params_shape):
        path = download.maybe_download(
            "gs://vertex-model-garden.../paligemma/pt_224.npz"
        )
        # 从 NPZ 加载后，与 params_shape 合并
```

### 5.3 NoOpWeightLoader（不加载）

```python
class NoOpWeightLoader(WeightLoader):
    def load(self, params_shape):
        return params_shape  # 随机初始化
```

## 6. 训练初始化中的权重加载

`scripts/train.py:85-136`

```python
def init_train_state(config, init_rng, mesh, resume=False):
    """初始化训练"""
    
    # 如果 resume=True，之后会从 checkpoint 恢复
    if resume:
        return train_state_shape, state_sharding  # 返回形状，等待恢复
    
    # 否则，创建新模型并加载权重
    model = config.model.create(init_rng)
    
    # 从 weight_loader 加载预训练权重
    partial_params = _load_weights_and_validate(
        config.weight_loader,
        train_state_shape.params.to_pure_dict()
    )
    
    # 初始化优化器和其他状态
    opt_state = config.lr_schedule.init(...)
    
    return training_utils.TrainState(
        step=0,
        params=params,
        model_def=model.graphdef,
        opt_state=opt_state,
        ema_params=ema_params,  # 如果 ema_decay 不是 None
    )
```

## 7. 规范化统计的保存与加载

`src/openpi/training/checkpoints.py:101-109`

```python
def save_state(checkpoint_manager, state, data_loader, step):
    def save_assets(directory):
        # 从 data_loader 获取 norm_stats
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        
        if norm_stats is not None:
            # 保存（供推理用）
            _normalize.save(
                directory / data_config.asset_id,
                norm_stats
            )
    
    checkpoint_manager.save(step, {"assets": save_assets, ...})
```

**关键**：
- norm_stats 在每个检查点都保存一份
- 推理时加载相同 checkpoint 的 norm_stats，保证一致性

## 8. 实际工作流

### 情景 1：从头开始训练

```bash
uv run scripts/train.py pi05_libero \
  --exp-name first_run \
  --overwrite  # 允许覆盖
```

代码流程：
1. `initialize_checkpoint_dir`：新建检查点目录
2. `create_data_loader`：准备数据
3. `init_train_state`：随机初始化或加载 base weights
4. `main` 循环：训练

### 情景 2：恢复中断的训练

```bash
# 假设之前训练到 step 5000 就中断了
uv run scripts/train.py pi05_libero \
  --exp-name first_run \
  --resume  # 从最新检查点恢复
```

代码流程：
1. `initialize_checkpoint_dir`：检测到已存在，resume=True
2. `init_train_state`：返回形状模板（不真正初始化）
3. `restore_state`：从最新检查点恢复 step, params, opt_state
4. `main` 循环：从 step 5001 继续训练

### 情景 3：微调

```bash
# 基于 pi05_base 微调 LIBERO
uv run scripts/train.py pi05_libero \
  --exp-name finetune_v1 \
  --overwrite

# Config 中已经指定了 weight_loader
weight_loader = CheckpointWeightLoader(
    "gs://openpi-assets/checkpoints/pi05_base/params"
)
```

代码流程：
1. `init_train_state`：创建模型
2. `weight_loader.load()`：加载 base 权重
3. 开始训练（从 step 0，但权重不是随机的）

## 9. 常见操作

| 操作 | 命令 | 效果 |
|------|------|------|
| 新建 | `--overwrite` | 删除旧檏查点，从头开始 |
| 继续 | `--resume` | 从最新检查点恢复 |
| 微调 | config 指定 weight_loader | 加载预训练权重后训练 |

## 10. 调试技巧

### 查看检查点内容

```python
import orbax.checkpoint as ocp

# 列出所有可用检查点
ckpt_dir = pathlib.Path("checkpoints/pi05_libero/my_exp")
manager = ocp.CheckpointManager(ckpt_dir)
print(manager.all_steps())  # [1000, 2000, 3000, ...]

# 加载某个检查点
state = manager.restore(5000)
print(jax.tree.map(lambda x: x.shape, state))
```

### 导出推理权重

```python
# 仅从 checkpoint 提取推理权重
params = ocp.PyTreeCheckpointHandler().restore(
    checkpoint_path / "params"
)

np.savez("my_model.npz", **jax.tree.map(np.asarray, params))
```

## 11. 代码追踪

1. `src/openpi/training/checkpoints.py:11`：`initialize_checkpoint_dir`
2. `src/openpi/training/checkpoints.py:42`：`save_state`
3. `src/openpi/training/checkpoints.py:73`：`restore_state`
4. `scripts/train.py:212`：在 `main` 中的调用

**下一课预告**：用单个 parquet 文件跑通完整训练流程！
