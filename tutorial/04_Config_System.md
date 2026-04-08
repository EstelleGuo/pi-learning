# 第4课：Config 是怎样驱动整个系统的

## 学习目标
- 理解 `TrainConfig` 的结构和角色
- 掌握 `DataConfigFactory` 组件设计
- 认识"配置即数据"的威力

## 1. 一个 Config 启动整个训练

所有 openpi 训练都从命令行开始：

```bash
uv run scripts/train.py pi05_libero --exp-name my_experiment --overwrite
```

`scripts/train.py:279-280`：

```python
if __name__ == "__main__":
    main(_config.cli())  # 从命令行解析配置
```

`src/openpi/training/config.py:978-979`：

```python
def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli(
        {k: (k, v) for k, v in _CONFIGS_DICT.items()}
    )
    # tyro 是一个库，把 dataclass 自动转成 CLI 参数
```

**效果**：
- 你选择 `pi05_libero`，系统自动加载对应的 `TrainConfig`
- 命令行参数可以覆盖默认值

## 2. TrainConfig 结构解剖

`src/openpi/training/config.py:466-530`

```python
@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # 身份认证
    name: str                              # "pi05_libero"
    exp_name: str                          # "my_experiment"
    project_name: str = "openpi"
    
    # 模型：什么样的网络
    model: BaseModelConfig                 # Pi0Config(pi05=True, ...)
    
    # 权重：从哪里加载初始化权重
    weight_loader: WeightLoader            # CheckpointWeightLoader(...)
    
    # 数据：从哪里加载数据，怎样处理
    data: DataConfigFactory                # LeRobotLiberoDataConfig(...)
    
    # 训练超参：怎样训练
    lr_schedule: LRScheduleConfig           # CosineDecaySchedule(...)
    optimizer: OptimizerConfig              # AdamW(...)
    batch_size: int = 32
    num_train_steps: int = 30_000
    
    # 保存策略
    checkpoint_base_dir: str = "./checkpoints"
    save_interval: int = 1000
    overwrite: bool = False
    resume: bool = False
    
    # 其他
    seed: int = 42
    wandb_enabled: bool = True
```

## 3. 预定义配置：pi05_libero

`src/openpi/training/config.py:744-759`

```python
TrainConfig(
    name="pi05_libero",
    
    # 模型配置
    model=pi0_config.Pi0Config(
        pi05=True,                  # 用 Pi0.5 版本
        action_horizon=10,          # 10步动作序列
        discrete_state_input=False, # 连续状态
    ),
    
    # 数据配置
    data=LeRobotLiberoDataConfig(
        repo_id="physical-intelligence/libero",
        base_config=DataConfig(prompt_from_task=True),
        extra_delta_transform=False,
    ),
    
    # 训练超参
    batch_size=256,
    lr_schedule=CosineDecaySchedule(
        warmup_steps=10_000,
        peak_lr=5e-5,
        decay_steps=1_000_000,
        decay_lr=5e-5,
    ),
    optimizer=AdamW(clip_gradient_norm=1.0),
    ema_decay=0.999,  # 指数移动平均
    
    # 权重
    weight_loader=CheckpointWeightLoader(
        "gs://openpi-assets/checkpoints/pi05_base/params"
    ),
    num_train_steps=30_000,
)
```

**这个 Config 编码了**：
- 用什么模型（Pi0.5 with 10-step horizon）
- 用什么数据（LeRobot 的 LIBERO 数据集）
- 怎样训练（batch=256，5e-5 学习率，30k 步）
- 从哪里加载权重（gs://..../pi05_base/params）

## 4. 数据配置的工厂模式

不同任务需要不同的 Transform 链。工厂模式解决这个。

### 4.1 基类与协议

`src/openpi/training/config.py:145-180`

```python
@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    """工厂类，负责创建任务特定的 DataConfig"""
    
    repo_id: str = tyro.MISSING  # 数据集在 HuggingFace 上的 ID
    
    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, 
               model_config: BaseModelConfig) -> DataConfig:
        """创建 DataConfig"""
```

### 4.2 LeRobotLiberoDataConfig（工厂自动匹配 LIBERO）

`src/openpi/training/config.py:282-356`

```python
class LeRobotLiberoDataConfig(DataConfigFactory):
    """LIBERO 专用工厂"""
    
    extra_delta_transform: bool = False
    
    @override
    def create(self, assets_dirs, model_config):
        # 第 1 步：Repack
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform({
                    "observation/image": "image",
                    "observation/wrist_image": "wrist_image",
                    "observation/state": "state",
                    "actions": "actions",
                    "prompt": "prompt",
                })
            ]
        )
        
        # 第 2 步：Data transforms（LIBERO）
        data_transforms = _transforms.Group(
            inputs=[
                libero_policy.LiberoInputs(
                    model_type=model_config.model_type
                )
            ],
            outputs=[libero_policy.LiberoOutputs()],
        )
        
        # 第 3 步：模型 transforms
        model_transforms = ModelTransformFactory()(model_config)
        
        # 组装
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )
```

## 5. 如何修改配置做实验

### 实验 1：换模型

```bash
# 如果要用 Pi0（而不是 Pi0.5）
uv run scripts/train.py pi0_libero --exp-name pi0_test --overwrite
```

对应的 config：`src/openpi/training/config.py:658-668`

```python
TrainConfig(
    name="pi0_libero",
    model=pi0_config.Pi0Config(),  # 默认参数
    data=LeRobotLiberoDataConfig(...),
    ...
)
```

### 实验 2：改超参

```bash
# 命令行覆盖
uv run scripts/train.py pi05_libero \
  --exp-name small_batch \
  --batch-size 32 \
  --num-train-steps 5000 \
  --overwrite
```

**幕后**：tyro 把这些解析成 dataclass 字段值覆盖。

### 实验 3：自己创建新 Config

在 `src/openpi/training/config.py` 底部的 `_CONFIGS` 列表中添加：

```python
_CONFIGS = [
    # ...已有配置...
    
    TrainConfig(
        name="my_custom_libero",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotLiberoDataConfig(
            repo_id="your_username/your_custom_libero",
            extra_delta_transform=True,  # 改这里
        ),
        batch_size=64,  # 改这里
        num_train_steps=10_000,  # 改这里
    ),
    
    # ...
]
```

然后：

```bash
uv run scripts/train.py my_custom_libero --exp-name v1 --overwrite
```

## 6. 配置的联动效应

当你指定 `pi05_libero` 时，会自动连锁：

```
pi05_libero config 选定
    ↓
这决定了 model = Pi0Config(pi05=True)
    ↓
这决定了模型接受的 input/output spec
    ↓
这与 data = LeRobotLiberoDataConfig(...) 配套
    ↓
LeRobotLiberoDataConfig.create() 返回 DataConfig
    ↓
DataConfig 定义 transforms 链
    ↓
transforms 读取 norm_stats 文件：assets/pi05_libero/
    ↓
数据加载器按 action_horizon=10 准备样本
    ↓
每个样本被 transform 链处理
    ↓
最终变成 Observation，送给模型
```

### 6.1 两种 Padding 不是重复

很多人第一次看会疑惑：为什么 `TokenizePrompt` 已经 pad 过了，还要 `PadStatesAndActions`？

答案：它们处理的是不同张量。

1. 文本长度 padding（`TokenizePrompt`）
- 对象：`tokenized_prompt`
- 目标长度：`max_token_len`
- 结果：得到定长 token 序列 + `tokenized_prompt_mask`

2. 动作维度 padding（`PadStatesAndActions`）
- 对象：`state` 和 `actions`
- 目标维度：`model.action_dim`
- 结果：不同机器人数据维度（如 7/8）对齐到模型维度（常见 32）

它们在 `ModelTransformFactory` 中是连续执行的，但语义完全不同：

```python
_transforms.TokenizePrompt(...)
_transforms.PadStatesAndActions(model_config.action_dim)
```

顺序也有意义：先 token 化文本，再 pad 连续状态/动作。尤其在 `pi0.5` 且 `discrete_state_input=True` 时，先读原始 `state` 做离散化，避免把后续补的 0 维度也混进文本 token。

### 6.2 `pad_width` 为什么基于 `x.shape`

对应代码：`src/openpi/transforms.py` 的 `pad_to_dim`。

```python
pad_width = [(0, 0)] * len(x.shape)
pad_width[axis] = (0, target_dim - current_dim)
return np.pad(x, pad_width, constant_values=value)
```

简洁理解：

1. `np.pad` 要求你为每个维度都提供 `(before, after)`。
2. `len(x.shape)` 就是维度数，所以先创建同长度的占位：
    - 例如 `x.shape=(B, T, D)` -> `[(0,0), (0,0), (0,0)]`
3. 再用 `pad_width[axis] = (...)` 只改目标维度，其它维度保持不变。
4. `axis=-1` 表示最后一维，所以默认是给特征维/动作维补零。

例子：

- 输入 `x.shape=(32, 10, 7)`，`target_dim=32`，`axis=-1`
- 最终 `pad_width=[(0,0), (0,0), (0,25)]`
- 输出形状变成 `(32, 10, 32)`

## 7. 配置的三个层级

### 层级 1：数据层（DataConfigFactory）

```python
LeRobotLiberoDataConfig(
    repo_id="...",
    base_config=DataConfig(prompt_from_task=True),
)
```

**决定**：数据来源、处理流程。

### 层级 2：模型层（ModelConfig）

```python
Pi0Config(
    pi05=True,
    action_horizon=10,
    action_dim=7,
)
```

**决定**：网络结构、输入输出形状。

### 层级 3：训练层（TrainConfig）

```python
TrainConfig(
    batch_size=256,
    lr_schedule=CosineDecaySchedule(...),
    num_train_steps=30_000,
)
```

**决定**：优化过程。

## 8. Config 如何驱动 train.py

`scripts/train.py:194-220`

```python
def main(config: TrainConfig):
    # Config 驱动每一步
    
    # 步 1：初始化 checkpoint 管理器
    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,  # 由 config.name + config.exp_name 组成
        overwrite=config.overwrite,
        resume=config.resume,
    )
    
    # 步 2：创建数据加载器
    data_loader = _data_loader.create_data_loader(
        config,  # 整个 config 被传递
        shuffle=True,
    )
    
    # 步 3：初始化模型状态
    train_state, train_state_sharding = init_train_state(
        config, init_rng, mesh,  # config 携带模型定义和权重加载策略
        resume=resuming,
    )
    
    # 步 4：编译训练步
    ptrain_step = jax.jit(
        functools.partial(train_step, config),  # config 被编译进去！
        ...
    )
    
    # 步 5：训练循环
    for step in range(start_step, config.num_train_steps):
        ...
```

## 9. 实际场景：怎样实验不同设置

| 要改 | 怎么做 |
|------|--------|
| 数据源 | 新建 DataConfigFactory 子类 + 新 config name |
| 模型大小 | 改 model=Pi0Config(...参数...) |
| 学习率 | 改 lr_schedule=CosineDecaySchedule(peak_lr=...) |
| batch size | 命令行 --batch-size 24 |
| 步数 | 命令行 --num-train-steps 5000 |
| 从头训 | 加 --overwrite |
| 继续训 | 加 --resume |

## 10. Config 文件参考

`src/openpi/training/config.py` 包含：
- `TrainConfig`（466行）
- 各个 DataConfigFactory（如 LeRobotLiberoDataConfig 282行）
- 预定义配置列表 `_CONFIGS`（560行）
- CLI 入口 `cli()`（978行）
- 获取函数 `get_config()`（982行）

**下一课预告**：模型是怎样从 Config 创建的？输入输出规格怎样定义？
