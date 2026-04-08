# 第5课：模型是怎样创建和运行的

## 学习目标
- 理解 BaseModelConfig → Model 的创建流程
- 掌握 Observation/Actions 的定义和验证
- 认识推理和训练的输入输出规格

## 1. 从配置到模型实例

```python
# 配置定义
config = Pi0Config(pi05=True, action_horizon=10, action_dim=7)

# 创建模型
rng = jax.random.key(0)
model = config.create(rng)
# 内部：
#   1. 初始化神经网络权重
#   2. 返回模型实例
```

`src/openpi/models/pi0.py` + `src/openpi/models/model.py:211-240`

```python
@dataclasses.dataclass(frozen=True)
class BaseModelConfig(abc.ABC):
    action_dim: int
    action_horizon: int
    max_token_len: int
    
    @abc.abstractmethod
    def create(self, rng):
        """创建并初始化模型"""
        
    @abc.abstractmethod
    def inputs_spec(self, batch_size=1):
        """返回输入/输出的 shape 和 dtype"""
```

## 2. 具体例子：Pi0Config

`src/openpi/models/pi0_config.py`

```python
@dataclasses.dataclass(frozen=True)
class Pi0Config(BaseModelConfig):
    pi05: bool = False
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    
    def create(self, rng):
        # 真正的 Pi0 模型类
        return pi0.Pi0Model(
            vlm_config=...,          # PaliGemma LLM 部分
            action_expert_config=..., # 动作头
            ...
        )
```

## 3. 输入规格：什么是 Observation？

`src/openpi/models/model.py:74-145`

```python
@struct.dataclass
class Observation:
    """模型期望的观测结构"""
    
    images: dict[str, Float[Array, "*b h w c"]]
    image_masks: dict[str, Bool[Array, "*b"]]
    state: Float[Array, "*b s"]
    
    tokenized_prompt: Optional[Int[Array, "*b l"]]
    tokenized_prompt_mask: Optional[Bool[Array, "*b l"]]
    
    token_ar_mask: Optional[Int[Array, "*b l"]]      # FAST 模型用
    token_loss_mask: Optional[Bool[Array, "*b l"]]   # FAST 模型用
```

**含义**：
- `images`：三个摄像头的符号表示，值在 [-1, 1]
- `image_masks`：哪些摄像头有效（某摄像头不存在则 False）
- `state`：关节角度等低维状态
- `tokenized_prompt`：文本指令的 token ID

### 3.1 `*b` 是什么意思

`*b` 表示“任意个批维（batch dimensions）”，不是一个固定维度名。

- `images: Float[Array, "*b h w c"]`
    含义：最后三维固定是 `h,w,c`，前面可以有 1 个或多个批维。
- `state: Float[Array, "*b s"]`
    含义：最后一维是状态维 `s`，前面同样是任意批维。

常见例子：

1. 单样本（无显式 batch）
- `images["base_0_rgb"]`: `(224, 224, 3)`
- 这里可理解为 `*b` 为空。

2. 常规训练 batch
- `images["base_0_rgb"]`: `(32, 224, 224, 3)`
- `state`: `(32, 8)`
- 这里 `*b = (32,)`。

3. 多批维（例如设备维 + 本地 batch）
- `images["base_0_rgb"]`: `(8, 4, 224, 224, 3)`
- `state`: `(8, 4, 8)`
- 这里 `*b = (8, 4)`。

为什么这样设计：
- 让同一份模型代码同时兼容单样本推理、普通 batch 训练、以及多设备并行场景。

## 4. 输出规格：Actions

```python
# 简单定义
Actions = Float[Array, "*b action_horizon action_dim"]

# 例子：
# batch_size=32, action_horizon=10, action_dim=7
# Actions shape: (32, 10, 7)
```

## 5. 模型内部工作流

### 5.1 前向推理

```python
def compute_loss(rng, observation, actions, train=False):
    """
    计算 loss（训练）或采样（推理）
    
    Args:
        observation: Observation 对象
        actions: 真实动作序列（训练时有，推理时为 None）
        train: 是否训练模式（影响 dropout 等）
    """
```

### 5.2 采样（推理）

```python
def sample_actions(rng, observation):
    """
    给定观测，采样动作
    
    Returns:
        actions: Float[action_horizon, action_dim]
    """
```

## 6. inputs_spec 怎样使用

给定配置，模型能告诉你输入的确切形状：

```python
config = Pi0Config(
    pi05=True,
    action_horizon=10,
    action_dim=7,
)

observation_spec, actions_spec = config.inputs_spec(batch_size=32)

# observation_spec 是一个 Observation，每个字段是 jax.ShapeDtypeStruct
# 例如：
#   observation_spec.images["base_0_rgb"] = ShapeDtypeStruct((32, 224, 224, 3), dtype.float32)
#   observation_spec.state = ShapeDtypeStruct((32, 8), dtype.float32)

# actions_spec:
#   ShapeDtypeStruct((32, 10, 7), dtype.float32)
```

**为什么重要**：
- 数据加载器确保数据形状匹配
- 模型初始化需要知道参数形状
- 类型检查（JAX 会验证）

## 7. 权重初始化

`scripts/train.py:85-136`

```python
def init_train_state(config, init_rng, mesh, resume=False):
    """初始化训练状态"""
    
    # 第 1 步：创建模型框架（只知道形状，参数还没初始化）
    model = config.model.create(init_rng)
    
    # 第 2 步：从权重加载器加载预训练权重
    loaded_params = config.weight_loader.load(params_shape)
    # 这会把预训练的 Pi05 base 权重装载进去
    
    # 第 3 步：冻结某些权重
    params_to_train = params.filter(config.trainable_filter)
    # 有些权重可能 frozen（如 LoRA 微调时）
    
    # 第 4 步：建优化器状态
    opt_state = optimizer.init(params_to_train)
    
    return TrainState(
        step=0,
        params=params,
        model_def=model_def,
        opt_state=opt_state,
        ema_params=ema_params,  # 指数移动平均权重
    )
```

## 8. 实际代码追踪

打开以下文件按顺序阅读：

1. `src/openpi/models/pi0_config.py`：看 Pi0Config 定义
2. `src/openpi/models/model.py:74`：看 Observation 结构定义
3. `src/openpi/models/pi0.py`：看真实的 Pi0 模型实现
4. `src/openpi/models/gemma.py`：看 PaliGemma 的包装
5. `src/openpi/models/tokenizer.py`：看 token 化逻辑

## 9. 小实验：打印模型概览

```python
import jax
from openpi.training import config as _config

# 加载配置
cfg = _config.get_config("pi05_libero")

# 创建模型
rng = jax.random.key(0)
model = cfg.model.create(rng)

# 查看输入规格
obs_spec, act_spec = cfg.model.inputs_spec(batch_size=1)
print("Observation spec:", obs_spec)
print("Actions spec:", act_spec)

# 查看参数
from flax import nnx
state = nnx.state(model)
print("Model parameters shape:", jax.tree.map(lambda x: x.shape, state))
```

## 10. 关键概念速查

| 概念 | 意义 |
|------|------|
| BaseModelConfig | 模型配置蓝图 |
| .create(rng) | 初始化模型权重 |
| .inputs_spec() | 输入输出规格 |
| Observation | 结构化观测 |
| Actions | 动作序列张量 |
| TrainState | 训练状态容器 |
| params | 模型权重 |
| opt_state | 优化器状态 |

**下一课预告**：
- 深入讲解：想了解 Attention、RoPE、GQA 等细节？→ 先看 `tutorial/05b_Model_Architecture_And_Attention.md`（Pi0 架构完全解析）
- 高层封装：Policy 是怎样从模型包装出来，提供统一推理接口？→ 第6课
