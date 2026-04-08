# 第3课：为什么 Transforms 这样设计？设计哲学

## 学习目标
- 理解 Transforms 的设计原则（训练/推理统一）
- 掌握为什么是这个顺序（repack -> data -> norm -> model）
- 认识数据流的"坐标系"思想

## 0. 3分钟读懂 `transforms.py`（简洁版）

先抓住 3 个核心对象：

1. `DataTransformFn`：协议接口（Protocol）
- 只要求实现 `__call__(self, data) -> data`。
- 不是复杂继承树，而是“谁可调用谁就是 transform”。

2. `Group`：transform 容器
- `inputs`：模型前的数据变换链。
- `outputs`：模型后的数据变换链（主要推理时把模型输出转回环境动作格式）。

3. `compose` / `CompositeTransform`：顺序执行器
- 把多个 transform 串起来，按顺序执行。

`Group.push(...)` 这一行最容易迷惑：

```python
return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))
```

- `inputs` 是“旧的在前，新的在后”：`A -> B -> New1 -> New2`。
- `outputs` 是“新的在前，旧的在后”：`NewOut -> OldOut`。
- 这样做是为了让新增的输出后处理更靠近模型输出端，便于做“先解码再还原动作”等操作。

这里还用了 4 个 Python 常见语法：

- `@dataclass(frozen=True)`：自动生成构造函数，且实例不可变。
- `Sequence[DataTransformFn]`：类型注解，表示“一个 transform 序列”。
- `*` 参数（`def push(self, *, inputs=..., outputs=...)`）：强制关键字传参。
- `*` 解包（`(*a, *b)`）：把两个序列拼成一个新元组。

## 1. 核心设计思想：训练推理共享 Transforms

openpi 最聪明的设计之一就是：**同一套 Transforms 同时用于训练和推理**。

```
训练时：
  数据集 -> Repack -> Data -> Normalize -> Model -> 梯度

推理时：
  环境状态 -> Repack -> Data -> Normalize -> Model -> 动作
            
关键：中间这些 Transform 完全一样！
```

**好处**：
1. 线上线下一致，避免"训练-推理 skew"
2. 修改数据处理只需改一个地方
3. 推理时可复用训练的配置

## 2. Transform 顺序的哲学：三个"坐标系"

### 2.1 原始坐标系（Repack 后）

```python
# 字段名对齐，但值域、含义可能不同

"observations/image": np.uint8[H, W, 3]     # 像素值 0-255
"observations/state": np.float32[8]          # 关节角度，范围未知
"actions": np.float32[10, 7]                 # 目标关节，范围未知
"prompt": str                                 # 文本
```

### 2.2 数据坐标系（Data Transforms 后）

```python
# 任务特定的标准化，但不是均值/标准差归一化

"image": {
    "base_0_rgb": np.float32[H, W, 3] in [-1, 1]    # 已缩放
    ...
}
"state": np.float32[8]                      # 可能做了 delta
"actions": np.float32[10, 7]                # 可能转成 delta
"tokenized_prompt": np.int32[L]             # token ID
```

**作用**：这层处理 LIBERO/DROID/ALOHA 特有的逻辑。

### 2.3 模型坐标系（Normalize 后）

```python
# 统一的 z-score 归一化，适配标准深度学习

"state": (state - mean) / (std + eps)       # 期望值 ~0, 标准差 ~1
"actions": (actions - mean_act) / (std_act + eps)
"tokenized_prompt": np.int32[L]             # token ID 本身不 normalize
```

**作用**：让梯度流量均匀，加快收敛，减少数值不稳定。

## 3. 为什么不能改顺序？

如果你把 Normalize 放在 Data Before，会发生什么？

```python
# 错：先 normalize，再 Data transforms

# Input
state: np.float32[8]  值域不知道

# Normalize
state_norm = (state - global_mean) / global_std  # 缩放

# LiberoInputs
state_delta = state_norm - state_norm[0]         # 这会爆炸！
```

**错误的原因**：
- 全局归一化是基于数据集统计
- 但 LiberoInputs 期望处理"原始"关节角度
- 不能对已归一化的值做 delta

## 4. 实际例子：LIBERO 的 delta action 处理

### 4.1 未处理

```python
# 原始数据
state: [1.5, 0.2, -0.1, ...]  # 当前关节角
actions: [[1.51, 0.21, ...],
          [1.52, 0.22, ...],
          ...]                 # 目标角度序列
```

### 4.2 LeRobotLiberoDataConfig 告诉系统：不要 extra_delta_transform

`src/openpi/training/config.py:744-755`

```python
TrainConfig(
    name="pi05_libero",
    data=LeRobotLiberoDataConfig(
        repo_id="physical-intelligence/libero",
        extra_delta_transform=False,  # <-- LIBERO 已经是 delta！
    ),
    ...
)
```

### 4.3 如果有 extra_delta_transform

```
如果原始数据是"绝对位置"：

actions (绝对): [1.51, 1.52, 1.53, ...]

加 DeltaActions transform:

actions (相对): [0.01, 0.02, 0.03, ...]  # 相对于当前位置的增量
```

**关键点**：不同任务、不同数据源有不同的习惯。Transforms 提供灵活性。

## 5. Image Transforms 能告诉我们什么

LIBERO 示例代码（不实际运行）：

```python
# 阶段 1：Data
class LiberoInputs:
    def __call__(self, data):
        image = data["observation/image"]  # uint8[H, W, 3]
        
        # 关键操作 1：dtype 转换
        image = image.astype(np.float32) / 255.0 * 2.0 - 1.0  # 在 [-1, 1]
        
        # 关键操作 2：resize（如果需要）
        image = resize_if_needed(image, (224, 224))
        
        return {"image": image, ...}

# 阶段 2：Normalize
class Normalize:
    def __call__(self, data):
        # 如果 image 在 [-1, 1]，normalize 是可选的
        # 或这里可能不对 image 做任何操作
        return data

# 阶段 3：Model (在模型内部)
def preprocess_observation(observation):
    for key in observation.images:
        image = observation.images[key]
        
        if training:
            # 数据增强（旋转、裁剪等）
            image = data_augmentation(image)
        
        return image
```

**为什么这样分配职责**：
- **Data layer**：修复格式、缩放、resize（所有环境通用）
- **Model **：增强、任务特定的图像处理 (只在训练时)

## 6. Prompt/Token 的处理链

Prompt 是一条完全独立的处理链：

```python
# 原始
"prompt": "Pick up the cube"

# TokenizePrompt（Model Transform）
"tokenized_prompt": np.int32[256]      # 填充到 256
"tokenized_prompt_mask": np.bool[256]  # 哪些位置有效

# Normalize（如果有）
通常 token ID 本身不 normalize（它们是离散值）

# 在模型内部
嵌入层：token ID -> embedding vector
-> 这才是浮点，会被梯度影响
```

### 6.1 `TokenizePrompt` 代码逐行解释

对应实现：`src/openpi/transforms.py` 中 `TokenizePrompt`。

```python
@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}
```

简洁理解：

1. 这是一个 transform：输入 `data` 字典，输出新的 `data` 字典。
2. 先取出并删除 `prompt`：`data.pop("prompt", None)`。
3. 没有 `prompt` 直接报错，因为文本是模型必需输入。
4. `discrete_state_input=True` 时，额外要求 `state` 存在。
5. `prompt` 可能是 `np.ndarray` 标量（不是 Python `str`），所以用 `.item()` 转成字符串。
6. 调用 tokenizer 生成：
   - `tokenized_prompt`: token id 序列
   - `tokenized_prompt_mask`: 有效 token 的 mask（padding 为 False）
7. 返回新字典：保留原来其它字段，并追加两个 token 字段。

`discrete_state_input` 的语义：

- `False`（常见于 pi0）：只 tokenize 文本 prompt。
- `True`（pi0.5 常见设定）：把离散化 state 也拼进文本再 tokenize。

### 6.2 `PaligemmaTokenizer` 在做什么

对应实现：`src/openpi/models/tokenizer.py` 中 `PaligemmaTokenizer`。

核心职责只有两步：

1. 加载 SentencePiece 模型
2. 把 `prompt`（以及可选 `state`）编码成定长 token + mask

最关键一行：

```python
tokens = self._tokenizer.encode(full_prompt, add_bos=True)
```

这里的行为要点：

1. `full_prompt` 是模板文本，例如：
     - `Task: pick up cup, State: 12 45 201 ...;\nAction: `
2. `encode` 会按 SentencePiece 子词规则切分，不是按空格简单切词。
3. 标点和换行也会进入分词过程（如 `:`, `,`, `;`, `\n`）。
4. `add_bos=True` 会在最前面加 BOS token。
5. 返回的是 token id 列表（整数序列），后续再 pad/truncate 到 `max_len`。

为什么这对 pi0.5 重要：

- pi0.5 路径里，`state` 会先离散化到 256 个桶，再拼进文本：
    - `discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1`
- 这样模型把状态也当作“离散语言前缀”来读。

补充：在 VS Code 里 `encode()` 可能无法跳转到源码，是因为它来自 `sentencepiece` 的编译扩展（C++/pybind），不是普通 Python 函数实现。

## 7. 设计模式：Factory Pattern

Transforms 的创建用了工厂模式，为什么

？

```python
# 配置定义工厂
class LeRobotLiberoDataConfig(DataConfigFactory):
    def create(self, assets_dirs, model_config):
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(...)],
            outputs=[libero_policy.LiberoOutputs()],
        )
        return DataConfig(data_transforms=data_transforms, ...)
```

**好处**：
- 不同 config 能组装不同的 Transform 链
- 训练/推理代码不用改
- 实验新 Transform 只需新建 config

## 8. 常见错误与修复

### 错误 1：在推理时用了只有训练的 Transform

```python
# 错：数据增强只应在训练时用
@jax.vmap
def train_step(image):
    image = random_crop(image)  # ← 推理时会失败（无 RNG）
    return model(image)
```

**修复**：
```python
# 分离
def train_step(image, rng):
    image = random_crop(image, rng)  # 有 RNG
    
def infer_step(image):
    # 不调用 random_crop
    return model(image)
```

### 错误 2：Normalize 的 stats 不匹配

```python
# 训练时：用 A 数据集的 stats
norm_stats_train = {"mean": [0, 1, 2], "std": [1, 1, 1]}

# 推理时：用 B  数据集的 stats（或忘了改）
norm_stats_infer = {"mean": [1, 2, 3], "std": [2, 2, 2]}

# 结果：模型看到的输入分布完全不同，性能崩溃
```

**修复**：
```python
# 推理时从相同 checkpoint 加载 norm_stats
norm_stats = load_from_checkpoint(checkpoint_dir)
policy = create_policy(norm_stats=norm_stats)
```

## 9. 小实验：手写一个 Transform 链

```python
import numpy as np
from openpi.transforms import DataTransformFn, compose

# 自定义 Transform 1：缩放
class ScaleImage(DataTransformFn):
    def __call__(self, data):
        if "image" in data:
            data["image"] = data["image"] / 255.0  # 0-1
        return data

# 自定义 Transform 2：添加噪声（训练专用）
class AddNoise(DataTransformFn):
    def __init__(self, noise_level=0.01):
        self.noise_level = noise_level
    
    def __call__(self, data):
        if "image" in data:
            noise = np.random.randn(*data["image"].shape) * self.noise_level
            data["image"] += noise
        return data

# 组成链
transforms = [
    ScaleImage(),
    AddNoise(0.01),
]
transform_chain = compose(transforms)

# 测试
data = {"image": np.uint8(np.random.randint(0, 256, (224, 224, 3)))}
out = transform_chain(data)
print(out["image"].min(), out["image"].max())  # 应该在 ~[-0.1, 1.1]
```

## 10. 关键概念速查

| 概念 | 位置 | 职责 |
|------|------|------|
| RepackTransform | repack_transforms | 字段对齐 |
| LiberoInputs | data_transforms | 任务适配（图像、状态格式） |
| Normalize | 全局 | Z-score 归一化 |
| TokenizePrompt | model_transforms | 文本 -> token |
| Config.data_transforms | 配置 | 定义某任务的所有数据处理 |

## 11. 在 openpi 里追踪

1. 打开 `src/openpi/training/config.py:282` (LeRobotLiberoDataConfig)
2. 看 `.create()` 方法如何组装 `data_transforms`、`model_transforms`
3. 追踪 `libero_policy.LiberoInputs` 的实现
4. 看 `scripts/compute_norm_stats.py` 怎样预计算 norm_stats

**下一课预告**：配置系统是怎样把这一切串联起来的？
