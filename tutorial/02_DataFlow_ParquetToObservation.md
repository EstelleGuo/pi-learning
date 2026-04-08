# 第2课：数据流 101 — 从 Parquet 到 Observation

## 学习目标
- 理解一个数据样本经历的变换链
- 掌握 `Observation` 数据结构
- 认识数据加载器工作流

## 1. 数据来源：Parquet 文件

LIBERO 数据集存储为 Parquet（列式二进制格式），每个文件包含一个 episode。

```bash
# 查看结构
python -c "
import pandas as pd
df = pd.read_parquet('/home/hanyu/openpi/data/episode_000000.parquet')
print(df.columns)  # 有哪些字段
print(df.shape)    # 行数（时间步）
print(df.dtypes)   # 每列类型
"
```

**典型结构**：
```
Frame Columns:
  - observation.images.base_0_rgb: uint8[H, W, 3]
  - observation.images.left_wrist_0_rgb: uint8[H, W, 3]
  - observation.state: float32[8]  (关节位置)
  - action: float32[7]              (目标关节位置)
  - meta/is_terminal: bool
  - ...其他元数据
```

**关键点**：
- 每一行是一个时间步
- 与训练周期对应（通常50-200步/episode）

## 2. 数据加载阶段

### 2.1 直接从 Parquet 读取（LeRobot 数据集）

`src/openpi/training/data_loader.py:130-155`

```python
def create_torch_dataset(data_config, action_horizon, model_config):
    """从 LeRobot 数据集创建 Dataset"""
    
    # LeRobot 包装了 Parquet，提供随机访问
    dataset = lerobot_dataset.LeRobotDataset(
        repo_id="physical-intelligence/libero",  # 你的数据集 ID
        delta_timestamps={
            "actions": [t / fps for t in range(action_horizon)]
        }
    )
    
    # LeRobot.__getitem__(idx) 返回字典：
    # {
    #   "observation/image": np.uint8[H, W, 3],
    #   "observation/wrist_image": np.uint8[H, W, 3],
    #   "observation/state": np.float32[8],
    #   "actions": np.float32[action_horizon, 7],  <-- 重点：已经是序列了！
    # }
    return dataset
```

**关键概念**：
- `action_horizon`：动作序列长度（如 10 步）
- LeRobot 自动负责"当前状态 + 接下来 10 个动作"的配对

### 2.2 批处理（Batching）

```python
def create_torch_data_loader(...):
    data_loader = TorchDataLoader(
        dataset,
        batch_size=32,  # 同时处理 32 个样本
        shuffle=True,
    )
    # 迭代时产生：
    # batch = {
    #   "observation/image": np.float32[32, H, W, 3],  # 批维度!
    #   ...
    # }
    for batch in data_loader:
        yield batch
```

## 3. 数据预处理链（Transforms）

这是最关键的部分。数据在送进模型前要经历多个变换。

`src/openpi/training/data_loader.py:172-191`

```python
def transform_dataset(dataset, data_config):
    """按照 config，应用变换链"""
    
    # 变换顺序很重要！
    transforms = [
        # 第1步：重打包（解决字段名不匹配）
        *data_config.repack_transforms.inputs,
        
        # 第2步：数据特定变换（如 Libero input 映射）
        *data_config.data_transforms.inputs,
        
        # 第3步：归一化
        Normalize(norm_stats),
        
        # 第4步：模型特定变换（如 tokenization）
        *data_config.model_transforms.inputs,
    ]
    
    return TransformedDataset(dataset, transforms)
```

### 3.1 第1步：重打包（RepackTransform）

`src/openpi/transforms.py:80-95`

Parquet 里的键名可能不符合模型期望。重打包解决这个。

```python
# input: LeRobot 数据
batch = {
    "observation/image": np.uint8[32, 256, 256, 3],
    "observation/wrist_image": np.uint8[32, 256, 256, 3],
    "observation/state": np.float32[32, 8],
    "actions": np.float32[32, 10, 7],
}

# RepackTransform 映射
repack = RepackTransform({
    "observation/image": "observation/image",      # 直接映射
    "observation/wrist_image": "observation/wrist_image",
    "observation/state": "observation/state",
    "actions": "actions",
    "prompt": "prompt",
})

# output
batch_repacked = repack(batch)
# 现在键名对齐了，但内容还没变
```

### 3.2 第2步：LIBERO 输入映射（LiberoInputs）

`src/openpi/policies/libero_policy.py:30-85`

这是"任务适配层"，把 LIBERO 数据格式转成模型期望的格式。

```python
class LiberoInputs(DataTransformFn):
    """LIBERO 专用输入映射"""
    
    def __call__(self, data):
        # 关键变换 1：图像从 uint8 转 float32 归一化到 [-1, 1]
        base_image = np.asarray(data["observation/image"])
        if base_image.dtype == np.uint8:
            base_image = base_image.astype(np.float32) / 255.0 * 2.0 - 1.0
        
        # 关键变换 2：补齐缺失视图
        wrist_image = np.asarray(data["observation/wrist_image"])
        right_wrist = np.zeros_like(base_image)  # 右腕摄像头不存在
        
        # 创建标准输入字典
        return {
            "state": data["observation/state"],           # float32[*b, 8]
            "image": {
                "base_0_rgb": base_image,                 # float32[*b, H, W, 3]
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": right_wrist,         # 全 0
            },
            "image_mask": {
                "base_0_rgb": np.True_,                   # 有效
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,           # 无效（补充的）
            },
            "actions": data["actions"],                    # float32[*b, 10, 7]
            "prompt": data.get("prompt", ""),
        }
```

**输出格式**（中间格式，还没 normalize）：
```python
{
    "state": np.float32[32, 8],          # 机器人状态
    "image": {
        "base_0_rgb": np.float32[32, 224, 224, 3],
        "left_wrist_0_rgb": np.float32[32, 224, 224, 3],
        "right_wrist_0_rgb": np.float32[32, 224, 224, 3],
    },
    "image_mask": {"base_0_rgb": True, ...},
    "actions": np.float32[32, 10, 7],
    "prompt": str,
}
```

### 3.3 第3步：归一化（Normalize）

`src/openpi/transforms.py:126-160`

用预计算的 mean/std 进行 z-score 归一化。

```python
# input: 上面 LiberoInputs 的输出
data = {
    "state": np.float32[32, 8],     # 值域任意
    "actions": np.float32[32, 10, 7],
}

# 假设提前计算的 norm_stats
norm_stats = {
    "state": NormStats(mean=mean_state, std=std_state),
    "actions": NormStats(mean=mean_action, std=std_action),
}

# 归一化
normalizer = Normalize(norm_stats)
data_norm = normalizer(data)
# state: (state - mean_state) / (std_state + 1e-6)
# actions: (actions - mean_action) / (std_action + 1e-6)
```

**效果**：所有值缩放到大约 [-1, 1] 范围。

### 3.4 第4步：模型变换（TokenizePrompt）

`src/openpi/transforms.py:308-330`

把文本提示转成 token ID，供模型处理。

```python
# input
data = {
    "prompt": "Pick up the cube",
    "state": np.float32[32, 8],
    ...
}

# TokenizePrompt 内部
from openpi.models.tokenizer import PaligemmaTokenizer
tokenizer = PaligemmaTokenizer(max_len=256)

# "Pick up the cube" -> token IDs
tokens, token_masks = tokenizer.tokenize("Pick up the cube", state=None)
# tokens: np.int32[256]  (padding 到最大长度)
# token_masks: np.bool[256]

# output
data_tokenized = {
    "tokenized_prompt": tokens,
    "tokenized_prompt_mask": token_masks,
    "state": ...,
    ...
}
```

## 4. 最终：Observation 对象

所有变换完成后，字典转成 `Observation` 结构化对象。

`src/openpi/models/model.py:82-145`

```python
from openpi.models.model import Observation

# 在模型入口：
obs_dict = {
    "image": {"base_0_rgb": np.float32[...], ...},
    "image_mask": {"base_0_rgb": np.bool, ...},
    "state": np.float32[32, 8],
    "tokenized_prompt": np.int32[32, 256],
    "tokenized_prompt_mask": np.bool[32, 256],
}

# 转成 Observation
observation = Observation.from_dict(obs_dict)
# 现在是类型安全的数据类
```

## 5. 小结：数据流全景

```
Parquet 文件 
  ↓
LeRobot 数据集 (随机访问)
  ↓
Batch (32 个样本)
  ↓
RepackTransform (字段对齐)
  ↓
LiberoInputs (任务适配)
  ↓
Normalize (z-score)
  ↓
TokenizePrompt (文本→tokens)
  ↓
Observation 对象
  ↓
模型 (JAX)
```

## 6. 在 openpi 代码中追踪

1. 打开 `scripts/train.py:220`，追踪 `create_data_loader` 调用
2. 进入 `src/openpi/training/data_loader.py:223`
3. 看 `create_torch_dataset` 如何创建 LeRobot 数据集
4. 看 `transform_dataset` 怎样组装变换链
5. 跟踪每个 transform 的具体实现

## 7. 关键参数（下一课会讲）

- `action_horizon`: 多少步的动作序列？通常 10
- `batch_size`: 多少个样本一批？通常 32
- `norm_stats`: 从哪里加载预计算的归一化参数？

**下一课预告**：Transforms 为什么这样设计？共个为什么是这个顺序？
