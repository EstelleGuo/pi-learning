# 第6课：Policy 是推理的统一接口

## 学习目标
- 理解 Policy 的设计（JAX 与 PyTorch 统一接口）
- 掌握 transforms 在推理中的角色
- 认识如何从检查点创建可部署的 Policy

## 1. Policy 是什么

Policy 是**模型 + 数据处理 + 超参数**的统一包装。

```python
from openpi.policies import policy as _policy

# 创建 policy
policy = Policy(
    model=trained_model,
    transforms=[repack_transform, data_transform, normalize, model_transform],
    output_transforms=[...],
    sample_kwargs={"temperature": 0.8},
)

# 推理
obs = {
    "state": np.float32[8],
    "image": np.uint8[224, 224, 3],
    "wrist_image": np.uint8[224, 224, 3],
    "prompt": "pick up the cube",
}

result = policy.infer(obs)
# 返回：
# {
#     "actions": np.float32[10, 7],
#     "state": np.float32[8],
#     "policy_timing": {"infer_ms": 42.3},
# }
```

## 2. Policy 内部工作流

`src/openpi/policies/policy.py:20-100`

```python
class Policy(BasePolicy):
    def infer(self, obs):
        # 第 1 步：应用输入 transforms
        inputs = self._input_transform(obs)
        
        # 第 2 步：打包成 Observation 对象
        observation = Observation.from_dict(inputs)
        
        # 第 3 步：调用模型采样
        if self._is_pytorch_model:
            # PyTorch 路径
            outputs = self._sample_actions(device, observation)
        else:
            # JAX 路径
            outputs = self._sample_actions(rng, observation)
        
        # 第 4 步：应用输出 transforms
        outputs = self._output_transform(outputs)
        
        # 第 5 步：添加性能指标
        outputs["policy_timing"] = {"infer_ms": ...}
        
        return outputs
```

## 3. 两条推理路径

### 3.1 JAX 路径

```python
# 初始化时
self._sample_actions = nnx_utils.module_jit(model.sample_actions)
self._rng = rng

# 推理时
self._rng, sample_rng = jax.random.split(self._rng)
outputs = self._sample_actions(sample_rng, observation)
```

**特点**：
- 需要 PRNG key
- JIT 编译，快速
- 用于高性能推理

### 3.2 PyTorch 路径

```python
# 初始化时
self._model = model.to(device)
self._model.eval()

# 推理时
with torch.no_grad():
    outputs = self._sample_actions(device, observation)
```

**特点**：
- 不需要 PRNG
- eval() 模式（无 dropout）
- 用于研究/调试

## 4. 关键函数：create_trained_policy

这是从检查点创建可部署 Policy 的标准方式。

`src/openpi/policies/policy_config.py:13-90`

```python
def create_trained_policy(
    train_config,
    checkpoint_dir,
    *,
    default_prompt=None,
    norm_stats=None,
) -> Policy:
    """从训练好的模型创建 Policy"""
    
    # 第 1 步：判断是 JAX 还是 PyTorch
    is_pytorch = os.path.exists(os.path.join(checkpoint_dir, "model.safetensors"))
    
    # 第 2 步：加载模型
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
    else:
        model = train_config.model.load(restore_params(checkpoint_dir / "params"))
    
    # 第 3 步：获取数据配置
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    
    # 第 4 步：加载归一化统计
    if norm_stats is None:
        norm_stats = load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
    
    # 第 5 步：组装 transforms 链
    return Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        metadata=train_config.policy_metadata,
    )
```

## 5. 推理时的 transforms 闭环

**训练时**：
```
原始数据 -> Repack -> Data -> Normalize -> Model -> Loss
```

**推理时**：
```
环境观测 -> Repack -> Data -> Normalize -> Model -> 反 Normalize -> Data Outputs -> 动作
```

**特别的**：Unnormalize 在模型输出后，把动作从归一化空间转回真实空间。

```python
# 训练
norm_actions = (actions - mean) / std  # 进去

# 推理
pred_norm_actions = model(obs)         # 模型输出归一化值
pred_actions = pred_norm_actions * std + mean  # Unnormalize
```

## 6. 逐行读 infer（JAX 小白版）

你给的代码在 `src/openpi/policies/policy.py:67` 左右。它做的是：

`obs(dict) -> 输入 transform -> 加 batch 维 -> sample_actions -> 输出 transform -> 返回动作`

### 6.1 输入复制与预处理

```python
inputs = jax.tree.map(lambda x: x, obs)
inputs = self._input_transform(inputs)
```

- `jax.tree.map`：对嵌套结构（dict/list/tuple）里的每个叶子做同一操作。
- 这里 `lambda x: x` 是“浅复制语义”的保护写法，避免后续 transform 原地改动 `obs`。
- `_input_transform` 是你前面学过的链：`Repack/Data/Normalize/Model inputs`。

JAX 常见用法：

```python
# 所有叶子都 +1
new_tree = jax.tree.map(lambda x: x + 1, tree)
```

### 6.2 JAX 路径：补 batch 维 + PRNG key 管理

```python
inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
```

- `jnp.asarray(x)`：转成 JAX array。
- `np.newaxis`：在最前面加一个维度，把单样本变成 batch=1。
    - 例：`(224,224,3) -> (1,224,224,3)`，`(8,) -> (1,8)`。
- `jax.random.split(key)`：JAX 随机数是函数式的，不会隐式更新全局状态。
    - 必须手动把旧 key 拆成两个：
    - 一个存回 `self._rng`（留给下次推理）
    - 一个给本次 `sample_actions`。

JAX 常见误区：

- 错：反复用同一个 key，会得到重复随机性。
- 对：每次调用前 `split` 一次。

### 6.3 PyTorch 路径对照

```python
inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
sample_rng_or_pytorch_device = self._pytorch_device
```

- 思路与 JAX 一样：也加 batch 维（`[None, ...]`）。
- 区别：不是传 `rng key`，而是传设备（`cuda:0`/`cpu`）。

### 6.4 可选 noise 的处理

```python
sample_kwargs = dict(self._sample_kwargs)
if noise is not None:
        noise = jnp.asarray(noise)  # JAX 路径
        if noise.ndim == 2:
                noise = noise[None, ...]
        sample_kwargs["noise"] = noise
```

- `dict(self._sample_kwargs)`：先拷贝，避免污染默认参数。
- 若噪声 shape 是 `(action_horizon, action_dim)`，补成 `(1, action_horizon, action_dim)`。
- 这样和 batch 输入保持一致。

### 6.5 模型调用与计时

```python
observation = _model.Observation.from_dict(inputs)
start_time = time.monotonic()
outputs = {
        "state": inputs["state"],
        "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
}
model_time = time.monotonic() - start_time
```

- `Observation.from_dict`：把普通 dict 转成模型期望的数据结构。
- `_sample_actions(...)`：真正前向推理的位置。
- `time.monotonic()`：单调时钟，适合做耗时统计（不受系统时间调整影响）。

### 6.6 去掉 batch 维并转回 numpy

```python
outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
```

- 因为前面人为加了 batch=1，这里取第 0 个样本还原。
- 最终对外统一返回 numpy，便于环境/客户端直接消费。

### 6.7 输出后处理

```python
outputs = self._output_transform(outputs)
outputs["policy_timing"] = {"infer_ms": model_time * 1000}
```

- `_output_transform` 常见包含：
    - `ExtractFASTActions`（FAST token -> 连续动作）
    - `Unnormalize`（归一化动作 -> 真实动作）
    - 数据域 `outputs` 变换（如 LiberoOutputs）
- `policy_timing` 是在线服务里常用的监控字段。

### 6.8 为什么 infer 的 outputs 里要放 state（用于还原动作空间）

`infer` 里这行不是多余的：

```python
outputs = {
    "state": inputs["state"],
    "actions": self._sample_actions(...),
}
```

原因是：某些输出变换要做“delta -> absolute”还原，必须同时拿到 `state` 和 `actions`。

在 `src/openpi/transforms.py:226` 的 `AbsoluteActions` 里：

```python
state, actions = data["state"], data["actions"]
actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
```

这段代码的含义：

- 模型可能输出的是相对动作（delta）。
- 输出阶段要加回当前状态，得到环境可执行的绝对动作。
- 如果 `outputs` 里没有 `state`，这里无法计算。

在策略构造时，`output_transforms` 的顺序是（`src/openpi/policies/policy_config.py:86`）：

```python
[
    *data_config.model_transforms.outputs,
    transforms.Unnormalize(...),
    *data_config.data_transforms.outputs,
    *repack_transforms.outputs,
]
```

其中 `data_transforms.outputs` 就可能包含 `AbsoluteActions`。例如：

- `src/openpi/training/config.py:267`（Aloha 可选）
- `src/openpi/training/config.py:342`（Libero 可选）
- `src/openpi/training/config.py:448`（DROID 关节位置动作）

所以 `infer` 输出先带上 `state`，是为了让输出变换链能完整执行“动作空间还原”。

### 6.9 一张“形状流转”小抄

假设：`state=(8,)`，`image=(224,224,3)`，模型输出 `actions=(1,10,7)`。

1. 输入 obs：`state(8,)`
2. `jnp.asarray + newaxis`：`state(1,8)`
3. 模型输出：`actions(1,10,7)`
4. 去 batch 维：`actions(10,7)`
5. output transform 后返回给环境执行

### 6.10 复习速查：`__call__`、`Protocol`、`AbsoluteActions`

这一节给你“考前 30 秒复习版”。

#### A. `__call__` 一眼记忆

定义：对象实现了 `__call__`，就能像函数一样调用。

```python
class T:
    def __call__(self, x):
        return x + 1

t = T()
t(3)          # 等价于 t.__call__(3)
```

在本仓库里：
- `Normalize(...)`、`AbsoluteActions(...)` 这类 transform 都是“可调用对象”。
- 所以可以统一写成 `data = transform(data)`。

#### B. `DataTransformFn` 为什么用 `Protocol`

一句话：它要的是“接口形状”，不是“继承关系”。

你只要满足这个签名就行：

```python
__call__(data: DataDict) -> DataDict
```

好处：
- 类实例可以当 transform
- 函数也可以当 transform
- 组合器 `compose(...)` 也能统一处理

这就是 `Protocol` 的价值：灵活 + 有类型检查。

#### C. `AbsoluteActions` 这行 numpy 怎么看

代码：

```python
actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
```

按步骤拆：

1. `state[..., :dims]`
- 取 `state` 的前 `dims` 维。

2. `np.where(mask, state[..., :dims], 0)`
- mask 为 `True`：取 state 对应维度
- mask 为 `False`：填 0
- 得到“只在需要维度上有值”的偏移量

3. `np.expand_dims(..., axis=-2)`
- 在倒数第二维补一个轴，便于和 `actions[..., :dims]` 做广播相加。
- 常见从 `(B, D)` 变为 `(B, 1, D)`，可对整段 action horizon 共享同一个 state 偏移。

4. `+=`
- 原地加法，把 delta action 还原成 absolute action。

#### D. 形状小例子（最实用）

假设：
- `actions.shape = (1, 10, 7)`
- `state.shape = (1, 7)`
- `mask = [T, T, T, T, T, T, F]`

过程：
- `np.where(...)` -> `(1, 7)`，最后一维只保留前 6 个状态值
- `expand_dims(axis=-2)` -> `(1, 1, 7)`
- 与 `actions[..., :7]` 广播相加 -> `(1, 10, 7)`

结果：10 步动作里，关节维被加回当前状态，夹爪维保持原语义（由 mask 控制）。

#### E. 快速自检（复习时用）

- 看到 `transform(data)`：先问“这个对象有没有 `__call__`？”
- 看到 `Protocol`：先问“这是接口约束还是继承约束？”
- 看到 `np.where + expand_dims`：先问“它在做筛维度还是做广播对齐？”

## 7. PolicyRecorder：记录推理过程

有时你要保存 Policy 的行为用于调试或分析。

`src/openpi/policies/policy.py:113-137`

```python
class PolicyRecorder(BasePolicy):
    def __init__(self, policy, record_dir):
        self._policy = policy
        self._record_dir = record_dir
    
    def infer(self, obs):
        result = self._policy.infer(obs)
        
        # 保存输入和输出
        data = {"inputs": obs, "outputs": result}
        np.save(self._record_dir / f"step_{self._record_step}", data)
        
        return result
```

使用：

```python
policy = create_trained_policy(config, checkpoint_dir)
policy = PolicyRecorder(policy, "policy_records/")

# 每次 infer 都会保存
for obs in observations:
    policy.infer(obs)
```

## 8. 服务化：从 Policy 到 WebSocket 服务

`scripts/serve_policy.py:16-150`

```python
def main(args: Args):
    # 创建 policy
    policy = create_policy(args)
    
    # 可选：包装记录器
    if args.record:
        policy = PolicyRecorder(policy, "policy_records")
    
    # 启动 WebSocket 服务
    server = WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    
    server.serve_forever()
```

**然后客户端可以**：

```python
from openpi_client import WebsocketClientPolicy

client = WebsocketClientPolicy(
    server_url="ws://localhost:8000",
)

action = client.infer(obs)
```

## 9. 实际场景：推理工作流

### 场景 1：单步推理

```python
policy = create_trained_policy(config, checkpoint_dir)

# 从环境获取观测
obs = env.reset()

for step in range(episode_length):
    # 推理
    result = policy.infer(obs)
    actions = result["actions"]  # shape: (10, 7)
    
    # 执行动作（通常只执行第一个）
    env.step(actions[0])
    obs, reward, done, _ = env.step(actions[0])
```

### 场景 2：批量评估

```python
policy = create_trained_policy(config, checkpoint_dir)

# 从多个 episode 集合批量推理
observations_batch = [obs1, obs2, ..., obs32]  # 32 个观测

# Policy 可能支持批处理
results = [policy.infer(obs) for obs in observations_batch]
```

## 10. 推理配置传播

在 `create_trained_policy` 中，关键参数被保存到 Policy：

```python
policy.metadata = {
    "action_dim": 7,
    "action_horizon": 10,
    "model_type": "pi05",
    "robot_platform": "libero",
}

# 客户端可以查询
print(policy.metadata)
```

## 11. 关键概念速查

| 概念 | 位置 |职责 |
|------|------|------|
| Policy | policy.py:20 | 统一推理接口 |
| create_trained_policy | policy_config.py:13 | 从检查点创建 Policy |
| PolicyRecorder | policy.py:113 | 记录推理过程 |
| WebsocketPolicyServer | serving/ | 服务化推理 |
| WebsocketClientPolicy | openpi-client/ | 推理客户端 |
| infer() | 核心方法 | 观测 -> 动作 |

**下一课预告**：先看 `tutorial/06a_Async_WebSocket_Serving.md`（异步与 WebSocket 服务化），再进入训练循环（`tutorial/07_Training_Loop.md`）。
