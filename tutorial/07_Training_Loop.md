# 第7课：训练循环剖析 — 一步一步的梯度

## 学习目标
- 理解单一训练步的完整流程
- 掌握梯度计算、优化更新、EMA
- 认识 JIT 编译对性能的影响

## 1. 训练步的三个阶段

`scripts/train.py:137-191`

```python
def train_step(
    config: TrainConfig,
    rng: KeyArray,
    state: TrainState,
    batch: tuple[Observation, Actions],
) -> tuple[TrainState, dict]:
    """一个训练步"""
    
    model = nnx.merge(state.model_def, state.params)
    model.train()
    
    # ========== 阶段 1：前向 + 反向 ==========
    
    @typecheck
    def loss_fn(model, rng, obs, acts):
        loss = model.compute_loss(rng, obs, acts, train=True)
        return jnp.mean(loss)
    
    train_rng = jax.random.fold_in(rng, state.step)
    
    # 关键：nnx.value_and_grad 计算 loss 和梯度
    loss, grads = nnx.value_and_grad(loss_fn, argnums=0)(
        model, train_rng, obs, acts
    )
    
    # ========== 阶段 2：参数更新 ==========
    
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    
    # 更新模型
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    
    # ========== 阶段 3：EMA 更新 ==========
    
    new_state = dataclasses.replace(
        state,
        step=state.step + 1,
        params=new_params,
        opt_state=new_opt_state
    )
    
    if state.ema_decay is not None:  # 指数移动平均
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params
            )
        )
    
    # 计算日志信息
    kernel_params = nnx.state(model, ...)  # 只取权重矩阵
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    
    return new_state, info
```

## 2. 阶段详解

### 2.1 前向 + 反向

```python
# compute_loss 是模型自己定义的
loss = model.compute_loss(rng, observation, actions, train=True)

# 这里 loss 是每个样本的 loss，形状 (batch_size,)
# 然后 mean 得到标量，用于反向传播
```

**关键点**：
- `train=True` 影响 dropout、batch norm 等行为
- `rng` 用于随机增强等操作的可复现性

### 2.2 梯度计算

```python
# nnx.value_and_grad：既返回 loss 值，又计算梯度
loss, grads = nnx.value_and_grad(loss_fn)(model, ...)

# grads 是与 model 参数同结构的梯度树
# 每个梯度 grad_w 对应参数 w，表示 ∂loss/∂w
```

### 2.3 参数冻结过滤

```python
# LoRA 微调时可能冻结大部分权重
trainable_params = state.params.filter(config.trainable_filter)

# trainable_filter 是一个 nnx.Filter，例如：
# nnx.All(nnx.Param, nnx.Not(regex(".*_frozen")))
```

### 2.4 优化器更新

```python
# optimizer 是 AdamW、SGD 等
updates, new_opt_state = state.tx.update(
    grads,           # 梯度
    state.opt_state, # 优化器状态（如 Adam 的 m, v）
    params           # 当前参数
)

# updates 是与 params 同形的更新量
new_params = optax.apply_updates(params, updates)
# new_params = params + updates
```

**Optax 详解**：
```python
# 例如 Adam 的更新过程
m_new = beta1 * m_old + (1 - beta1) * grads      # 一阶矩
v_new = beta2 * v_old + (1 - beta2) * grads**2   # 二阶矩
update = -lr * m_new / (sqrt(v_new) + eps)
```

### 2.5 EMA（指数移动平均）

有时不用最新参数去推理，而用所有历史参数的加权平均：

```python
# 训练过程中
ema_param = 0.999 * ema_param_old + 0.001 * new_param

# 推理时（可选）
use_params = ema_params  # 而不是 params
```

**好处**：更稳定的推理性能。

## 3. JIT 编译带来的性能收益

`scripts/train.py:243-251`

```python
# 编译训练步
ptrain_step = jax.jit(
    functools.partial(train_step, config),
    in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
    out_shardings=(train_state_sharding, replicated_sharding),
    donate_argnums=(1,),  # 允许重用 train_state 的内存
)
```

**第一次调用**（编译）：
1. Python 代码转成 XLA 计算图
2. 优化和下沉到设备
3. 耗时（可能几秒）

**后续调用**（执行）：
1. 直接执行编译结果
2. 极速（几毫秒）

## 3.1 NNX 函数速查（`scripts/train.py`）

这一节专门回答：`train.py` 里每个 `nnx` API 在哪里用、做什么、为什么要这样用。

| 函数 | 代码位置 | 做什么 | 为什么需要 |
|------|----------|--------|------------|
| `nnx.split(model)` | `scripts/train.py:97` | 把模型拆成 `graphdef + state` | 方便把外部加载的参数安全注入到 state |
| `nnx.merge(graphdef, state)` | `scripts/train.py:100`, `scripts/train.py:143` | 把结构和参数拼回可执行模型 | 初始化后恢复模型；每步训练前重建模型对象 |
| `nnx.state(model)` | `scripts/train.py:102`, `scripts/train.py:166`, `scripts/train.py:178` | 抽取模型参数/状态树 | 初始化 TrainState；参数更新后回收新参数；按过滤器取统计参数 |
| `nnx.graphdef(model)` | `scripts/train.py:109` | 抽取模型静态结构 | 将结构与参数分离存储，便于 checkpoint/sharding/JIT |
| `nnx.DiffState(0, filter)` | `scripts/train.py:157` | 指定“对第0个参数(model)里的哪些参数求导” | 只训练 `trainable_filter` 匹配参数，冻结其余参数 |
| `nnx.value_and_grad(...)` | `scripts/train.py:158` | 同时计算 loss 和梯度 | 与 NNX 模型对象配合，支持 filter 化求导 |
| `nnx.update(model, new_params)` | `scripts/train.py:165` | 将更新后的参数写回模型 | 保持模型对象与 `new_params` 同步 |
| `nnx.All(...)` | `scripts/train.py:180` | 组合多个过滤条件（AND） | 只挑出用于 `param_norm` 的参数子集 |
| `nnx.Param` | `scripts/train.py:181` | 过滤出参数节点 | 排除非参数状态，只统计可学习权重 |
| `nnx.Not(...)` | `scripts/train.py:182` | 对过滤条件取反 | 排除 bias/scale/embedding 等不想统计的参数 |

配套但非 `nnx` 命名空间：
- `nnx_utils.state_map(...)`（`scripts/train.py:104`）：按 filter 映射 state（这里把冻结参数转 `bfloat16`）。
- `nnx_utils.PathRegex(...)`（`scripts/train.py:182`）：路径正则过滤器，常和 `nnx.Not` 配合。

### 一步训练里的 NNX 数据流（复习版）

1. `model = nnx.merge(state.model_def, state.params)`
2. `loss, grads = nnx.value_and_grad(...)(model, ...)`
3. `new_params = optax.apply_updates(...)`
4. `nnx.update(model, new_params)`
5. `new_params = nnx.state(model)`

记忆口诀：
`merge -> grad -> update -> state`

## 4. 训练循环的完全流程

`scripts/train.py:194-275`

```python
def main(config: TrainConfig):
    # ... 初始化（下一课讲）...
    
    # 编译训练步
    ptrain_step = jax.jit(... train_step ...)
    
    # 训练循环
    for step in range(start_step, config.num_train_steps):
        # 获取数据
        train_rng = jax.random.fold_in(rng, step)
        batch = next(data_iter)
        
        # 训练一步
        train_state, info = ptrain_step(
            train_rng,
            train_state,
            batch
        )
        
        # 日志聚合（每 log_interval 步）
        if step % config.log_interval == 0:
            stacked_info = common_utils.stack_forest(infos)
            reduced_info = jax.tree.map(jnp.mean, stacked_info)
            print(f"Step {step}: loss={reduced_info['loss']:.4f}")
            wandb.log(reduced_info, step=step)
            infos = []
        
        # 保存检查点（每 save_interval 步）
        if step % config.save_interval == 0:
            save_state(checkpoint_manager, train_state, data_loader, step)
    
    checkpoint_manager.wait_until_finished()
```

## 5. 关键参数与其作用

| 参数 | 意义 | 影响 |
|------|------|------|
| lr（learning rate） | 学习率 | 太大：不稳定；太小：收敛慢 |
| batch_size | 批大小 | 大：内存多但梯度噪音小；小：内存少但噪音大 |
| num_train_steps | 总步数 | 多：可能过拟合；少：可能欠拟合 |
| log_interval | 多少步打印一次 | 影响日志频率和计算 |
| save_interval | 多少步保存一次 | 影响存储空间和恢复粒度 |
| ema_decay | EMA 衰减系数 | 接近 1：历史权重比重大；接近 0：只用最新 |

## 6. 调试技巧

### 6.1 打印 loss 走势

```python
# 在 train_step 里加打印（但小心 JIT）
print(f"Loss: {loss:.4f}")  # ← JIT 会过滤这个！

# 改成：
logging.info(f"Loss: {jax.device_get(loss):.4f}")  # ← 会执行
```

### 6.2 检查梯度是否爆炸/消失

```python
if step % 10 == 0:
    grad_norm = optax.global_norm(grads)
    logging.info(f"Grad norm: {grad_norm:.4f}")
    if grad_norm > 100:
        logging.warning("Gradients might be exploding!")
```

### 6.3 验证参数是否更新

```python
# 保存第一步和第 100 步的参数
if step == 0:
    first_params = jax.device_get(params)
if step == 100:
    later_params = jax.device_get(params)
    diff = jax.tree.map(lambda a, b: (a - b).sum(), first_params, later_params)
    print("Parameter changes:", diff)
```

## 7. 常见问题

### 问题 1：Loss 变成 NaN

**可能原因**：
- Batch normalization 的输入全 0
- 梯度爆炸 -> 浮点溢出
- 权重初始化有问题

**排查**：
```python
# 检查输入
print(f"Obs state: {obs.state.min():.4f} ~ {obs.state.max():.4f}")
print(f"Actions: {actions.min():.4f} ~ {actions.max():.4f}")

# 检查正则化
print(f"After normalize: {norm_obs.state.mean():.4f} ± {norm_obs.state.std():.4f}")
```

### 问题 2：内存溢出

**可能原因**：
- batch_size 太大
- 模型梯度图没被释放
- 检查点太频繁

**改进**：
```bash
--batch-size 32  # 减小
--fsdp-devices 2  # 多卡分片
```

## 8. 代码追踪

1. `scripts/train.py:137`：`train_step` 函数定义
2. `scripts/train.py:85`：`init_train_state` 初始化
3. `scripts/train.py:243`：`jax.jit` 编译
4. `scripts/train.py:255`：训练循环

**下一课预告**：先看 `tutorial/07a_Flax_NNX_Official_Notes.md`（NNX 梯度与过滤器），再看 `tutorial/07b_JAX_Sharding_Official_Guide.md`（JAX 官方 sharding 用法 + OpenPI 对照），然后进入数据加载与检查点章节。
