# 第7.5课：Flax 官方文档视角下的 NNX 训练（对照 `train.py`）

## 学习目标
- 用 Flax 官方定义理解 `nnx.value_and_grad(argnums)`
- 理解为什么 `argnums` 会和 `DiffState` 一起使用
- 把官方概念映射到本仓库 `scripts/train.py`

## 1. 官方定义：`nnx.value_and_grad`

根据 Flax 官方 API 文档（NNX transforms）：

- `nnx.value_and_grad` 是 `jax.value_and_grad` 的 object-aware 版本。
- `argnums` 用来指定“对哪些位置参数求导”（默认 `0`）。
- 当参数是 `Module` 等图对象时，可配合 `DiffState` 做“子状态级”求导。

可参考：
- `https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/transforms.html`

## 2. 官方定义：`argnums` 与 `DiffState`

官方文档给出的核心语义是：

1. `argnums=0`：先选函数第 0 个位置参数
2. `argnums=nnx.DiffState(0, filter)`：
   - 先选第 0 个位置参数
   - 再在该参数内部按 `filter` 选可微子状态

这就是“位置筛选 + 状态筛选”的两级控制。

## 3. 对照本仓库 `train.py`

代码：`scripts/train.py:157-158`

```python
diff_state = nnx.DiffState(0, config.trainable_filter)
loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(
    model, train_rng, observation, actions
)
```

对应解释：

- 调用参数顺序是 `(model, train_rng, observation, actions)`
- 第 `0` 个就是 `model`
- `config.trainable_filter` 决定模型内哪些参数可训练

所以这里的语义是：

只对 `model` 里匹配 `trainable_filter` 的参数求梯度。

## 4. 为什么不直接 `argnums=0`

如果只写 `argnums=0`，对模型对象会走默认可微集合（通常是 `nnx.Param`）。

但训练脚本经常需要更细控制：
- 冻结大模型主干
- 只训练 LoRA/Adapter 子模块
- 排除特定路径参数

因此需要 `DiffState(0, filter)` 把“可微集合”显式写出来。

## 5. 为什么它要和后面的 `filter(...)` 对齐

后续更新代码：`scripts/train.py:160`

```python
params = state.params.filter(config.trainable_filter)
```

最佳实践：
- 求导过滤器（`DiffState(..., trainable_filter)`）
- 更新过滤器（`params.filter(trainable_filter)`）

应保持一致。

否则会出现：
- 有梯度但不更新
- 或尝试更新无梯度参数

## 6. Flax 官方 Functional API 与本项目关系

官方 NNX basics 反复强调：跨 JAX 边界时使用 Functional API：
- `nnx.split`
- `nnx.merge`
- `nnx.update`

本仓库在 `train.py` 正是这样做的：

1. 初始化时 `split/merge` 注入预训练参数
2. 每个 step 前 `merge(model_def, params)` 恢复模型
3. 更新后 `nnx.update(model, new_params)` 再 `nnx.state(model)` 回收状态

这也是 NNX 在工程上可控、可检查点化的关键。

## 7. 一眼复习（30 秒）

- `argnums` 决定“第几个函数入参参与求导”
- `DiffState` 决定“该入参内部哪些子状态参与求导”
- `DiffState(0, filter)` = 对第 0 个入参（model）按过滤器求梯度
- 求导过滤器与更新过滤器要一致

## 8. 官方链接（建议收藏）

- Flax NNX Basics：
  - `https://flax.readthedocs.io/en/latest/nnx_basics.html`
- Flax NNX transforms API（含 `value_and_grad`, `grad`, `jit`）：
  - `https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/transforms.html`
- Filters Guide：
  - `https://flax.readthedocs.io/en/latest/guides/filters_guide.html`
