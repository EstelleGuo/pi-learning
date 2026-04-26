# 第5.2课：Pi0 

## 1. 模型总览

Pi0 可以拆成两条主线：

1. 多模态编码与融合
- 视觉：SigLIP 图像编码器
- 语言：Gemma embedder
- 动作：action expert（连续动作 token）

2. Flow Matching 训练与采样
- 训练：学习速度场 `v_t` 拟合目标 `u_t = noise - actions`
- 推理：从噪声 `x_1` 迭代到 `x_0`

---

## 2. VLM 初始化（构造阶段）

对应 `src/openpi/models/pi0.py`。

```python
llm = nnx_bridge.ToNNX(
    _gemma.Module(
        configs=[paligemma_config, action_expert_config],
        embed_dtype=config.dtype,
        adarms=config.pi05,
    )
)
img = nnx_bridge.ToNNX(
    _siglip.Module(
        num_classes=paligemma_config.width,
        variant="So400m/14",
        pool_type="none",
        scan=True,
        dtype_mm=config.dtype,
    )
)
self.PaliGemma = nnx.Dict(llm=llm, img=img)
```

要点：
- `ToNNX` 把 Linen 模块桥接到 NNX 体系。
- `pool_type="none"` 保留图像 token 序列，不做池化。

### 2.1 从 `self.PaliGemma.img` 进入 SigLIP 的调用链

在 `embed_prefix()` 里，真正跑图像编码的是这句：

```python
image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
```

这条链路可以拆成四层理解：

1. `self.PaliGemma.img`
    - 这是前面构造出来的图像分支对象。
    - 它不是工厂函数，而是一个已经实例化好的 `_Module`。

2. `obj(...)` 调用语法
    - Python 里对象后面直接加括号，等价于调用 `obj.__call__(...)`。
    - 所以这里会进入 `siglip.py` 里的 `_Module.__call__()`。

3. `_Module.__call__(image, train=False)`
    - 这是 SigLIP 真正做前向的地方。
    - 里面会做 patch extraction、位置编码、Transformer Encoder、pooling 等。

4. 返回 `image_tokens`
    - 在 `pool_type="none"` 时，SigLIP 保留完整 token 序列，供后续 prefix attention 使用。

你可以把它记成：

```text
img = Module(...)          # 造出模型对象
img(image)                 # 调用对象的 __call__
-> 进入 _Module.__call__   # 真正前向
```

补充：为什么 `self.PaliGemma.img` 是“已经实例化好的 `_Module`”

关键在于构造阶段已经完成了对象创建与包装：

1. `_siglip.Module(...)` 是工厂函数，返回的是 `_Module(...)` 实例。
2. `nnx_bridge.ToNNX(...)` 把这个 Linen 实例包装成 NNX 可管理对象。
3. `img.lazy_init(...)` 用假输入完成参数初始化。
4. `self.PaliGemma = nnx.Dict(llm=llm, img=img)` 把这个对象挂到模型树上。

因此到了 `embed_prefix()`，`self.PaliGemma.img` 已经不是“类定义”或“工厂函数”，而是“可直接调用的模型对象”。
写 `self.PaliGemma.img(x, train=False)` 本质就是调用该对象的 `__call__`。

### 2.2 为什么 `Module(...)` 要写成工厂函数

`src/openpi/models/siglip.py` 里写的是：

```python
def Module(num_classes=None, *, variant=None, **kw):
     return _Module(num_classes, **{**decode_variant(variant), **kw})
```

这里的设计意图是：

- `variant` 负责提供一组标准配置，比如 `So400m/14`
- `num_classes` 单独保留，因为它更像“输出头维度”，经常会按任务修改
- `**kw` 负责额外覆写参数，保留实验灵活性

这种写法的好处是：

- 标准型号写法简洁：`variant="So400m/14"`
- 任务相关参数可以单独控制：`num_classes=paligemma_config.width`
- 额外参数还能继续覆盖：`pool_type="none", scan=True, dtype_mm=config.dtype`

`kw` 对照到你在 `pi0.py` 里的实际调用：

```python
_siglip.Module(
    num_classes=paligemma_config.width,
    variant="So400m/14",
    pool_type="none",
    scan=True,
    dtype_mm=config.dtype,
)
```


- 不属于 `kw`：`num_classes`、`variant`（它们在函数签名里是显式参数）
- 属于 `kw`：`pool_type`、`scan`、`dtype_mm`（它们是“其余关键字参数”）

所以这里说“把用户额外传入的参数拆开”，指的就是把 `kw` 里的这些键值（如 `pool_type`）展开后传给 `_Module(...)`。

补充：`**` **字典展开 / 关键字参数展开**
这句：

```python
_Module(num_classes, **{**decode_variant(variant), **kw})
```

用了两层 `**`，作用分别是：

1. `**decode_variant(variant)`
    - 把字典里的键值对拆开，作为关键字参数传给 `_Module`

2. `**kw`
    - 把用户额外传入的参数也拆开，再合并进同一个参数集合

等价于先做字典合并：

```python
params = decode_variant(variant)
params.update(kw)
return _Module(num_classes, **params)
```

### 2.4 `decode_variant()` 在做什么

`variant="So400m/14"` 会被拆成两部分：

- `So400m`：决定模型主干宽度、深度、MLP 维度、head 数
- `14`：决定 `patch_size=(14, 14)`

也就是说，`variant` 是一个**紧凑规格字符串**，`decode_variant()` 负责把它翻译成真正的参数字典。

---

## 3. prefix embedding（图像 + 文本）

对应 `embed_prefix()`。

```python
def embed_prefix(self, obs: _model.Observation):
    # Embed images
    for name in obs.images:
        image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
        tokens.append(image_tokens)

    # Add language inputs
    if obs.tokenized_prompt is not None:
        tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
        tokens.append(tokenized_inputs)
```

要点：
- 图像和文本都进入 prefix。
- `image_mask`、`tokenized_prompt_mask` 会一起形成 `input_mask`。
- prefix 常设为非自回归块（`ar_mask` 多为 `False`）。

---

## 4. suffix embedding（状态 + 动作 + 时间）

对应 `embed_suffix()`。

```python
# projection layers (pi0 path)
self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
```

```python
# time embedding + fusion
time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
action_time_tokens = self.action_time_mlp_in(action_time_tokens)
action_time_tokens = nnx.swish(action_time_tokens)
action_time_tokens = self.action_time_mlp_out(action_time_tokens)
```

要点：
- `timestep` 经过正余弦编码后注入动作分支。
- `pi05=True` 时，时间条件会走 `adarms_cond` 路径（而不是简单拼接）。

---

## 5. Flow Matching：推理（sample_actions）

核心思想：
- 从 `t=1` 的噪声动作开始
- 通过速度场 `v_t` 逐步更新到 `t=0`

```python
dt = -1.0 / num_steps
noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

# prefix only once -> KV cache
prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
_, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

# iterative suffix update
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [None, suffix_tokens],
    mask=full_attn_mask,
    positions=positions,
    kv_cache=kv_cache,
)
v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
```

要点：
- prefix 不变，缓存 K/V 只算一次。
- suffix 每步重算并更新 `x_t`。

---

## 6. Flow Matching：训练（compute_loss）

训练流程：
1. 采样噪声 `noise`
2. 采样时间 `time ~ Beta(1.5, 1)`
3. 构造中间点 `x_t = t*noise + (1-t)*actions`
4. 构造监督 `u_t = noise - actions`
5. 模型预测 `v_t`
6. 计算 `MSE(v_t, u_t)`

```python
noise = jax.random.normal(noise_rng, actions.shape)
time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
time_expanded = time[..., None, None]
x_t = time_expanded * noise + (1 - time_expanded) * actions
u_t = noise - actions

(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
)
v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
return jnp.mean(jnp.square(v_t - u_t), axis=-1)
```

---

## 7. 你阅读 Pi0 的推荐顺序

1. `src/openpi/models/pi0.py`
- `__init__` -> `embed_prefix` -> `embed_suffix` -> `compute_loss` -> `sample_actions`

2. `src/openpi/models/gemma.py`
- `Module.__call__`、`Block`、`RMSNorm`、`Attention`

3. `src/openpi/models/siglip.py`
- `_Module.__call__`（图像 token 的来源）

4. `src/openpi/models/model.py`
- `Observation`/`Actions` 数据契约

---

## 8. 常见易混点（已校正）

1. `input_mask` vs `ar_mask`
- `input_mask`：token 是否有效（padding/缺失模态）
- `ar_mask`：注意力顺序/分组规则

2. AdaRMS 作用在哪条分支
- 在 Pi0/Pi0.5 双 expert 下，常见是 `adarms_cond=[None, adarms_cond]`
- prefix 分支 `cond=None`（普通 RMSNorm）
- suffix/action 分支 `cond=adarms_cond`（AdaRMS）

3. `*b` 的含义
- `*b` 表示任意个批维，不限于单一 batch 维。

---

## 9. 一句话记忆

Pi0 = prefix（看世界） + suffix（生成动作） + flow matching（学速度场） + KV cache（加速采样）。
