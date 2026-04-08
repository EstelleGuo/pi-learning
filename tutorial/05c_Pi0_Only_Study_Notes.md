# 第5c课：Pi0 专题笔记（中文改写版）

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
