# 第5.6课：PaliGemma 由浅入深讲解（从概括到源码细节）

## 0. 学习目标

读完本节，你应该能回答四个问题：

1. `openpi` 里说的 `PaliGemma` 到底由哪些子模块构成。
2. 一条训练样本是如何从 `Observation` 变成 `v_t` 预测的。
3. 为什么 Pi0 训练时要把 prefix 和 suffix 一次性前向（one big forward）。
4. Pi0 与 Pi0.5 在时间条件注入方式上到底差在哪。

---

## 1. 一句话总览

在这个仓库中，`PaliGemma` 不是单一模型文件，而是一个组合体：

- 视觉编码器：`SigLIP ViT`，把图像转成视觉 token。
- 语言/序列主干：`Gemma Transformer`，处理 prefix/suffix token 并做注意力融合。
- 在 Pi0 中，它们被封装在 `self.PaliGemma = nnx.Dict(llm=llm, img=img)`。

关键代码：`src/openpi/models/pi0.py:73`。

---

## 2. 先看入口（你应先读哪几个文件）

推荐阅读顺序（从外到内）：

1. `src/openpi/models/pi0.py`
2. `src/openpi/models/pi0_config.py`
3. `src/openpi/models/model.py`
4. `src/openpi/models/siglip.py`
5. `src/openpi/models/gemma.py`

为什么这么读：

- `pi0.py` 给你完整训练/推理路径。
- `pi0_config.py` 给你默认维度（如 `action_dim=32, action_horizon=50`）。
- `model.py` 定义 `Observation`/`Actions` 这两个核心数据结构。
- `siglip.py` 和 `gemma.py` 才是视觉和Transformer内部实现。

---

## 3. 先建立数据观：输入到底长什么样

`Observation` 结构定义在 `src/openpi/models/model.py:83`：

- `images: dict[str, float[*b, h, w, c]]`
- `image_masks: dict[str, bool[*b]]`
- `state: float[*b, s]`
- `tokenized_prompt: int[*b, l] | None`
- `tokenized_prompt_mask: bool[*b, l] | None`

Pi0 默认规格在 `src/openpi/models/pi0_config.py:25`：

- `action_dim = 32`
- `action_horizon = 50`

因此默认下：

- `actions` 形状常见为 `(B, 50, 32)`。
- `observation.state` 形状常见为 `(B, 32)`。

---

## 4. PaliGemma 在 Pi0 中如何组装

见 `src/openpi/models/pi0.py:67` 附近。

### 4.1 视觉分支

```python
img = nnx_bridge.ToNNX(
		_siglip.Module(
				num_classes=paligemma_config.width,
				variant="So400m/14",
				pool_type="none",
				scan=True,
				dtype_mm=config.dtype,
		)
)
```

重点：`pool_type="none"`，表示保留完整视觉 token 序列，不做全局池化。

### 4.2 语言/序列分支

```python
llm = nnx_bridge.ToNNX(
		_gemma.Module(
				configs=[paligemma_config, action_expert_config],
				embed_dtype=config.dtype,
				adarms=config.pi05,
		)
)
```

这是双 expert 结构：

- expert 0：PaliGemma 原始分支（prefix 主体）。
- expert 1：action expert（suffix 主体）。

命名逻辑见 `src/openpi/models/gemma.py` 的 `_name`。

### 4.3 为什么这里要用 `nnx_bridge.ToNNX`

`_gemma.Module(...)` 和 `_siglip.Module(...)` 本身都是 Linen 风格模块，但 `Pi0` 的主体已经切到 NNX 了。

`nnx_bridge.ToNNX(...)` 的作用是：

- 把 Linen 模块包装成 NNX 可管理的对象
- 让它能像 `nnx.Module` 一样挂到 `nnx.Dict` 里
- 继续复用原本的 Linen 实现，而不用立刻重写整套视觉/语言主干

你可以把它理解成“桥接器”：

- 左边接 Linen 模块
- 右边接 NNX 模块树

这也是为什么 `Pi0.__init__` 里能写：

```python
self.PaliGemma = nnx.Dict(llm=llm, img=img)
```

而 `llm` / `img` 本身却还是旧的 Linen 实现。

---

## 5. 训练前向主线（从概括到具体）

主线在 `src/openpi/models/pi0.py:200` 的 `compute_loss`。

### 5.1 概括版

1. 采样噪声和时间：得到 `x_t` 与监督目标 `u_t`。
2. `embed_prefix(observation)` 得到图像+文本 token。
3. `embed_suffix(observation, x_t, time)` 得到动作相关 token。
4. 拼接 mask 和位置，调用一次 LLM。
5. 从 `suffix_out` 投影得到 `v_t`，和 `u_t` 做 MSE。

### 5.2 具体版（关键几行）

```python
prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
attn_mask = make_attn_mask(input_mask, ar_mask)
positions = jnp.cumsum(input_mask, axis=1) - 1
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
		[prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
)
v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
```

对应文件：`src/openpi/models/pi0.py:224`。

---

## 6. Prefix 和 Suffix 分别在做什么

## 6.1 Prefix（`embed_prefix`）

文件：`src/openpi/models/pi0.py:111`。

做三件事：

1. 对每路图像调用 `self.PaliGemma.img`，得到视觉 token。
2. 如果有文本 prompt，则 `llm(..., method="embed")` 得到文本 token。
3. 生成 `input_mask` 与 `ar_mask`，标出有效 token 与注意力规则。

输出：

- `prefix_tokens: (B, S_prefix, D)`
- `prefix_mask: (B, S_prefix)`
- `prefix_ar_mask: (S_prefix,)`

## 6.2 Suffix（`embed_suffix`）

文件：`src/openpi/models/pi0.py:151`。

共同部分：

- `noisy_actions -> action_in_proj -> action_tokens`。
- `time -> posemb_sincos -> time_emb`。

分支差异：

- Pi0 (`pi05=False`)：
	- 使用 `obs.state` 生成一个 `state_token`。
	- 将 `time_emb` repeat 到 horizon，并与 action token 拼接后进 MLP。
	- `adarms_cond=None`。
- Pi0.5 (`pi05=True`)：
	- 不加连续 state token（状态通常在离散文本里）。
	- `time_emb` 经过 time MLP 后作为 `adarms_cond` 注入 AdaRMS。

---

## 7. Gemma 主干内部到底发生了什么

核心文件：`src/openpi/models/gemma.py`。

## 7.1 `Module.__call__` 的关键输入

- `embedded`: 每个 expert 的 token（可为 `None`）。
- `positions`: RoPE 位置。
- `mask`: 注意力 mask。
- `adarms_cond`: 每个 expert 的条件向量。
- `kv_cache`: 推理时缓存 K/V。

它会把 `mask` 变为 `(B, 1, T, S)` 再喂给每层 block。

## 7.2 `Block` 里两段核心计算

每层都是：

1. 预归一化 + Attention + 残差
2. 预归一化 + FFN + 残差

如果用了 AdaRMS，归一化层会输出 `gate`，残差时走 `_gated_residual`。

## 7.3 Attention 细节

`Attention.__call__` 中会：

1. 各 expert 先各自做 Q/K/V 投影。
2. 在 token 维拼接成一个总序列做注意力。
3. 可选接 `kv_cache`（推理追加历史 K/V）。
4. 结果再按 expert 原长度切回去。

这就是“既共享注意力上下文，又保留 expert 参数分工”的关键。

## 7.4 RMSNorm 与 AdaRMS

`RMSNorm.__call__(x, cond)`：

- `cond is None`：普通 RMSNorm。
- `cond is not None`：自适应调制（scale/shift/gate）。

在 Pi0/Pi0.5 里常见传法是 `adarms_cond=[None, cond]`：

- prefix expert 不做时间调制。
- action expert 用时间调制。

## 7.5 `nn.Dense` 和 `nnx.Linear` 的关系

它们的数学形式几乎一样，都是：

$$
y = xW + b
$$

区别主要在于它们属于不同的模块体系：

- `nn.Dense`：`flax.linen` 风格，常见于 `siglip.py` 和 `gemma.py`
- `nnx.Linear`：`flax.nnx` 风格，常见于 `pi0.py`

在这个仓库里可以这样理解：

- `siglip.py` 还是 Linen 老体系，所以用 `nn.Dense`
- `pi0.py` 已经切到 NNX，所以动作头、状态投影、时间 MLP 用 `nnx.Linear`

这不是“谁更高级”，而是“谁属于哪个模块系统”。

---

## 8. 为什么要 one big forward（prefix + suffix 一次前向）

两个核心理由：

1. 信息流完整。
	- suffix 动作 token 需要看 prefix 的视觉/语言上下文。
2. 计算更直接。
	- 用统一 `attn_mask` 在一次前向中保证可见性规则。

如果拆成多次，工程上会更复杂，且容易引入“看不到上下文”的逻辑错误。

---

## 9. 推理时为什么还要 KV Cache

见 `src/openpi/models/pi0.py:269`。

推理 ODE 迭代中，prefix 不变、suffix 在变：

1. 先用 prefix 跑一次得到 `kv_cache`。
2. 每步只喂 suffix token，mask 允许它看 prefix+suffix。
3. 更新 `x_t = x_t + dt * v_t`。

这样能显著减少重复计算。

---

## 10. 一次“形状跟踪”练习（默认配置）

假设：

- `B=2`
- `action_horizon=50`
- `action_dim=32`
- `D=action_expert.width`（例如 1024）

则在 Pi0 训练时常见形状：

1. `actions`: `(2, 50, 32)`
2. `noise`: `(2, 50, 32)`
3. `x_t`: `(2, 50, 32)`
4. `action_tokens = action_in_proj(x_t)`: `(2, 50, D)`
5. `state_token = state_proj(state)[:, None, :]`: `(2, 1, D)`
6. `suffix_tokens`: `(2, 51, D)`
7. `suffix_out[:, -50:]`: `(2, 50, D)`
8. `v_t = action_out_proj(...)`: `(2, 50, 32)`

---

## 11. 初学者最容易踩的坑

1. 把 `input_mask` 和 `ar_mask` 混为一谈。
`input_mask` 管有效 token，`ar_mask` 管因果结构。

2. 误以为 Pi0.5 不用时间。
Pi0.5 用 `adarms_cond` 注入时间，不是不用时间。

3. 误解 suffix 输出切片。
`suffix_out[:, -action_horizon:]` 是只取动作位置，不是随便截断。

4. 忽略 `pool_type="none"` 的意义。
它决定视觉是 token 序列输入，而不是一个 pooled 向量。

---

## 12. 最小可验证阅读任务（建议按顺序做）

1. 在 `src/openpi/models/pi0.py` 里打印：
`prefix_tokens.shape, suffix_tokens.shape, attn_mask.shape`。
2. 在 `src/openpi/models/gemma.py` 的 `Attention.__call__` 里打印：
`q.shape, k.shape, v.shape, attn_mask.shape`。
3. 在 `sample_actions` 中观察有无 `kv_cache` 时的运行时差异。

完成这 3 步后，你对 PaliGemma 在 openpi 的落地会有“可运行”的理解，而不是只停留在概念层。

---

## 13. 小结

本仓库里的 PaliGemma 本质是：

- 用 SigLIP 提供多视角视觉 token。
- 用 Gemma 双 expert 主干融合 prefix/suffix。
- 用 Flow Matching 训练目标学习动作速度场。
- 用 KV cache 提升推理阶段的 ODE 迭代效率。

抓住这四点，你后续读训练脚本、做单样本调试、改模型结构都会更顺。
