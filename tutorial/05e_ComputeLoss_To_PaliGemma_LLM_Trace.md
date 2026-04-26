# 第5.7课：从 `compute_loss` 进入 `PaliGemma.llm` 的参数构造追踪

## 这节只讲一件事

这份笔记不重复讲 PaliGemma 的整体架构，也不重复讲 Flow Matching 的大原理。
它只做一件事：**从 `Pi0.compute_loss()` 出发，追踪到 `self.PaliGemma.llm(...)` 时，每个输入参数是怎么被拼出来的、shape 是什么、语义是什么。**

对应源码：

- [src/openpi/models/pi0.py](src/openpi/models/pi0.py#L200)
- [src/openpi/models/gemma.py](src/openpi/models/gemma.py)

---

## 1. 从 `compute_loss()` 的入口开始

训练时调用的是：

```python
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
)
```

这行表面上很短，但它背后其实有 4 组输入：

1. `embedded = [prefix_tokens, suffix_tokens]`
2. `mask = attn_mask`
3. `positions = positions`
4. `adarms_cond = [None, adarms_cond]`

下面一项一项追。

---

## 2. `embedded = [prefix_tokens, suffix_tokens]` 是怎么来的

### 2.1 `prefix_tokens`

来源：`self.embed_prefix(observation)`。

`embed_prefix()` 会把观测里的图像、文本转成 prefix token：

- 图像：`self.PaliGemma.img(obs.images[name], train=False)`
- 文本：`self.PaliGemma.llm(obs.tokenized_prompt, method="embed")`

输出的 `prefix_tokens` 形状是：

- `prefix_tokens: (B, S_prefix, D)`

其中：

- `B` = batch size
- `S_prefix` = prefix token 数量
- `D` = hidden size / embedding width

在默认 Pi0 里，prefix 里通常包含：

- 多路图像 token
- 可选的文本 token

### 2.2 `suffix_tokens`

来源：`self.embed_suffix(observation, x_t, time)`。

`suffix_tokens` 是由：

- `observation` 里的 `state`
- `x_t`（噪声动作插值）
- `time`（扩散时间步）

共同构造出来的。

在 Pi0 分支中：

- `state` 会变成一个单独的 state token
- `x_t` 会先过 `action_in_proj`
- `time` 会先过 `posemb_sincos`
- 再把 `action_tokens` 和 `time_tokens` 拼接后进 MLP

因此 suffix 的语义是：

- **前面那 1 个 token：state token（Pi0 才有）**
- **后面 `action_horizon` 个 token：动作去噪 token**

默认下：

- `suffix_tokens: (B, 1 + action_horizon, D)`
- 也就是 `(B, 51, D)`

---

## 3. `mask=attn_mask` 是怎么拼的

这部分是最容易混淆的地方。

### 3.1 先分别得到两类 mask

`embed_prefix()` 返回：

- `prefix_mask: (B, S_prefix)`
- `prefix_ar_mask: (S_prefix,)`

`embed_suffix()` 返回：

- `suffix_mask: (B, S_suffix)`
- `suffix_ar_mask: (S_suffix,)`

这里要区分：

- `input_mask` / `prefix_mask` / `suffix_mask`：哪些 token 有效
- `ar_mask`：token 的自回归/可见性规则

### 3.2 再拼成一个总 mask

```python
input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
attn_mask = make_attn_mask(input_mask, ar_mask)
```

这里的逻辑是：

- `input_mask` 沿 token 维拼接，所以用 `axis=1`
- `ar_mask` 本身是 1D 序列规则，所以用 `axis=0`

### 3.3 `attn_mask` 的最终意义

`make_attn_mask(input_mask, ar_mask)` 生成：

- `attn_mask: (B, T_total, T_total)`

语义是：

- 哪些 token 是有效的
- 哪些 token 可以互相看见
- prefix 和 suffix 在同一次前向里共享注意力上下文

所以这里的 mask 不是普通 padding mask，而是**结构化 attention mask**。

---

## 4. `positions=positions` 是怎么来的

代码：

```python
positions = jnp.cumsum(input_mask, axis=1) - 1
```

这一步的作用是给所有有效 token 分配位置编号。

### 4.1 它的 shape

- `positions: (B, T_total)`

### 4.2 它的逻辑

`input_mask` 里有效 token 为 1，无效 token 为 0。

所以：

- `cumsum(input_mask)` 会随着有效 token 逐步增长
- `-1` 是把位置从 0 开始

这使得 prefix 和 suffix 合并后，仍然能得到一个连续的 token position 序列。

### 4.3 为什么需要 position

`gemma.Module` 里的 attention 使用 RoPE（旋转位置编码），所以每个 token 都要知道自己的 position。

---

## 5. `adarms_cond=[None, adarms_cond]` 是怎么来的

这是双 expert 里最关键的一步。

`gemma.Module.__call__()` 接收的是一个长度和 expert 数量一致的列表：

```python
adarms_cond: Sequence[Float[B, D] | None]
```

在 Pi0 训练时，传的是：

```python
[None, adarms_cond]
```

这表示：

- expert 0（prefix / PaliGemma）不使用 AdaRMS 条件
- expert 1（action expert）使用 `adarms_cond`

### 5.1 `adarms_cond` 本身从哪来

在 `embed_suffix()` 里：

- Pi0.5：`adarms_cond = time_emb`
- Pi0：`adarms_cond = None`

所以在 Pi0 中，最终传到 `llm` 的就是：

- `prefix expert`: `None`
- `suffix expert`: `None`

在 Pi0.5 中，才会是：

- `prefix expert`: `None`
- `suffix expert`: `time MLP 的输出`

### 5.2 为什么要这样传

因为 `gemma.Module` 是按 expert 路由的：

- 每个 expert 会拿到自己的 token 流
- 每个 expert 可以有自己的归一化/调制条件

也就是说，这不是“全局一个 cond”，而是“按 expert 分配 cond”。

---

## 6. 这次 forward 的结果怎么回到 `v_t`

`llm(...)` 返回：

```python
(prefix_out, suffix_out), _
```

然后只取 suffix 的最后 `action_horizon` 个 token：

```python
v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
```

### 6.1 为什么要切掉前面的 token

因为 suffix 前面可能有 `state_token`。

而真正对应动作的是后面的 `action_horizon` 个 token。

### 6.2 输出 shape

- `suffix_out[:, -action_horizon:]`: `(B, action_horizon, D)`
- `action_out_proj(...)`: `(B, action_horizon, action_dim)`

于是 `v_t` 和训练目标 `u_t = noise - actions` 形状一致。

---

## 7. 这条参数链路可以写成一张图

```text
observation, actions, rng
   ↓
noise = normal(...)
time = beta(...)
   ↓
x_t = t * noise + (1 - t) * actions
u_t = noise - actions
   ↓
prefix_tokens = embed_prefix(observation)
suffix_tokens = embed_suffix(observation, x_t, time)
   ↓
input_mask = concat(prefix_mask, suffix_mask)
ar_mask = concat(prefix_ar_mask, suffix_ar_mask)
attn_mask = make_attn_mask(input_mask, ar_mask)
positions = cumsum(input_mask) - 1
   ↓
llm([prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond])
   ↓
suffix_out[:, -action_horizon:]
   ↓
action_out_proj -> v_t
   ↓
MSE(v_t, u_t)
```

---

## 8. 你真正应该记住的点

如果只记 4 句话，记这 4 句：

1. `embedded` 不是原始输入，而是 prefix/suffix 两路 token 序列。
2. `mask` 不是简单 padding mask，而是 prefix+sufix 的结构化注意力掩码。
3. `positions` 是为了 RoPE，保证合并序列仍有正确位置编号。
4. `adarms_cond` 是按 expert 分配的条件输入，不是全局一个向量。

---

## 9. 下一步建议

如果你想继续深挖，下一节最适合单独写的是：

- **`embed_suffix()` 里 `time_emb` 为什么要 repeat 成 `(B, H, D)`**
- **`gemma.Module` 里 `mask` 进入 `Attention` 后如何影响 Q/K/V 计算**

这两块是理解 `compute_loss -> llm` 的最后两个关键台阶。
