# 第5.8课：Flow Matching 带代码实现笔记

> 这是一份“看得懂代码、能对上数学”的 Flow Matching 学习笔记。
> 目标不是讲一堆定义，而是把 `x_t`、`t`、`v_t`、`u_t`、`compute_loss()`、`sample_actions()` 串起来。

---

## 0. 适合谁看

如果你已经知道：

- 什么是噪声动作 `noise`
- 什么是目标动作 `actions`
- 为什么 Pi0 里要做 `x_t = t * noise + (1 - t) * actions`

那你就可以直接看这份笔记。

---

## 1. 最短结论

Flow Matching 的核心不是“直接预测动作”，而是学一个**时间依赖的速度场**：

$$
 v_\theta(x_t, t, c)
$$

其中：

- `x_t`：当前处在轨迹中的中间状态
- `t`：当前处在噪声到目标的哪个位置
- `c`：条件信息，比如 observation

在 openpi / Pi0 里：

- `x_t` = 噪声动作和真实动作的插值
- `t` = Flow Matching 时间步
- `c` = `observation`（图像、文本、state）

---

## 2. 数学上到底学什么

在代码里常见的轨迹是：

$$
 x_t = (1-t)a + tz
$$

这里：

- `a` = 真实动作
- `z` = 高斯噪声

对时间求导：

$$
 \frac{dx_t}{dt} = z - a
$$

这就解释了为什么监督目标写成：

```python
u_t = noise - actions
```

它不是拍脑袋定的，而是这条直线轨迹的速度。

---

## 3. 对应到 openpi 代码：训练阶段

文件：`src/openpi/models/pi0.py`

### 3.1 先采样噪声和时间

```python
noise = jax.random.normal(noise_rng, actions.shape)
time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
```

含义：

- `noise.shape == actions.shape`
- `time.shape == batch_shape`
- `time` 的数值在 `(0, 1)` 之间

### 3.2 构造插值状态

```python
time_expanded = time[..., None, None]
x_t = time_expanded * noise + (1 - time_expanded) * actions
u_t = noise - actions
```

这是 Flow Matching 的核心。

### 3.3 为什么要同时输入 `t`

因为同一个 `x_t`，如果没有 `t`，模型不知道：

- 它现在更像噪声还是更像目标
- 当前应该走快一点还是慢一点

所以模型真正学的是：

$$
 v_\theta(x_t, t, c)
$$

而不是单独的 `v_\theta(x_t)`。

---

## 4. `x_t` 怎么进入网络

在 `Pi0` 里，`x_t` 不是直接丢给 Transformer，而是先变成 suffix token。

### 4.1 训练调用链

```python
suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
```

### 4.2 Pi0 分支里，`x_t` 的路径

在 `embed_suffix()` 中：

```python
action_tokens = self.action_in_proj(noisy_actions)
time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
action_time_tokens = self.action_time_mlp_in(action_time_tokens)
action_time_tokens = nnx.swish(action_time_tokens)
action_time_tokens = self.action_time_mlp_out(action_time_tokens)
```

这表示：

1. `x_t` 先投影到 hidden dim
2. `t` 编码成时间向量
3. 时间向量 repeat 到每个动作位置
4. 动作 token 和时间 token 拼接
5. 再过 MLP 融合

最终得到 `suffix_tokens`。

---

## 5. `observation` 在这里扮演什么角色

`observation` 是条件信息 `c`。

在 Pi0 里它会通过：

- 图像 token
- 文本 token
- 连续 state token

进入 prefix / suffix。

所以训练时真正的函数不是：

$$
 v_\theta(x_t, t)
$$

而是：

$$
 v_\theta(x_t, t, observation)
$$

这也是为什么 Flow Matching 在机器人里不是单纯生成模型，而是**条件动作生成模型**。

---

## 6. 为什么要做 one big forward

训练里直接把 prefix 和 suffix 一次性送进 LLM：

```python
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [prefix_tokens, suffix_tokens],
    mask=attn_mask,
    positions=positions,
    adarms_cond=[None, adarms_cond]
)
```

### 原因有两个

1. **suffix 需要看 prefix**
   - 动作预测必须用到图像和文本上下文

2. **训练更高效**
   - 不需要先算 prefix 再算 suffix 两次 forward

---

## 7. `v_t` 从哪里来

LLM 输出的是 hidden states，不是动作本身。

所以还要一层投影：

```python
v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
```

这一步的意义是：

- 只取动作对应的 token
- 把 hidden dim 映射回 `action_dim`

最终：

- `v_t.shape == actions.shape`

这样才能和监督目标 `u_t = noise - actions` 做 MSE。

---

## 8. 推理时怎么用这个速度场

推理在 `sample_actions()`。

初始状态从噪声开始：

```python
noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
```

然后循环迭代：

```python
return x_t + dt * v_t
```

这就是 ODE 积分的离散形式。

你可以把它理解为：

- 训练时学“方向和速度”
- 推理时沿着这个方向一步一步走回动作

---

## 9. 一个最小代码理解图

```text
actions ──────┐
              ├─> x_t = t * noise + (1 - t) * actions ──> embed_suffix ──┐
noise ────────┘                                                         │
                                                                         │
observation ──> embed_prefix ─────────────────────────────────────────────┤
                                                                         │
                                     llm(prefix_tokens, suffix_tokens) ──┘
                                                                         │
                                            suffix_out[:, -H:] ──> action_out_proj ──> v_t
                                                                         │
                                             loss = MSE(v_t, noise - actions)
```

---

## 10. 你真正要记住的数学直觉

Flow Matching 不是在学“一个静态映射”，而是在学“一个随时间变化的流”

- `x_t` = 当前点
- `t` = 当前时刻
- `v_t` = 这一时刻应该往哪里走

没有 `t`，模型就不知道自己在噪声到目标的哪一段。

---

## 11. 结合这份仓库，你可以这样理解

在 openpi 里，Flow Matching 的实现不是独立文件，而是嵌在 Pi0 里：

- `compute_loss()` 负责构造 `x_t` 和监督目标 `u_t`
- `embed_suffix()` 负责把 `x_t` 和 `t` 变成 token
- `PaliGemma.llm()` 负责把 prefix 和 suffix 融合
- `action_out_proj()` 负责把 hidden state 映射回动作速度
- `sample_actions()` 负责把速度场变成实际动作

---

## 12. 推荐你接下来继续看的两个点

如果你已经把这篇看懂了，下一步建议继续看：

1. `embed_suffix()` 里 `time_emb` 为什么要 repeat 到 `action_horizon`
2. `sample_actions()` 里为什么推理时要用 `kv_cache`

这两个点会把你从“知道 Flow Matching”推进到“真正能读懂代码实现”。
