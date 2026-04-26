# 第5.1课：Pi0 模型架构完全解析 — 从多模态融合到 Attention 细节

## 学习目标
- 理解 Pi0 如何融合视觉、语言和动作
- 掌握 Multi-Head Attention 的运作细节（含 GQA）
- 理解 RoPE、KV Cache、attn_mask 的用法
- 学会从代码追踪整个前向流程

## 1. Pi0 整体架构（五层理解）

Pi0 是一个**多模态扩散策略模型**，结构可分为五层：

```
┌─────────────────────────────────────────────────────┐
│ 层5：推理决策层                                      │
│ ① 扩散去噪       ②  KV Cache 推理         ③ action        │
└─────────────────────────────────────────────────────┘
         ↑
┌─────────────────────────────────────────────────────┐
│ 层4：Transformer 引擎（PaliGemma = 18 层 Gemma）    │
│ - Attention + FeedForward × 18                      │
│ - Trainable Filter（可训练那部分）                 │
└─────────────────────────────────────────────────────┘
         ↑
┌─────────────────────────────────────────────────────┐
│ 层3：Token 融合                                      │
│ Prefix（图像+文本）≈ S_prefix（图像特征维度）     │
│ Suffix（noisy action + time）≈ S_suffix           │
│ Attn Mask 控制哪些 token 能相互看见               │
└─────────────────────────────────────────────────────┘
         ↑
┌─────────────────────────────────────────────────────┐
│ 层2：编码器                                          │
│ 图像编码：SigLip ViT (224×224 → patch tokens)      │
│ 文本编码（可选）：SentencePiece tokenizer          │
│ 动作编码：Linear projection                        │
└─────────────────────────────────────────────────────┘
         ↑
┌─────────────────────────────────────────────────────┐
│ 层1：输入                                            │
│ 观测：{images: [...], state: [...]}                │
│ 动作：(B, H, D) noisy actions + timestep           │
└─────────────────────────────────────────────────────┘
```

关键数据流 `scripts/train.py:182-213`（`compute_loss` 函数）：

```python
# 输入
observation = Observation(images, image_masks, token_prompt, state)
noisy_actions = time_expanded * noise + (1 - time_expanded) * actions

# 前缀：图像+文本编码
prefix_tokens, prefix_mask, prefix_ar_mask = embed_prefix(observation)

# 后缀：action+time 编码
suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = embed_suffix(
    observation, noisy_actions, time
)

# 组合和掩码
attn_mask = make_attn_mask(input_mask, ar_mask)
positions = jnp.cumsum(input_mask, axis=1) - 1

# Transformer 前向
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [prefix_tokens, suffix_tokens],
    mask=attn_mask,
    positions=positions,
    adarms_cond=[None, adarms_cond]
)

# 输出动作预测
v_t = action_out_proj(suffix_out[:, -action_horizon:])
loss = mean_square_error(v_t - u_t)  # u_t = noise - actions
```

## 1.1 Pi0 每个模块逐一对应（按 `pi0.py`）

下面这张表把 `Pi0` 里每个关键模块都对到代码，建议你直接对照
`src/openpi/models/pi0.py` 从上到下读。

| 模块 | 代码位置 | 主要职责 | 典型输入 | 典型输出 |
|------|----------|----------|----------|----------|
| `make_attn_mask` | `src/openpi/models/pi0.py:17` | 由 `input_mask + ar_mask` 生成注意力可见矩阵 | `input_mask: (B, T)` | `attn_mask: (B, T, T)` |
| `posemb_sincos` | `src/openpi/models/pi0.py:45` | 把扩散时间步 `t` 编码成正余弦向量 | `pos: (B,)` | `time_emb: (B, D)` |
| `Pi0.__init__` | `src/openpi/models/pi0.py:67` | 组装图像编码器、LLM、动作投影层与时间 MLP | `config, rngs` | 完整模型对象 |
| `embed_prefix` | `src/openpi/models/pi0.py:107` | 编码前缀（图像 token + 文本 token） | `obs` | `prefix_tokens/mask/ar_mask` |
| `embed_suffix` | `src/openpi/models/pi0.py:143` | 编码后缀（状态 token + noisy action + time） | `obs, noisy_actions, t` | `suffix_tokens/mask/ar_mask, adarms_cond` |
| `compute_loss` | `src/openpi/models/pi0.py:200` | 训练前向：加噪、拼接 prefix/suffix、算 MSE 损失 | `observation, actions` | `loss: (*B, action_horizon)` |
| `sample_actions` | `src/openpi/models/pi0.py:230` | 推理采样：先建 KV cache，再 while_loop 去噪 | `observation, num_steps` | `pred_actions: (B, H, D)` |

### A. 构造阶段（`__init__`）模块细分

`Pi0.__init__` 里真正完成的是“多分支编码 + 统一 Transformer 主干 + 动作头”：

1. `self.PaliGemma.img`
作用：把每路图像变成 patch token 序列。
代码：`_siglip.Module(..., pool_type="none")`

2. `self.PaliGemma.llm`
作用：Transformer 主干（prefix/suffix 统一注意力计算）。
代码：`_gemma.Module(configs=[paligemma_config, action_expert_config], ...)`

3. `self.action_in_proj`
作用：把动作维度 `action_dim` 投影到 LLM hidden size。

4. 时间条件分支（按 `pi05` 分叉）
`pi05=True`：`time_mlp_in/out` 产生 `adarms_cond`，给 AdaRMS 调制。
`pi05=False`：`state_proj + action_time_mlp_in/out` 直接把 action+time 融入 token。

5. `self.action_out_proj`
作用：把 suffix hidden states 投影回动作空间，得到 `v_t`。

### A.1 `img` 调用链（从构造到前向）

1. 在 `Pi0.__init__` 构造视觉分支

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

- 代码位置：`src/openpi/models/pi0.py:82`
- 作用：先创建一个 Linen 风格的 SigLIP 模块，再用 `ToNNX` 桥接成 NNX 可管理模块。

2. `siglip.Module(...)` 本身做什么

- 代码位置：`src/openpi/models/siglip.py:291`
- `Module` 是工厂函数，负责把 `variant`（如 `So400m/14`）解析成具体网络配置（width/depth/patch_size 等），然后返回真正执行前向的 `_Module` 实例。

3. 为什么要 `img.lazy_init(fake_image, ...)`

```python
img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
```

- 代码位置：`src/openpi/models/pi0.py:91`
- `fake_obs` 来源：`src/openpi/models/model.py:253`
- 目的：在没有真实 batch 的构造阶段，用“形状正确”的假图像提前触发参数创建。
- 原因：Linen 模块通常在首次调用时按输入 shape 建参数；提前 init 可以更早暴露 shape/config 问题，并让后续参数树管理更稳定。

4. 真正前向时如何调用

- 代码位置：`src/openpi/models/pi0.py:119`

```python
image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
```

- 调用链：
    `Pi0.embed_prefix`
    -> `self.PaliGemma.img(...)`
    -> `ToNNX` 包装后的 SigLIP Linen 模块
    -> `siglip._Module.__call__`（`src/openpi/models/siglip.py:214`）
    -> patch embedding + posemb + Transformer Encoder
    -> 输出 `image_tokens`。

5. `pool_type="none"` 的意义

- 代码位置：`src/openpi/models/siglip.py:267`
- 含义：不做 GAP/CLS 池化，保留整段视觉 token 序列；这正是 Pi0 在 prefix 里需要的输入形式。

6. 一句话总结

- `Module`：把配置字符串解析为可执行视觉网络。
- `ToNNX`：把 Linen 子模块桥接进 NNX 模型树。
- `lazy_init(fake_obs)`：在构造期用假输入把参数与形状先“长出来”。
- `embed_prefix`：在训练/推理时用真实图像跑同一条视觉前向，拿到 `image_tokens`。

### A.2 `llm` 调用链（从构造到训练/推理）

这部分对应 `self.PaliGemma.llm`，建议和上面的 `img` 调用链对照看。

1. 在 `Pi0.__init__` 构造 LLM 分支

```python
llm = nnx_bridge.ToNNX(
    _gemma.Module(
        configs=[paligemma_config, action_expert_config],
        embed_dtype=config.dtype,
        adarms=config.pi05,
    )
)
llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
```

- 代码位置：`src/openpi/models/pi0.py:74-81`
- 作用：创建双专家 Gemma（expert0: PaliGemma，expert1: action expert），并通过 `method="init"` 触发自定义初始化。

2. `gemma.Module.init(use_adarms)` 做了什么

- 代码位置：`src/openpi/models/gemma.py:402`
- 它先跑一次 `embed()`，再跑一次 `__call__()`，用最小假输入把参数树完整建出来。
- `use_adarms=[False, True]` 表示：只给 action expert 初始化 AdaRMS 条件分支。

3. 文本 embedding 路径（prefix 内）

```python
tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
```

- 代码位置：`src/openpi/models/pi0.py:133`
- 调用链：`Pi0.embed_prefix` -> `gemma.Module.embed` -> `Embedder.encode`。
- 作用：把离散 token id 映射成连续向量。

4. 训练时主前向路径（prefix+suffix 一次算完）

```python
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [prefix_tokens, suffix_tokens],
    mask=attn_mask,
    positions=positions,
    adarms_cond=[None, adarms_cond],
)
```

- 代码位置：`src/openpi/models/pi0.py:219`
- 调用链：`Pi0.compute_loss` -> `gemma.Module.__call__` -> `layers(nn.scan of Block)` -> `Attention/FeedForward` -> `final_norms`。
- 其中 `mask` 在 `gemma.Module.__call__` 内会扩成 `(B, 1, T, S)`，与注意力 logits 对齐。
- `adarms_cond=[None, adarms_cond]` 的含义：
    - expert0（prefix）拿到 `None`，走普通 RMSNorm。
    - expert1（suffix/action）拿到时间条件，走 AdaRMS。

5. 推理时 `kv_cache` 路径（两段式）

第一段：先只跑 prefix，生成缓存。

```python
_, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
```

第二段：循环中只跑 suffix，并传入缓存。

```python
(prefix_out, suffix_out), _ = self.PaliGemma.llm(
    [None, suffix_tokens],
    mask=full_attn_mask,
    positions=positions,
    kv_cache=kv_cache,
    adarms_cond=[None, adarms_cond],
)
```

- 代码位置：`src/openpi/models/pi0.py:248-249` 与 `src/openpi/models/pi0.py:274-281`
- 含义：prefix 不变，所以 K/V 不必重复计算；每步只新增 suffix 的计算。

6. 一句话总结

- `llm.embed(...)` 负责“离散 token -> 向量”。
- `llm.__call__(...)` 负责“带 mask/position/adarms_cond 的 Transformer 主前向”。
- `llm(..., kv_cache=...)` 负责“推理阶段缓存复用，加速 suffix 迭代”。

### B. 前缀模块（`embed_prefix`）到底做了什么

`embed_prefix` 是“环境条件编码器”：

1. 图像分支
对 `obs.images` 中每个相机调用 `self.PaliGemma.img`，得到 `image_tokens`。
`obs.image_masks[name]` 会被 repeat 到 token 维，形成该相机 token 的有效位掩码。

2. 文本分支（可选）
如果 `obs.tokenized_prompt` 存在，走 `self.PaliGemma.llm(..., method="embed")` 得到 token embedding。

3. 拼接逻辑
把所有图像 token 与文本 token 在序列维拼接，得到 `prefix_tokens`。
`ar_mask` 对 prefix 全是 `False`，表示 prefix 内是“全可见块”。

### C. 后缀模块（`embed_suffix`）到底做了什么

`embed_suffix` 是“动作去噪条件编码器”：

1. 动作 token
`action_tokens = action_in_proj(noisy_actions)`，把 `(B, H, action_dim)` 变成 `(B, H, hidden)`。

2. 时间编码
`time_emb = posemb_sincos(timestep, ...)`，时间敏感范围由 `min_period/max_period` 控制。

3. `pi05` 分支
`pi05=True`：时间向量过 MLP 后作为 `adarms_cond`，不直接拼接到 action token。
`pi05=False`：时间向量扩展到 horizon 后与 action token 拼接，再过 `action_time_mlp_*`。

4. 状态 token（仅 `pi05=False`）
`state_proj(obs.state)[:, None, :]` 作为单个状态 token 放在 suffix 前面。

5. 后缀因果结构
`ar_mask` 形如 `[True] + [False]*(H-1)`，约束动作 token 之间的可见性顺序。

### D. 训练路径 vs 推理路径（模块调用顺序）

训练 `compute_loss`：
`preprocess_observation -> embed_prefix -> embed_suffix -> make_attn_mask -> llm(prefix+suffix) -> action_out_proj -> MSE`

推理 `sample_actions`：
`preprocess_observation -> embed_prefix(一次, 建 prefix KV cache) -> while_loop[embed_suffix -> 组 full_attn_mask -> llm(带 kv_cache) -> action_out_proj -> x_t 更新]`

核心区别：
- 训练是“一次大前向”（prefix+suffix 同时算）。
- 推理是“前缀缓存 + 后缀迭代去噪”。

## 1.2 `model.py`、`pi0.py`、`pi0_fast.py` 的关系图

这一节回答你最关心的问题：`models/` 文件夹里到底谁依赖谁、谁是抽象、谁是实现。

### A. 先看抽象层（`model.py`）

`src/openpi/models/model.py` 定义了统一接口：

- `BaseModelConfig`（抽象配置）
必须实现：
`model_type`、`create()`、`inputs_spec()`。

- `BaseModel`（抽象模型）
必须实现：
`compute_loss()`、`sample_actions()`。

含义是：
任何具体模型（不管是 Pi0 还是 Pi0FAST）都要遵守同一训练/推理契约。

### B. 再看 Pi0 线（扩散动作模型）

1. `src/openpi/models/pi0_config.py`
`Pi0Config(BaseModelConfig)`：实现 `create()`，返回 `Pi0`。

2. `src/openpi/models/pi0.py`
`Pi0(BaseModel)`：实现 `compute_loss()`（flow matching 损失）和 `sample_actions()`（迭代去噪）。

3. `src/openpi/models/gemma.py` + `src/openpi/models/siglip.py`
分别是 Pi0 里用到的 LLM 主干和视觉编码器。

### C. 再看 Pi0FAST 线（自回归 token 模型）

1. `src/openpi/models/pi0_fast.py`
同一文件里同时定义：
`Pi0FASTConfig(BaseModelConfig)` 与 `Pi0FAST(BaseModel)`。

2. `Pi0FAST.compute_loss()`
不是扩散 MSE，而是 token 级交叉熵（next-token prediction）。

3. `Pi0FAST.sample_actions()`
不是 ODE 去噪，而是带 KV cache 的自回归 token 解码，再还原动作。

### D. 文本版继承/抽象关系

```text
BaseModelConfig (abstract)              BaseModel (abstract)
          ^                                         ^
          |                                         |
      Pi0Config ------------------------------->   Pi0
          | create()                                | compute_loss/sample_actions
          |
      ModelType.PI0 / PI05

Pi0FASTConfig ----------------------------->   Pi0FAST
    (also in pi0_fast.py)                        (also in pi0_fast.py)
          | create()                                | compute_loss/sample_actions
          |
      ModelType.PI0_FAST
```

## 1.3 从训练入口看“抽象如何落地”

按你前面学过的顺序，用这条链路读最清楚：

1. 入口脚本
`scripts/train.py` 调用 `main(_config.cli())`。

2. 配置层
`src/openpi/training/config.py` 里 `TrainConfig.model` 是 `BaseModelConfig`。
具体运行哪个模型，取决于你传入的是 `Pi0Config` 还是 `Pi0FASTConfig`。

3. 数据加载
`src/openpi/training/data_loader.py` 读取样本并交给 transforms。

4. transforms
`ModelTransformFactory`（`src/openpi/training/config.py`）按 `model_type` 分流：
- `PI0/PI05`：`TokenizePrompt + PadStatesAndActions`
- `PI0_FAST`：`TokenizeFASTInputs + ExtractFASTActions`

5. 模型实例化
训练时调用 `config.model.create(rng)`：
- `Pi0Config.create()` -> `Pi0`
- `Pi0FASTConfig.create()` -> `Pi0FAST`

这就是“抽象接口 + 具体实现”在运行时的完整闭环。

## 1.4 如何系统阅读 `models/` 的继承与抽象关系

建议用下面 6 步，不容易迷路：

1. 先找抽象基类
读 `src/openpi/models/model.py`，只抓三件事：
`Observation/Actions` 数据契约、`BaseModelConfig` 契约、`BaseModel` 契约。

2. 再看配置类
读 `src/openpi/models/pi0_config.py` 与 `src/openpi/models/pi0_fast.py` 的 `*Config`。
重点看 `model_type`、`create()`、`inputs_spec()`。

3. 再看具体模型类
读 `Pi0` 或 `Pi0FAST`，只盯两个核心函数：
`compute_loss()` 与 `sample_actions()`。

4. 然后看子模块依赖
看到 `PaliGemma.llm` 就跳到 `gemma.py/gemma_fast.py`。
看到视觉编码就跳 `siglip.py`。

5. 回到训练脚本验证调用链
在 `scripts/train.py` 里确认：
`config.model.create -> train_step -> model.compute_loss`。

6. 最后做“对照笔记”
每个模型记四行：
输入格式、loss 形式、sample 机制、与 transforms 的耦合点。

## 1.5 Pi0 与 Pi0FAST 的一眼对比

| 维度 | Pi0 (`pi0.py`) | Pi0FAST (`pi0_fast.py`) |
|------|----------------|-------------------------|
| 抽象基类 | `BaseModel` | `BaseModel` |
| 配置类位置 | `pi0_config.py` | `pi0_fast.py` |
| 训练目标 | 扩散/flow matching MSE | 自回归 token CE |
| 推理机制 | while_loop 迭代去噪 | KV cache 自回归解码 |
| token 相关输入 | 可选 `tokenized_prompt` | 必需 `tokenized_prompt/token_ar_mask/token_loss_mask` |
| `model_type` | `PI0` 或 `PI05` | `PI0_FAST` |

如果你按“先抽象、再配置、再实现、再依赖、再入口验证”读，`models/` 的继承与抽象关系会非常清晰。

## 2. 核心编码器详解

### 2.1 图像编码：SigLip ViT

`src/openpi/models/siglip.py` 中 `Encoder` 层：

```python
# 图像处理流程
img = SigLip(variant="So400m/14", pool_type="none")

# 内部工作（Simplified）
image_tokens, _ = img(rgb_image, train=False)  # (B, num_patches, embed_dim)
```

**为什么用 SigLip 而不是普通 ViT**：
- SigLip = Sigmoid Loss ViT（更好的自对齐）
- 多模态预训练：既理解图像，也能理解（相关脚本中进行 align with language
- `pool_type="none"`：保留所有 patch tokens，不做全局平均（因为需要空间位置信息）

### 2.2 文本编码：SentencePiece tokenizer

`src/openpi/models/gemma.py` 中 `Embedder` 层：

```python
class Embedder(nn.Module):
    vocab_size: int
    embed_dim: int
    
    def setup(self):
        self.input_embedding_table = param(
            "input_embedding",
            init_fn=...,
            shape=(vocab_size, embed_dim)
        )
    
    def encode(self, token_ids):
        # token_ids: (B, L) → embeddings: (B, L, embed_dim)
        x = self.input_embedding_table[token_ids]
        x *= jnp.sqrt(embed_dim)  # 缩放以使梯度更稳定
        return x
```

### 2.3 动作编码：时间 MLP

`src/openpi/models/pi0.py:160-178`：

```python
# Pi0.5（带 AdaRMS）
action_tokens = action_in_proj(noisy_actions)  # Linear projection
time_emb = posemb_sincos(timestep, ...)  # Sine-cosine embedding
time_emb = time_mlp_in(time_emb)
time_emb = swish(time_emb)
time_emb = time_mlp_out(time_emb)
# → time_emb 被用于 AdaRMS 的条件

# Pi0（不带 AdaRMS）
action_time_tokens = concat([action_tokens, time_tokens], axis=-1)
action_time_tokens = action_time_mlp_in(action_time_tokens)
action_time_tokens = swish(action_time_tokens)
action_time_tokens = action_time_mlp_out(action_time_tokens)
```

## 3. Attention 核心机制 — 深入、细致

### 3.1 标准 Multi-Head Attention（MHA）步骤

`src/openpi/models/gemma.py:158-245`（Attention 类）：

| 步骤 | 公式 | 代码对应 |
|------|------|---------|
| 1. Q, K, V 投影 | $Q = XW_Q$, $K = XW_K$, $V = XW_V$ | `qkv_einsum(...)` |
| 2. RoPE 编码 | 在每个 head 的 2D 子空间加旋转位置编码 | `_apply_rope(q, positions)` |
| 3. 计算相似度 | $\text{logits} = \frac{QK^T}{\sqrt{d_k}}$ | `einsum("BTKGH,BSKH->BKGTS", q, k)` |
| 4. 应用掩码 | 不该看的位置设为 $-\infty$ | `where(attn_mask, logits, big_neg)` |
| 5. Softmax | $P = \text{softmax}(\text{logits}, \text{axis=-1})$ | `jax.nn.softmax(masked_logits)` |
| 6. 加权和 | $\text{out} = PV$ | `einsum("BKGTS,BSKH->BTKGH", probs, v)` |
| 7. 拼接头 | 把多个 head 拼回来 | `rearrange(encoded, "B T K G H -> B T (K G) H")` |

### 3.2 Grouped Query Attention（GQA）— 效率优化

**问题**：标准 MHA 里，Q、K、V 数量都是 `num_heads`，特别是 KV cache 在推理时会很大。

**解决方案**：GQA 让多个 Query Head 共享一个 KV Head。

`src/openpi/models/gemma.py:42-60`（Config）：

```python
# 现代模型配置
Config(
    num_heads=8,        # 8 个 query 头
    num_kv_heads=1,     # 只有 1 个 K/V 头（共享给 8 个 query）
    head_dim=256,
    ...
)
```

code 实现细节 `src/openpi/models/gemma.py:172-183`：

```python
if config.num_kv_heads == config.num_heads:
    # 标准 MHA：所有头独立
    qkv = qkv_einsum("BSD,3KDH->3BSKH", x)  # 3BSKH
else:
    # GQA：K/V 头少于 Q 头
    q = q_einsum("BTD,NDH->BTNH", x)      # BTNH（N=query_heads）
    k, v = kv_einsum("BSD,2KDH->2BSKH", x) # 2BSKH（K=kv_heads < N）
```

接下来的计算需要"复制 KV 头"来匹配 Q 头数：`src/openpi/models/gemma.py:201-205`：

```python
q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=num_kv_heads)
#                           ^^^^^ 把 num_heads 分成 (num_kv_heads, groups_per_kv_head)
# 例如 8 个 query 头 + 1 个 KV 头 → (1, 8) 的结构

logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k)
#                     ^^^^ K=1 广播到所有 groups
```

**节省内存对比**：
- 标准 MHA：KV cache = $(B \times T \times N \times H)$
- GQA：KV cache = $(B \times T \times K \times H)$ 其中 $K \ll N$
- 例如 8 query + 1 KV：节省 **8 倍空间** 和 **8 倍计算**

### 3.3 RoPE — 旋转位置编码

传统位置编码加法会破坏相对位置关系。RoPE 通过**旋转 query/key 向量**来编码位置。

在 `src/openpi/models/gemma.py:201-208`中：

```python
q = _apply_rope(q, positions=positions)
k = _apply_rope(k, positions=positions)
```

`_apply_rope` 的核心思想（数学）：

对于 2D 子空间 $(q_{2i}, q_{2i+1})$，旋转 $\theta_m$ 角度：

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = 
\begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}
$$

其中 $m$ 是位置，$\theta = 10000^{-2i/d}$ 是词频项。

**为什么 RoPE 这么好**：
- 相对位置不变性：$Q_mK_n$ 只依赖于 $m-n$（相对距离）
- 自然支持外推：可以处理比训练数据更长的序列
- 旋转不改变向量范数（数值稳定）

### 3.4 KV Cache 与自回归推理

在推理时，我们逐步生成 token，每次只需要计算**新 query 与所有历史 K/V** 的 attention。

`src/openpi/models/gemma.py:213-216`：

```python
if kv_cache is not None:
    cache_k, cache_v = kv_cache
    k = jnp.concatenate([cache_k, k], axis=1)  # (B, T_cache + T_new, K, H)
    v = jnp.concatenate([cache_v, v], axis=1)
```

**流程**（`scripts/pi0.py:244-290` sample_actions）：

1. 前缀推理：一次性处理所有输入（图像+文本），生成 KV cache
2. 后缀推理循环：
   - 生成一个新 action token
   - 计算它与 (prefix_cache + 前几步 suffix 的 KV) 的 attention
   - 追加到 KV cache
   - 继续到下一个 action token

**内存节省**：
- 不带 cache：每步 $O(T^2)$ 计算（T = 总长度）
- 带 cache：每步 $O(T)$ 计算（T 已缓存）
- 推理加速：**10 倍以上**

### 3.5 Attention Mask — 灵活的可见性控制

`src/openpi/models/pi0.py:17-50`（make_attn_mask）：

Attention mask 决定了哪些 query token 能看哪些 key token。形状 `(B, 1, T_q, T_k)`（T_q=query 长度，T_k=key 长度）。

**模式示例**（多种 prefix-suffix 交互）：

```python
# 假设：
# - prefix 有 10 个 token（图像+文本）
# - suffix 有 5 个 token（action + time）

# input_mask: (B, 15)
#   [1, 1, ..., 1, 1, 1, 1, 1]  前 10 个有效，后 5 个有效
# ar_mask: (15,)
#   [F, F, ..., F, T, T, F, F]  前缀互相看，后缀只能看前缀+自己的前面部分

# 生成的 attn_mask[b, 0, :, :]:
#   query\key  0  1  2  ...  10 11 12 13 14
#   0           1  1  1      1  0  0  0  0    prefix token 0 看所有 prefix
#   ...
#   9           1  1  1  ... 1  0  0  0  0
#   10          1  1  1  ...  1  1  0  0  0   suffix token 0 看所有 prefix + 自己
#   11          1  1  1  ...  1  1  1  0  0   suffix token 1 看所有 prefix + token 0,1
#   ...
```

代码细节 `src/openpi/models/pi0.py:24-42`：

```python
def make_attn_mask(input_mask, mask_ar):
    """
    input_mask（bool）: 哪些位置有真实数据（True）vs 填充（False）
    mask_ar（bool）: 哪些位置不能别看（True）→ 导致因果性
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    # 只要 cumsum[key] <= cumsum[query]，query 就能看 key
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    # 同时验证 key 本身不是 padding
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)
```

### 3.6 可视化手算：为什么它会产生 causal mask

看这一行就够了：

```python
attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
```

把它读成：

- 行是 `query` 位置 `q`
- 列是 `key` 位置 `k`
- 判断条件是 `cumsum[k] <= cumsum[q]`

也就是“只能看当前块及之前块”，不能看未来块。

#### 例子 1：纯 causal

```text
mask_ar = [1, 1, 1, 1, 1]
cumsum  = [1, 2, 3, 4, 5]
```

得到下三角可见矩阵（1=可看，0=不可看）：

```text
q\k  0 1 2 3 4
0    1 0 0 0 0
1    1 1 0 0 0
2    1 1 1 0 0
3    1 1 1 1 0
4    1 1 1 1 1
```

这就是标准 causal mask。

#### 例子 2：prefix-lm

```text
mask_ar = [0, 0, 0, 1, 1, 1]
cumsum  = [0, 0, 0, 1, 2, 3]
```

效果：

- 前缀 3 个 token（块号都为 0）互相全可见。
- 后缀 token 形成因果链，并且都可以看全部前缀。

```text
q\k  0 1 2 3 4 5
0    1 1 1 0 0 0
1    1 1 1 0 0 0
2    1 1 1 0 0 0
3    1 1 1 1 0 0
4    1 1 1 1 1 0
5    1 1 1 1 1 1
```

#### 例子 3：分块因果（不仅是 causal 和 prefix-lm）

```text
mask_ar = [1, 0, 1, 0, 1, 0]
cumsum  = [1, 1, 2, 2, 3, 3]
```

这会形成 3 个块：`[0,1]`、`[2,3]`、`[4,5]`。

- 块内全连接（同块互看）
- 块间因果（后块可看前块，前块不可看后块）

所以这套写法不只会生成 causal，也能生成 prefix-lm 和更一般的“块状因果”mask。

### 3.7 `valid_mask` 是什么，为什么必须有

`valid_mask` 用来屏蔽 padding 位：

```python
valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
final_mask = jnp.logical_and(attn_mask, valid_mask)
```

直觉：

- `attn_mask` 决定“规则上能不能看”（因果/块关系）。
- `valid_mask` 决定“这个位置是不是有效 token”（不是 padding）。

两者缺一不可：

- 只有 `attn_mask`：模型可能会看见 padding 噪声。
- 只有 `valid_mask`：没有因果约束，会泄露未来信息。

### 3.8 推荐资料（可视化质量高）

1. The Illustrated Transformer（Jay Alammar）
`https://jalammar.github.io/illustrated-transformer/`

2. Self-Attention From Scratch（Sebastian Raschka）
`https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html`

3. Attention Is All You Need（原论文）
`https://arxiv.org/abs/1706.03762`

## 4. 规范化层：RMSNorm 和 AdaRMS

### 4.1 RMSNorm（根均方归一化）

`src/openpi/models/gemma.py:104-125`：

```python
class RMSNorm(nn.Module):
    def __call__(self, x, cond):
        dtype = x.dtype
        # 计算方差（float32 精度防止数值溢出）
        var = mean(x.astype(float32) ** 2, axis=-1, keepdims=True)
        normed = x * rsqrt(var + 1e-6)
        
        if cond is None:
            # 标准 RMSNorm：只缩放
            scale = param("scale", ...)
            return normed * (1 + scale), None
        else:
            # AdaRMS：根据条件 (condition) 调节
            mod = Dense(d * 3)(cond)
            scale, shift, gate = split(mod, 3)
            return (normed * (1 + scale) + shift), gate
```

**RMSNorm vs LayerNorm**：
- RMSNorm：只归一化方差（更简洁）
- LayerNorm：归一化均值和方差
- RMSNorm 计算更快，数值特性也更好

### 4.2 AdaRMS（自适应 RMSNorm）— 接收"扩散时间条件"

**思想**：不同时间步的扩散过程需要不同的 norm 力度。AdaRMS 通过时间嵌入来调节。

在 `src/openpi/models/pi0.py:160-178` 中：

```python
# 生成时间条件
time_emb = posemb_sincos(timestep, ...)  # sine-cosine encoding，形状 (B, D)
time_emb = time_mlp_in(time_emb)
time_emb = swish(time_emb)
time_emb = time_mlp_out(time_emb)

# 在 transformer 中使用
(prefix_out, suffix_out), _ = PaliGemma.llm(
    [prefix_tokens, suffix_tokens],
    ...,
    adarms_cond=[None, time_emb]  # suffix 使用时间条件
)
```

PaliGemma 内部在每个 transformer block 的 attention 前调用 RMSNorm：

```python
x_norm, gate = RMSNorm(x, adarms_cond)
# gate 被用于 attention 或 FFN 的门控机制
```

### 4.3 代码到数学：`RMSNorm.__call__(x, cond)` 逐行翻译

参考代码：`src/openpi/models/gemma.py:112-131`。

输入与形状约定：
- `x` 形状通常为 `(B, T, D)`。
- `cond` 形状通常为 `(B, D)`；若为 `None` 则走普通 RMSNorm。
- `D` 是 hidden size。
- 在 Pi0 的两专家设置里：prefix 分支常见 `cond=None`，suffix/action 分支常见 `cond=adarms_cond`。

数学公式（普通 RMSNorm）：

1. 输入向量：$x_{b,t,:}$，长度是 $D$。

$$
\mathrm{rms}_{b,t} = \sqrt{\frac{1}{D} \sum_{i=1}^{D} x_{b,t,i}^2 + \varepsilon}
$$

$$
\hat{x}_{b,t,i} = \frac{x_{b,t,i}}{\mathrm{rms}_{b,t}}
$$

$$
y_{b,t,i} = \hat{x}_{b,t,i} \cdot (1 + s_i)
$$

其中 `s` 是可学习参数（`scale`），`eps=1e-6`。

数学公式（AdaRMS）：

$$
m_b = \mathrm{Dense}(\mathrm{cond}_b) \in \mathbb{R}^{3D}
$$

$$
[\mathrm{scale}_b,\ \mathrm{shift}_b,\ \mathrm{gate}_b] = \mathrm{split}(m_b, 3)
$$

$$
y_{b,t,:} = \hat{x}_{b,t,:} \cdot (1 + \mathrm{scale}_b) + \mathrm{shift}_b
$$

门控项 `gate_b` 不在本函数里直接使用，而是在 block 的残差合并处使用：

$$
\mathrm{residual} = x + \mathrm{branch} \cdot \mathrm{gate}
$$

对应代码在 `src/openpi/models/gemma.py` 的 `_gated_residual`。

逐行解释（和源码一一对应）：

```python
dtype = x.dtype
```
- 保存原始 dtype（常见是 `bfloat16`）。后面归一化用 `float32` 算，最后再 cast 回来。

```python
var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
```
- 先 `astype(float32)` 提升数值稳定性。
- `square` 逐元素平方。
- `mean(..., axis=-1, keepdims=True)` 对最后一维 `D` 求均值，输出形状 `(B, T, 1)`。

```python
normed_inputs = jnp.asarray(x * jnp.reciprocal(jnp.sqrt(var + 1e-06)))
```
- `sqrt(var + eps)` 得到 RMS 分母。
- `reciprocal` 取倒数，等价于除法但在向量化代码里更常见。
- 乘回 `x` 后得到归一化结果 `x_hat`。

```python
scale = self.param("scale", nn.initializers.zeros_init(), (x.shape[-1]))
normed_inputs = normed_inputs * (1 + scale)
return normed_inputs.astype(dtype), None
```
- 普通 RMSNorm 只做可学习缩放。
- `zeros_init()` 让初始 `scale=0`，因此初始行为接近恒等映射（`1+scale=1`）。

```python
modulation = nn.Dense(x.shape[-1] * 3, kernel_init=nn.initializers.zeros, dtype=dtype)(cond)
scale, shift, gate = jnp.split(modulation[:, None, :], 3, axis=-1)
normed_inputs = normed_inputs * (1 + scale) + shift
return normed_inputs.astype(dtype), gate
```
- `Dense(3D)` 把条件向量投到 `3D`，一次生成 `scale/shift/gate`。
- `modulation[:, None, :]` 把 `(B, 3D)` 变 `(B, 1, 3D)`，便于与 `(B, T, D)` 广播。
- `jnp.split(..., 3, axis=-1)` 切成三段，每段形状 `(B, 1, D)`。

`jnp` 与 `nn` 相关函数速查：

| 函数 | 所属 | 用法 | 本段中的作用 |
|---|---|---|---|
| `jnp.astype` | `jax.numpy` | `x.astype(dtype)` | 控制计算精度与输出精度 |
| `jnp.square` | `jax.numpy` | `jnp.square(x)` | 逐元素平方 |
| `jnp.mean` | `jax.numpy` | `jnp.mean(x, axis=-1, keepdims=True)` | 沿特征维求均值 |
| `jnp.sqrt` | `jax.numpy` | `jnp.sqrt(x)` | 计算 RMS 分母 |
| `jnp.reciprocal` | `jax.numpy` | `jnp.reciprocal(x)` | 求倒数（替代除法） |
| `jnp.split` | `jax.numpy` | `jnp.split(x, 3, axis=-1)` | 切分 `scale/shift/gate` |
| `nn.compact` | `flax.linen` | 装饰 `__call__` | 允许在 `__call__` 内定义参数/子层 |
| `self.param` | `flax.linen` | `self.param(name, init, shape)` | 创建可学习参数 `scale` |
| `nn.initializers.zeros_init` | `flax.linen` | 参数初始化器 | 让 `scale` 初始为 0 |
| `nn.Dense` | `flax.linen` | `nn.Dense(features)(x)` | 条件映射到 `3D` 调制向量 |

实现层面的设计动机：
- 为什么先转 `float32`：半精度下直接算方差容易数值抖动。
- 为什么 `scale` 初始为 0：训练初期不破坏主干表示。
- 为什么 `Dense` 用零初始化：Ada 分支初始近似“关闭”，从普通 RMSNorm 平滑过渡。

## 5. 完整前向流程图（推理）

从 `sample_actions` 函数追踪（`src/openpi/models/pi0.py:260-320`）：

```
① 前缀推理（一次）
   input: observation (images, state, prompt)
   ↓
   image_tokens = SigLip(observations.images)
   text_tokens = embed(observations.tokenized_prompt)
   embed_prefix → prefix_tokens, prefix_mask, prefix_ar_mask
   ↓
   prefix_attn_mask = make_attn_mask(...)
   (prefix_out, kv_cache) = PaliGemma.llm(
       [prefix_tokens, None],  # suffix 为 None（先不处理）
       mask=prefix_attn_mask,
       positions=cumsum(prefix_mask) - 1
   )
   # 此时生成了 K, V cache，以供后续 suffix 使用

② 后缀循环（逐步去噪）
   for step in range(num_steps):
       ↓
       suffix_tokens = embed_suffix(obs, x_t, time)  # 动作 + 时间
       suffix_attn_mask = make_attn_mask(...)
       full_attn_mask = concat([prefix_mask → full_seq_mask, suffix_mask])
       ↓
       (prefix_out, suffix_out), new_kv_cache = PaliGemma.llm(
           [None, suffix_tokens],  # 只处理新 suffix
           mask=full_attn_mask,
           positions=[prefix_positions, suffix_positions],
           kv_cache=(cache_k, cache_v)  # 利用缓存
       )
       ↓
       v_t = action_out_proj(suffix_out[:, -action_horizon:])
       ↓
       x_t = x_t + dt * v_t  # 欧拉步 / 其他 ode 求解器
       time = time + dt
```

## 6. 代码追踪指南

| 概念 | 文件 | 行号 | 解释 |
|------|------|------|------|
| 整体模型定义 | `src/openpi/models/pi0.py` | 66-103 | `Pi0.__init__` 组装各组件 |
| 前向（损失） | `src/openpi/models/pi0.py` | 189-213 | `compute_loss` for 训练 |
| 前向（推理） | `src/openpi/models/pi0.py` | 260-320 | `sample_actions` for 推理 |
| 图像编码 | `src/openpi/models/siglip.py` | 1-180 | `Encoder` 变换器 |
| 注意力层 | `src/openpi/models/gemma.py` | 158-245 | `Attention` 类（重点） |
| 归一化 | `src/openpi/models/gemma.py` | 104-125 | `RMSNorm`（可能带 AdaRM） |
| 前馈层 | `src/openpi/models/gemma.py` | 263-287 | `FeedForward` 门控 FFN |
| 位置编码 | `src/openpi/models/pi0.py` | 43-62 | `posemb_sincos` 和 RoPE 应用 |
| Mask 构建 | `src/openpi/models/pi0.py` | 17-42 | `make_attn_mask` 灵活可见性 |

## 7. 常见问题与调试

### 问题 1：推理时 KV cache 维度不匹配

**症状**：`concatenate([cache_k, k], axis=1)` 报错

**排查**：
```python
print(f"cache_k shape: {cache_k.shape}")  # 应该是 (B, T_cache, K, H)
print(f"new_k shape: {k.shape}")           # 应该是 (B, T_new, K, H)
# axis=1 是序列长度轴
```

### 问题 2：Attention 输出形状错误

**症状**：Softmax 后 prob 不是浮点或形状不对

**排查**：
```python
print(f"logits shape: {logits.shape}")       # (B, K, G, T_q, T_k)
print(f"probs shape after softmax: {probs.shape}")
print(f"heads after rearrange: {encoded.shape}")  # 应该是 (B, T, num_heads, H)
```

### 问题 3：为什么 Attention 这么慢？

**可能原因**：
1. 没有用 KV cache（推理）→ 解决：确保传入 `kv_cache` 参数
2. attn_mask 计算频繁 → 解决：提前预计算
3. 序列长度太长 → 解决：考虑用 Local Attention 或 Sparse Attention

### 问题 4：梯度在 GQA 时流向哪里？

**答案**：GQA 中，多个 query head 对同一 KV head 求导时，**梯度累加**。所以 KV head 的梯度会是 query head 梯度之和。

## 8. 30 秒复习

- **架构**：Pi0 = 图像编码（SigLip）+ 文本编码 + 动作编码 → 18 层 Gemma Transformer → 扩散去噪
- **Attention**：Q,K,V 投影 → RoPE → softmax(QK^T/sqrt(d)) → 加权 V
- **GQA**：多 query 头共享 KV 头（节省 KV cache 8 倍）
- **RoPE**：向量旋转编码相对位置（更好的外推性）
- **KV Cache**：推理时保存历史 K,V（加速 10 倍+）
- **attn_mask**：矩阵形式控制哪些位置能看哪些（支持因果、前缀共享等）

## 9. 推荐进阶阅读

- 论文链接（如果有）：Pi0 预印本、PaliGemma 等
- 相关仓库代码：
  - SigLip：google-research/big_vision
  - Gemma：google/gemma
  - einops 文档：理解张量操作记号
