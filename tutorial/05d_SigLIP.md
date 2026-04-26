# 第5.3课：SigLIP 视觉编码器源码精读（openpi 版）

## 0. 学习目标

读完这节，你应该能回答：

1. `src/openpi/models/siglip.py` 在 openpi 里到底负责什么。
2. 一张图是怎样从像素变成 patch token 的。
3. `pool_type`、`posemb`、`scan`、`dtype_mm` 这些参数会如何影响前向。
4. 为什么 openpi 在 Pi0 里常用 `pool_type="none"`。

---

## 1. 文件定位和作用

核心文件：`src/openpi/models/siglip.py`

它实现了一个精简版 ViT/SigLIP 视觉编码器，主要做三件事：

1. 图像 patch 化并加位置编码。
2. 通过 Transformer 编码 patch 序列。
3. 视配置输出全局特征、2D 特征图或分类 logits。

在 openpi 里，它通常作为 `PaliGemma.img` 分支被调用，而不是独立做图像分类。

---

## 2. 先看最外层接口

### 2.1 工厂函数 `Module(...)`

位置：`src/openpi/models/siglip.py:296`

```python
def Module(num_classes=None, *, variant=None, **kw):
	return _Module(num_classes, **{**decode_variant(variant), **kw})
```

含义：

1. 你可以传 `variant="So400m/14"` 这种字符串。
2. `decode_variant` 会自动展开为 `width/depth/mlp_dim/num_heads/patch_size`。
3. 再叠加你手动传的参数（如 `pool_type="none"`、`scan=True`）。

### 2.2 规格解码 `decode_variant(...)`

位置：`src/openpi/models/siglip.py:301`

`"So400m/14"` 会被拆成：

1. 模型规模 `So400m` -> 决定 `width/depth/mlp_dim/num_heads`。
2. patch 大小 `14` -> 变成 `patch_size=(14, 14)`。

这是你读配置时最常见的入口。

---

## 3. 前向主线（必须背下来）

主函数：`_Module.__call__`，位置 `src/openpi/models/siglip.py:208`

你可以把前向流程记成下面 9 步。

### 3.1 输入先转 `float32`

```python
image = jnp.asarray(image, jnp.float32)
```

原因：patch 提取和位置编码加法阶段更稳定。

### 3.2 patch 提取（Conv 版 patchify）

```python
x = nn.Conv(self.width, self.patch_size, strides=self.patch_size, padding="VALID")(image)
```

等价思路：

1. 把图像按 `patch_size` 切块。
2. 每个 patch 线性映射到 `width` 维。

输出形状从 `[B, H', W', C]` 改成 `[B, H'*W', C]`。

### 3.3 添加位置编码

```python
x = x + get_posemb(...)
```

支持两种：

1. `learn`：可学习位置参数。
2. `sincos2d`：固定 2D 正余弦编码。

对应函数：`get_posemb` 和 `posemb_sincos_2d`（`src/openpi/models/siglip.py:24`）。

### 3.4 可选 `cls token`

仅当 `pool_type == "tok"` 时插入序列头部。

### 3.5 dropout + 计算精度回切

```python
x = nn.Dropout(...)(x, not train)
x = x.astype(self.dtype_mm)
```

前面稳妥地用 fp32，主干再回到 `dtype_mm`（例如 bf16）。

### 3.6 Transformer 编码器

```python
x, out["encoder"] = Encoder(...)(x)
encoded = out["encoded"] = x
```

`Encoder` 由 `Encoder1DBlock` 叠加而成，每层是：

1. LayerNorm + MultiHeadAttention + 残差。
2. LayerNorm + MLP + 残差。

### 3.7 pooling（决定全局输出语义）

`pool_type` 可选：

1. `map`：`MAPHead` 做 attention pooling。
2. `gap`：全序列均值池化。
3. `"0"`：取第 0 个 token。
4. `tok`：取 cls token，并从 `encoded` 去掉 cls。
5. `none`：不做池化，保留序列。

### 3.8 恢复 2D patch 特征图

```python
x_2d = jnp.reshape(encoded, [n, h, w, -1])
```

这在做空间相关可视化或下游任务时很有用。

### 3.9 可选投影和分类头

1. `rep_size` 开启时：走 `pre_logits`（Dense + tanh）。
2. `num_classes` 非空时：走 `head` 输出分类 logits。

最终返回：

```python
return x, out
```

其中 `out` 包含大量中间节点，便于调试和解释。

---

## 4. 关键子模块拆解

### 4.1 `Encoder1DBlock`

位置：`src/openpi/models/siglip.py:76`

这是标准 Pre-LN Transformer block。代码里还加了：

1. `activation_sharding_constraint`：配合分片训练。
2. 每个中间结果都写进 `out` 字典，便于观察层内状态。

### 4.2 `Encoder` 的 `scan` 模式

位置：`src/openpi/models/siglip.py:111`

`scan=True` 时，使用 `nn.scan` + `nn.remat`：

1. 参数按层打包（`variable_axes={"params": 0}`）。
2. 可降低编译/内存压力，适合大模型训练。
3. `remat_policy` 决定重计算策略。

### 4.3 `MAPHead`

位置：`src/openpi/models/siglip.py:164`

它不是简单平均，而是引入一个可学习 `probe` token 去对整段序列做注意力池化，再接 MLP 残差。

---

## 5. 在 openpi 里的真实用法

在 `Pi0` 里，SigLIP 常这样初始化：

1. `variant="So400m/14"`
2. `pool_type="none"`
3. `num_classes=paligemma_config.width`

你可以把它理解成：

1. 不做全局分类 pooling。
2. 保留视觉 token 序列，交给后续 LLM 分支融合。

所以在 openpi 场景下，SigLIP 更像是“视觉 tokenizer/编码器”，而不是 ImageNet 分类器。

---

## 6. 你最容易踩的 4 个点

1. `pool_type="none"` 时，`x` 仍是序列，不是 `[B, D]` 向量。
2. `num_classes` 只在你需要分类头时才设置，否则会多一层 `head`。
3. `posemb="learn"` 和 `"sincos2d"` 不是等价替换，迁移行为会不同。
4. 混合精度路径里，前半段强制 fp32 是作者有意为稳定性做的折中。

---

## 7. 最小阅读任务（建议你现在就做）

1. 从 `src/openpi/models/siglip.py:208` 开始，逐行对照本节第 3 部分画一张前向流程图。
2. 改一处配置实验：把 `pool_type` 从 `none` 改为 `gap`，记录输出形状变化。
3. 在 `decode_variant` 看 `So400m` 对应的宽度和层数，写下它和 `B` 的差异。

---

## 8. 一句话总结

`siglip.py` 本质是“可配置的 ViT 编码器 + 丰富中间输出”，而 openpi 用它的重点是保留高质量视觉 token，喂给后续 PaliGemma/动作专家进行跨模态决策。