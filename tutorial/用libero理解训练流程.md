# 用 libero 理解训练流程

本文基于 `debug_local_libero` 的实际训练路径，按从入口到参数更新的顺序梳理代码调用链，适合作为边跑边读源码的索引。

## 1) 入口与配置解析

- 训练命令进入 `train.py` 的 `main`：`scripts/train.py:194`
- 配置通过 tyro 解析到 `get_config`：`src/openpi/training/config.py:1046`、`src/openpi/training/config.py:1050`
- 当前使用配置：`debug_local_libero`：`src/openpi/training/config.py:1011`
- 数据配置：`LocalLiberoDataConfig(repo_id="local_libero")`：`src/openpi/training/config.py:1019`、`src/openpi/training/config.py:359`

## 2) 数据加载链（单个 parquet）

- `create_data_loader(...)` 构建训练 dataloader：`src/openpi/training/data_loader.py:228`
- 进入 `create_torch_dataset(...)`：`src/openpi/training/data_loader.py:130`
- 因为 `repo_id == "local_libero"` 走本地分支：`src/openpi/training/data_loader.py:141`
- 实例化 `LocalParquetDataset("data/episode_000000.parquet", ...)`：`src/openpi/training/data_loader.py:143`
- parquet 被读入 pandas：`src/openpi/training/local_dataset.py:30`
- 每次取样本在 `__getitem__` 完成 action chunk、图像 decode、state/prompt 组装：`src/openpi/training/local_dataset.py:41`

## 3) transforms 链（最关键）

- `LocalLiberoDataConfig.create(...)` 定义三组 transform：`src/openpi/training/config.py:363`
- `repack_transform`：把 parquet 键映射到统一键名：`src/openpi/training/config.py:369`
- `data_transforms`：`LiberoInputs/LiberoOutputs`：`src/openpi/training/config.py:383`、`src/openpi/policies/libero_policy.py:30`、`src/openpi/policies/libero_policy.py:42`、`src/openpi/policies/libero_policy.py:87`、`src/openpi/policies/libero_policy.py:95`
- `model_transforms`：`ResizeImages(224,224) + TokenizePrompt(...) + pad`：`src/openpi/training/config.py:107`、`src/openpi/training/config.py:119`、`src/openpi/training/config.py:120`
- 在 dataloader 中统一应用：`repack -> data_transforms -> Normalize -> model_transforms`：`src/openpi/training/data_loader.py:177`

## 4) 模型构建与 SigLIP 参数注入链

- `init_train_state` 里 `config.model.create(...)` 创建 Pi0：`scripts/train.py:85`、`src/openpi/models/pi0_config.py:49`
- `Pi0.__init__` 构建 `llm + img`：`src/openpi/models/pi0.py:68`
- SigLIP 实例化：`src/openpi/models/pi0.py:83`
- 传入参数：
- `num_classes=paligemma_config.width`：`src/openpi/models/pi0.py:84`
- `variant="So400m/14"`：`src/openpi/models/pi0.py:85`
- `pool_type="none"`：`src/openpi/models/pi0.py:86`
- `scan=True`：`src/openpi/models/pi0.py:87`
- `dtype_mm=config.dtype`：`src/openpi/models/pi0.py:88`
- 进入 SigLIP 工厂函数：
- `Module(...)`：`src/openpi/models/siglip.py:293`
- 合并逻辑 `decode_variant(variant) + kw`：`src/openpi/models/siglip.py:295`
- `decode_variant` 解析 `So400m/14` 结构超参：`src/openpi/models/siglip.py:298`
- 最终 `_Module.__call__` 执行前向：`src/openpi/models/siglip.py:188`、`src/openpi/models/siglip.py:208`

## 5) 训练一步的前向/损失/反传链

- `train_step(...)`：`scripts/train.py:137`
- `loss_fn -> model.compute_loss(..., train=True)`：`scripts/train.py:150`
- 进入 `Pi0.compute_loss`：`src/openpi/models/pi0.py:204`
- `embed_prefix`：
- 图像走 SigLIP：`self.PaliGemma.img(...)`：`src/openpi/models/pi0.py:108`、`src/openpi/models/pi0.py:119`
- 文本 token 走 LLM embedding：`src/openpi/models/pi0.py:135`
- `prefix+suffix` 拼接后过 LLM 主干：`src/openpi/models/pi0.py:238`
- action 头输出 `v_t` 并计算 flow matching MSE：`src/openpi/models/pi0.py:241`
- `nnx.value_and_grad` 求梯度并更新参数：`scripts/train.py:157`、`scripts/train.py:158`、`scripts/train.py:160`

## 6) 哪些参数会更新（单条数据时尤其重要）

- 可训练参数过滤器：`trainable_filter`：`src/openpi/training/config.py:590`
- 默认是 `nnx.Not(freeze_filter)`，而默认 `freeze_filter` 是空：`src/openpi/training/config.py:533`
- 因此默认包含 SigLIP 分支参数在更新集合里。
- 如果改成 LoRA 配置，冻结规则主要针对 `llm` 路径：`src/openpi/models/pi0_config.py:79`

## 7) 归一化统计链（训练前常见阻塞点）

- 跑 `compute_norm_stats.py` 的 `main`：`scripts/compute_norm_stats.py:89`
- `create_torch_dataloader` 读取同一套数据 + transform：`scripts/compute_norm_stats.py:24`
- 去掉字符串字段后统计 `state/actions`：`scripts/compute_norm_stats.py:19`、`scripts/compute_norm_stats.py:98`
