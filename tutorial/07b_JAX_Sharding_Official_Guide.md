# 第7.6课：JAX Sharding 用法（官方文档 + OpenPI 对照）

## 学习目标
- 理解 JAX Sharding 的核心对象：`Mesh`、`PartitionSpec`、`NamedSharding`
- 掌握三种并行模式：自动（`jit`）、显式（Explicit）、手动（`shard_map`）
- 看懂 OpenPI 里 sharding 相关代码，并知道该怎么改
- 用最小示例在本机快速验证 sharding 是否生效

## 1. 官方视角：Sharding 是什么

根据 JAX 官方文档，`jax.Array` 天生携带 sharding 信息。也就是说：

- 数据不仅有 `shape/dtype`
- 还有“分片放在哪些设备上”的布局描述

官方 API 中最核心的三个对象：

1. `jax.sharding.Mesh`
2. `jax.sharding.PartitionSpec`（常简写为 `P`）
3. `jax.sharding.NamedSharding`

你可以把它理解成：

- `Mesh`：设备拓扑（设备网格）
- `P(...)`：张量每个轴怎么映射到 mesh 轴
- `NamedSharding(mesh, P(...))`：把拓扑 + 规则绑定成可执行的 sharding 方案

官方参考：
- `https://docs.jax.dev/en/latest/jax.sharding.html`
- `https://docs.jax.dev/en/latest/sharded-computation.html`

## 2. 三种并行模式（官方分类）

JAX 官方把并行大致分三类：

1. 自动并行（Auto）
2. 显式并行（Explicit / sharding-in-types）
3. 手动并行（Manual / `shard_map`）

### 2.1 自动并行：先把输入分好，再 `jax.jit`

特点：
- 代码按“全局数组”写
- 编译器决定中间通信和中间分片
- 最省心，工程上常用

典型写法：

```python
mesh = jax.make_mesh((2, 4), ('data', 'model'))
x = jax.device_put(x_np, jax.sharding.NamedSharding(mesh, P('data', None)))

@jax.jit
def f(x):
    return jnp.sin(x) * 2
```

### 2.2 显式并行：sharding 进入“类型系统”

特点：
- 分片信息更显式、更可推导
- trace 时可观测 `jax.typeof(...)` 里的 sharding
- 对大型系统调优更可控

### 2.3 手动并行：`jax.shard_map`

特点：
- 你写的是“单个 shard 上运行”的函数
- 跨 shard 归约需要显式 `jax.lax.psum` 等 collective
- 控制最强，但心智负担也最高

## 3. OpenPI 里的 sharding 是怎么落地的

### 3.1 入口：`scripts/train.py`

关键代码：`scripts/train.py:210-251`

- 创建 mesh：`mesh = sharding.make_mesh(config.fsdp_devices)`
- 数据 sharding：
  - `data_sharding = NamedSharding(mesh, P(DATA_AXIS))`
- 复制 sharding：
  - `replicated_sharding = NamedSharding(mesh, P())`
- 编译训练步：
  - `jax.jit(..., in_shardings=..., out_shardings=..., donate_argnums=(1,))`

这就是典型的“自动并行 + 显式约束输入输出 sharding”组合。

### 3.2 Mesh 设计：`src/openpi/training/sharding.py`

关键常量：`src/openpi/training/sharding.py:6-11`

```python
BATCH_AXIS = "batch"
FSDP_AXIS = "fsdp"
DATA_AXIS = (BATCH_AXIS, FSDP_AXIS)
```

含义：
- OpenPI 把设备 mesh 命名成二维：`batch x fsdp`
- 数据通常沿 `DATA_AXIS` 分片，兼顾数据并行与 FSDP 维度

### 3.3 参数分片策略：`fsdp_sharding(...)`

关键函数：`src/openpi/training/sharding.py:39-102`

策略非常实用：

1. 小张量复制（避免过度分片开销）
2. 标量/向量复制（通常不值得切）
3. 大矩阵优先按“最大且可整除 FSDP 轴”的维度切
4. 找不到可切维度就复制

这是一种“启发式自动分片”，目标是：
- 先保证可运行
- 再兼顾通信成本和显存收益

### 3.4 FSDP 是什么，为什么这里叫 `fsdp`

FSDP = Fully Sharded Data Parallel，意思是：

- **数据并行**：每张卡都跑同一份计算图，但喂不同 batch
- **Fully Sharded**：不只切 batch，还把模型参数、梯度、优化器状态尽量切到多张卡上
- 目标是**省显存**，让更大的模型能放进来

在 OpenPI 里，`fsdp` 这个名字不是泛指所有并行，而是专门指：

- mesh 的第二个轴：`FSDP_AXIS = "fsdp"`
- 参数分片时，优先把大张量沿这个轴切开
- 小张量、向量、无法整除的维度则回退为复制

对应代码：`src/openpi/training/sharding.py:6-11, 39-102`

#### `sharding.py` 里每个函数在干什么

##### 1. `make_mesh(num_fsdp_devices)`

```python
mesh_shape = (jax.device_count() // num_fsdp_devices, num_fsdp_devices)
return jax.make_mesh(mesh_shape, (BATCH_AXIS, FSDP_AXIS))
```

含义：

- 把所有设备排成二维网格
- 第一维叫 `batch`，第二维叫 `fsdp`
- 例如 8 张卡、`num_fsdp_devices=4`，mesh 形状就是 `(2, 4)`

可以理解成：

- `batch` 轴负责数据并行
- `fsdp` 轴负责模型参数分片

##### 2. `set_mesh(mesh)`

这是一个上下文管理器，用来保存“当前激活的 mesh”。

原因是：

- `activation_sharding_constraint(...)` 里面需要知道当前 mesh
- 但把 mesh 一层层传进所有 module 非常麻烦
- 所以这里用一个全局上下文临时保存

这段写法本质上是“工程折中”：

- 好处：调用方简单
- 代价：不能嵌套 `set_mesh`

##### 3. `activation_sharding_constraint(pytree)`

```python
return jax.lax.with_sharding_constraint(
  pytree, NamedSharding(mesh, P(DATA_AXIS))
)
```

作用：

- 给激活值加一个“建议/约束”
- 告诉编译器：这里最好按 `('batch', 'fsdp')` 这个布局走

它一般用于：

- 模型中间激活太大
- 编译器自己推断的布局不理想
- 想更稳定地控制通信和切分方式

##### 4. `fsdp_sharding(pytree, mesh, min_size_mbytes=4)`

这是最核心的函数，作用是：

- 输入一个参数树 / 状态树
- 输出一个“同结构但带 sharding 注解”的树

它按下面顺序决策：

1. 如果 `fsdp` 轴只有 1 张卡：直接复制
2. 如果是标量或向量：复制
3. 如果太小：复制
4. 否则找一个能被 `fsdp` 轴整除的维度，优先切最大的维度
5. 找不到就复制

这说明 OpenPI 不是“见啥都切”，而是做了保守策略：

- 让大矩阵/大张量省显存
- 不为了切分而切分
- 避免小张量分片带来额外通信开销

#### 你可以把它理解成一句话

`sharding.py` 的 FSDP 逻辑就是：

> 先把设备摆成 `batch x fsdp` 的网格，再把大参数尽量沿 `fsdp` 轴切开，小东西和切不开的东西就复制。

## 3.5 为什么训练脚本里要先建 mesh，再进 `set_mesh(...)`

在 `scripts/train.py` 里：

```python
mesh = sharding.make_mesh(config.fsdp_devices)
...
with sharding.set_mesh(mesh):
  train_state, info = ptrain_step(train_rng, train_state, batch)
```

原因是：

- `jax.jit` / `with_sharding_constraint` / `NamedSharding` 都需要知道当前设备布局
- `set_mesh(...)` 把 mesh 变成一个“作用域状态”
- 这样训练步内部不用反复传 mesh 参数

这也是为什么你会看到：

- 先创建 `mesh`
- 再构建 `data_sharding` / `replicated_sharding`
- 再用 `set_mesh(mesh)` 包住训练循环

## 3.6 一眼看懂 `fsdp` 和 `batch` 的区别

| 名称 | 作用 | 切什么 |
|------|------|--------|
| `batch` | 数据并行 | 不同样本 |
| `fsdp` | 模型分片 | 参数、梯度、优化器状态 |

简单说：

- `batch` 解决“每张卡吃不同样本”
- `fsdp` 解决“每张卡别装太多模型参数”

## 4. `in_shardings/out_shardings` 怎么读

OpenPI 中：

```python
ptrain_step = jax.jit(
    functools.partial(train_step, config),
    in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
    out_shardings=(train_state_sharding, replicated_sharding),
    donate_argnums=(1,),
)
```

可按“函数签名对位”理解：

- `train_step(config, rng, state, batch)` 被 `partial(config)` 后，JIT 函数参数是 `(rng, state, batch)`
- 所以 `in_shardings` 三项分别对应：
  1. `rng`：复制
  2. `state`：按训练状态树的分片规则
  3. `batch`：数据分片
- `out_shardings` 两项对应返回 `(new_state, info)`

`donate_argnums=(1,)` 表示可回收第 1 个参数（`state`）缓冲区，减少峰值显存。

## 5. 最小可运行验证（先跑通流程）

下面给一个最小脚本，用 CPU 伪设备也能看 sharding（适合先理解）。

```python
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

jax.config.update("jax_num_cpu_devices", 8)
mesh = jax.make_mesh((2, 4), ("data", "model"))

x = jnp.arange(32.0).reshape(8, 4)
x = jax.device_put(x, jax.sharding.NamedSharding(mesh, P("data", None)))

@jax.jit
def f(a):
    y = a * 2.0
    return y.sum(axis=0)

y = f(x)
print("x sharding:", x.sharding)
print("y sharding:", y.sharding)
jax.debug.visualize_array_sharding(x)
jax.debug.visualize_array_sharding(y)
```

如果你想直接执行，一条最小命令：

```bash
python /tmp/jax_sharding_min.py
```

把脚本存为 `/tmp/jax_sharding_min.py` 即可。

## 6. 在 OpenPI 里常见改法

### 6.1 只做数据并行，不做 FSDP

把 `fsdp_devices` 设为 `1`，`fsdp_sharding` 会退化为复制策略（见函数里的快速分支）。

### 6.2 提升参数分片激进度

可调 `fsdp_sharding(..., min_size_mbytes=4)`：
- 设小一些，更多张量会被切分
- 但通信变多，未必更快

### 6.3 对激活加约束

OpenPI 提供：`activation_sharding_constraint(...)`
- 内部封装了 `jax.lax.with_sharding_constraint`
- 通过 `set_mesh(...)` 上下文启用

这在编译器推断不稳定时很有用。

## 7. 排错清单（高频）

1. `batch_size` 不能整除设备数
- 见 `scripts/train.py:201-205`

2. mesh 维度和设备数不匹配
- 见 `src/openpi/training/sharding.py:15-20`

3. 某维度不能被 `fsdp` 轴整除导致无法按期望切分
- 会回退到复制，性能下降但通常不报错

4. 只看 loss 不看 sharding
- 建议同时打印 `array.sharding` 或 `visualize_array_sharding(...)`

## 8. 30 秒复习

- `Mesh` 定义设备拓扑，`P(...)` 定义轴映射，`NamedSharding` 把二者绑定
- 最常用是“sharded input + `jax.jit` 自动并行”
- OpenPI 用二维 mesh：`batch x fsdp`
- `in_shardings/out_shardings` 按函数参数顺序一一对应
- `donate_argnums` 是显存优化开关

## 9. 官方链接（建议收藏）

- JAX `jax.sharding` API：
  - `https://docs.jax.dev/en/latest/jax.sharding.html`
- JAX 并行总览（官方教程）：
  - `https://docs.jax.dev/en/latest/sharded-computation.html`
- Flax 多设备扩展（NNX GSPMD）：
  - `https://flax.readthedocs.io/en/latest/guides/flax_gspmd.html`
