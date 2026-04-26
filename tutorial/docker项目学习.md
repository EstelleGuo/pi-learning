# Docker 项目学习

## 1. 学习目标

目标：看完这份笔记后，能解释 openpi 为什么这样使用 Docker，并能独立排查常见 Compose 问题。

- 理解 `Image / Container / Dockerfile / Compose` 四者关系。
- 能读懂 `examples/libero/compose.yml` 的核心字段。
- 能解释 `network_mode: host`、GPU 声明、bind mount 的组合原因。
- 能使用 `docker compose up/down/logs/exec/config` 做最小调试。

---

## 2. Docker 基础概念（入门总览）

参考链接：`https://docs.docker.com/get-started/`

### 2.1 镜像（Image）

- 镜像可以理解为“只读的软件模板”。
- 里面包含运行程序需要的系统环境、依赖、代码和默认启动命令。
- 在 openpi 里，`libero` 镜像和 `openpi_server` 镜像就是两个不同职责的模板。

### 2.2 容器（Container）

- 容器是镜像运行起来后的“进程实例”。
- 同一个镜像可以启动多个容器。
- 容器是临时运行态，停掉可以删，但镜像还在。

### 2.3 Dockerfile

- Dockerfile 是“镜像构建脚本”，告诉 Docker 如何一步步构建镜像。
- 常见指令：
  - `FROM`：从哪个基础镜像开始
  - `RUN`：安装依赖、执行构建命令
  - `COPY`：拷贝代码或配置到镜像内

### 2.4 Compose

- Compose 是“多容器编排文件”（`compose.yml`）。
- 一条命令能同时构建并启动多个服务，还能配置挂载、网络、环境变量。

---

## 3. openpi 架构映射

### 3.1 关键文件对应关系

- 编排文件：`examples/libero/compose.yml`
- 仿真镜像定义：`examples/libero/Dockerfile`
- 策略服务镜像定义：`scripts/docker/serve_policy.Dockerfile`

### 3.2 为什么要容器化（本项目视角）

- 可复现：同一份镜像，换机器也能跑出一致环境。
- 隔离：不污染宿主机 Python/系统依赖。
- 跨机器一致：开发机、服务器、同学机器行为更接近。
- 对 openpi 的价值：LIBERO 仿真依赖多且重，容器化可以显著减少“我这里能跑你那边不行”的问题。

### 3.3 为什么拆成 `runtime` 和 `openpi_server`

- 职责解耦：仿真逻辑和策略推理逻辑分开。
- 可替换性：可以不改 `runtime`，只替换 `openpi_server` 的 checkpoint 或配置。
- 工程可维护：出问题时更容易定位是“环境仿真层”还是“策略推理层”。
- 更贴近真实部署：客户端/服务端分离是常见生产架构。

### 3.4 典型启动命令

```bash
SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```

---

## 4. Docker Compose 深入实用（官方要点提炼）

本节基于官方文档核心内容整理：

- `https://docs.docker.com/compose/gettingstarted/`
- `https://docs.docker.com/reference/compose-file/services/`
- `https://docs.docker.com/reference/compose-file/interpolation/`

### 4.1 先记住一条调试主线

先看配置，再起服务，再看日志，再进容器，再下线清理：

```bash
docker compose -f examples/libero/compose.yml config
docker compose -f examples/libero/compose.yml up --build
docker compose -f examples/libero/compose.yml logs -f
docker compose -f examples/libero/compose.yml exec runtime /bin/bash
docker compose -f examples/libero/compose.yml down
```

解释：

- `config`：把变量插值和合并后的最终配置打印出来，先排 YAML/变量错误。
- `up --build`：构建并启动，是最常用入口。
- `logs -f`：实时看两个服务日志，定位启动顺序和依赖问题。
- `exec`：进入运行中的容器做在线排查。
- `down`：停栈并删除容器网络（保留命名卷）。

### 4.2 你在项目里最该掌握的字段

1. `services`
- 定义应用中的多个容器角色。openpi 里是 `runtime` + `openpi_server`。

2. `build` 与 `image`
- `build` 决定如何构建镜像（`context` + `dockerfile`）。
- `image` 是镜像名；有 `build` 时通常是“构建并命名”。
**初学者必读：为什么要在 build 里配网络和代理？**

这是最容易混淆的点。Docker 有两层运行环节：

1. **镜像构建阶段**（Dockerfile 里的 RUN 命令）
   - 这时候在临时构建环境里执行
   - 比如 `RUN apt-get update / RUN uv sync / RUN git fetch`
   - 这一步如果要联网（下载软件、依赖），需要能访问代理

2. **容器运行阶段**（镜像启动后）
   - 这时才是真正的"容器"在跑你的程序
   - 如果需要联网，再配运行时的环境变量或网络模式

**那 `build` 里的 `network` 和 `args` 是什么意思呢？**

```yaml
build:
  context: ../..
  dockerfile: scripts/docker/serve_policy.Dockerfile
  network: host              # ← 给"构建过程"用的网络
  args:                       # ← 给"构建过程"用的参数
    HTTP_PROXY: ${HTTP_PROXY-}
```

- `network: host`：构建镜像时，那个临时环境直接用宿主机网络。这样里面的 `127.0.0.1:7897` 就能访问宿主机上的 Clash 代理。
- `args: HTTP_PROXY / HTTPS_PROXY / NO_PROXY`：把这些参数传给 Dockerfile 里的 `ARG`/`ENV`，这样 `apt-get`、`git`、`uv` 在构建时就能走代理。

**为什么不能只在 daemon 里配代理？**

Docker daemon 本身有代理配置（宿主机上的 `/etc/systemd/system/docker.service.d/http-proxy.conf`），用来做：
- 拉基础镜像（比如 `FROM nvidia/cuda:...`）
- 拉第三方镜像（比如 `COPY --from=ghcr.io/astral-sh/uv:...`）

但构建容器**内部**的命令（`apt-get / git / uv`）是在隔离的临时环境里跑的，需要**显式传代理参数**。

**openpi 的现状**

- daemon 配了宿主机 Clash 代理：`http://127.0.0.1:7897`
- build 阶段也要配一样的代理，让容器内可以访问
- 用 `network: host` 保证构建时的 `127.0.0.1` 指向宿主机

**一句话总结**

镜像、容器、构建是三个层次。代理配置也要对应三个层次：daemon 拉镜像用一套，build 里面的命令用一套，运行时用一套。confuse 是常事。
3. `environment`
- 给容器传运行参数。openpi 用 `SERVER_ARGS`/`CLIENT_ARGS` 让同一镜像跑不同行为。

4. `depends_on`
- 只保证“启动顺序”，默认不保证依赖“就绪”。
- 若要等健康状态，需要 `condition: service_healthy` + 依赖服务的 `healthcheck`。

5. `volumes`
- 把宿主机目录挂进容器。
- openpi 关键挂载：代码目录、数据目录、权重缓存目录。
- 注意覆盖行为：挂载会遮蔽容器原路径已有内容。

6. `network_mode: host`
- 容器共享宿主机网络栈。
- 好处：本机服务互联简单、少一层端口映射。
- 注意：`host` 模式下不要再写 `ports`，官方说明会冲突/无效。
- 你可以把它理解成：
  - 普通模式：容器像住在“独立小区”，有自己的 IP 和网络隔离。
  - `host` 模式：容器直接“住进宿主机”，用的就是宿主机这张网卡和网络命名空间。
- 它的特点：
  - 容器没有单独 IP。
  - 直接使用宿主机的 IP。
  - 不需要 `ports:` 映射，因为容器端口本来就等于宿主机端口。
  - `ports:` 在 `host` 模式下通常无效，甚至可能报错。
  - 通信更直接，容器访问宿主机服务更方便，同机多个服务之间通信也更简单。
  - 隔离性更弱，网络和宿主机更接近，端口冲突风险更高。
- 在 openpi 里用它的原因：
  - `runtime` 和 `openpi_server` 都在同一台机器上。
  - 用 `host` 网络可以让它们直接互联，不用额外映射端口。
  - 对本地仿真和推理调试更简单。
- 一句话总结：`host` 网络就是“容器和宿主机共用网络”，适合本地开发和同机服务通信，但隔离性比默认模式差。

7. `privileged: true`
- 容器高权限运行，常用于硬件/图形/低层能力场景。
- 只在可信开发环境使用。

8. `init: true` 与 `tty: true`
- `init: true`：由 init 进程转发信号并回收僵尸进程。
- `tty: true`：分配伪终端，交互和日志更友好。

9. `deploy.resources.reservations.devices`
- 在 Compose 里声明 GPU 设备需求。
- openpi 通过这里表达“该服务需要 GPU”。

10. `bind mount`
- 把宿主机上的某个目录或文件，直接挂载到容器里的固定路径。
- 宿主机改动会立刻反映到容器里，适合代码、配置、数据目录。
- 它依赖宿主机真实路径，不是 Docker 自己管理的命名卷。
- 在 openpi 里常用于挂载代码、缓存、权重或数据集，方便调试和复用。

和 `volume` 的区别：

- `bind mount`：你自己指定宿主机路径，适合开发和调试。
- `volume`：由 Docker 管理存储，适合更独立的持久化场景。

### 4.3 变量插值（最容易踩坑）

官方规则（Compose interpolation）重点：

- 支持 `$VAR` 和 `${VAR}`。
- 支持默认值：`${VAR:-default}`。
- 变量解析失败且无默认值时，会被置空并警告。
- 需要字面量 `$` 时用 `$$`。

实战建议：

- 先跑 `docker compose config` 看变量是否被正确替换。
- 对关键变量给默认值，减少“空值启动”。

### 4.4 openpi 为什么是“host 网络 + GPU 声明 + bind mount”组合

1. `host 网络`
- 让 `runtime` 与 `openpi_server` 本机通信更直接，减少端口映射复杂度。

2. `GPU 声明`
- 明确请求 GPU，保证推理和仿真性能路径一致。

3. `bind mount`
- 代码和数据不打进镜像，调试快、修改即生效、缓存可复用。

这三者一起用，本质是为了：开发效率高 + 运行路径稳定 + 可复现实验。

### 4.5 你现在最常用的 Compose 命令表

```bash
# 展开最终配置（排查变量和合并问题）
docker compose -f examples/libero/compose.yml config

# 首次构建并启动
docker compose -f examples/libero/compose.yml up --build

# 后台启动
docker compose -f examples/libero/compose.yml up -d --build

# 跟日志（全部服务）
docker compose -f examples/libero/compose.yml logs -f

# 只看某个服务日志
docker compose -f examples/libero/compose.yml logs -f openpi_server

# 进入容器在线排查
docker compose -f examples/libero/compose.yml exec runtime /bin/bash

# 停止并删除容器/网络
docker compose -f examples/libero/compose.yml down

# 连命名卷一起删（谨慎）
docker compose -f examples/libero/compose.yml down -v
```

---

## 6. 一句话串起来

先用 Compose 学会“多服务怎么跑”，再用 Services/Dockerfile 文档学会“每个字段和每条构建指令是什么意思”，最后用 Bind Mount + Host Network + NVIDIA Toolkit 解释 openpi 这套 Docker 架构为什么这样设计。
