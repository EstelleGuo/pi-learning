# LIBERO 推理排错与部署记录

# 快速修复命令（优先执行）

```bash
# 1) 确保 docker daemon 代理配置存在
sudo mkdir -p /etc/systemd/system/docker.service.d
sudo tee /etc/systemd/system/docker.service.d/http-proxy.conf >/dev/null <<'EOF'
[Service]
Environment="HTTP_PROXY=http://127.0.0.1:7897"
Environment="HTTPS_PROXY=http://127.0.0.1:7897"
Environment="NO_PROXY=localhost,127.0.0.1,::1"
EOF

# 2) 重启 docker
sudo systemctl daemon-reload
sudo systemctl restart docker

# 3) 检查代理是否已生效
SYSTEMD_PAGER=cat systemctl show docker --property=Environment

# 4) 用 sudo 先验证拉镜像（避免权限会话问题）
sudo docker pull nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04
```



本文记录一次从 0 启动 `examples/libero` Docker 推理流程时的真实报错、定位思路和可复用修复命令。

## 1. 目标命令

```bash
SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```

目标：
- 启动 `openpi_server`（策略服务）
- 启动 `runtime`（LIBERO 仿真客户端）

---

## 2. 首次报错现象

典型错误：

```text
target runtime: failed to solve: ...
failed to resolve source metadata for docker.io/nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04 ...
lookup hub-mirror.c.163.com on 127.0.0.53:53: no such host
```

后续又出现：

```text
failed to fetch anonymous token: Get "https://auth.docker.io/token?...":
read tcp ...:443: read: connection reset by peer
```

---

## 3. 根因分析（按优先级）

1. Docker 镜像加速源不可解析
- `daemon.json` 中配置的 `hub-mirror.c.163.com` / `dockerproxy.com` 在当前网络环境下 DNS 失败。

2. 直连 Docker Hub 被链路重置
- `registry-1.docker.io` / `auth.docker.io` 直连会被 `connection reset by peer`。

3. Shell 代理不等于 Docker daemon 代理
- `export http_proxy=...` 只影响当前终端，不会自动让 Docker daemon 走代理。

4. 权限会话问题（次要）
- 某些终端会出现 `permission denied /var/run/docker.sock`，通常是用户组变更未在当前会话生效。

---

## 4. 已执行并验证的修复步骤

### 4.1 检查 Docker 是否已安装

```bash
docker --version
docker compose version
docker info
```

结论：Docker/Compose 已安装，Server 可连接。

### 4.2 清理失效镜像源（保留最小可用 daemon 配置）

```bash
sudo cp /etc/docker/daemon.json /etc/docker/daemon.json.bak.$(date +%F-%H%M%S)

sudo tee /etc/docker/daemon.json >/dev/null <<'EOF'
{
  "runtimes": {
    "nvidia": {
      "args": [],
      "path": "nvidia-container-runtime"
    }
  }
}
EOF

sudo systemctl daemon-reload
sudo systemctl restart docker
```

### 4.3 给 Docker daemon 配置代理（关键）

```bash
sudo mkdir -p /etc/systemd/system/docker.service.d

sudo tee /etc/systemd/system/docker.service.d/http-proxy.conf >/dev/null <<'EOF'
[Service]
Environment="HTTP_PROXY=http://127.0.0.1:7897"
Environment="HTTPS_PROXY=http://127.0.0.1:7897"
Environment="NO_PROXY=localhost,127.0.0.1,::1"
EOF

sudo systemctl daemon-reload
sudo systemctl restart docker
```

验证 daemon 代理是否生效：

```bash
SYSTEMD_PAGER=cat systemctl show docker --property=Environment
```

应看到：
- `HTTP_PROXY=http://127.0.0.1:7897`
- `HTTPS_PROXY=http://127.0.0.1:7897`

### 4.4 验证网络路径

直连通常失败（reset）：

```bash
curl -I --max-time 12 https://registry-1.docker.io/v2/
curl -I --max-time 12 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:nvidia/cuda:pull'
```

走代理应可通：

```bash
HTTPS_PROXY=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 \
curl -I --max-time 15 https://registry-1.docker.io/v2/
```

### 4.5 拉取基础镜像并重试 compose

```bash
# 如遇当前会话权限未生效，可临时用 sudo
sudo docker pull nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04

SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```

如果这里报 `permission denied while trying to connect to the docker API at unix:///var/run/docker.sock`，直接改为：

```bash
sudo SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```

---

## 5. 关键知识点

1. 为什么会先访问 `auth.docker.io`？
- Docker 拉私有/公共仓库都需要先拿 token（即使是匿名 token）。

2. 为什么 `SERVER_ARGS` 不背锅？
- 这类错误发生在 `FROM nvidia/cuda:...` 拉取镜像阶段，业务参数还没开始执行。

3. 为什么代理要配在 daemon 而不是 shell？
- 镜像拉取动作由 Docker daemon 执行，不是当前 bash 进程执行。

---

## 6. 常用回滚/排查命令

查看 daemon 配置：

```bash
sudo cat /etc/docker/daemon.json
sudo cat /etc/systemd/system/docker.service.d/http-proxy.conf
SYSTEMD_PAGER=cat systemctl show docker --property=Environment
```

检查本地代理端口：

```bash
ss -ltn | grep 7897
```

检查 Docker 权限：

```bash
groups
docker info
ls -l /var/run/docker.sock
```

---

## 7. 下一步（推理最小闭环）

1. 确保 checkpoint 可用：
- `~/.cache/openpi/openpi-assets/checkpoints/pi05_libero`

2. 指定 checkpoint 跑推理：

```bash
export SERVER_ARGS="--env LIBERO policy:checkpoint --policy.config pi05_libero --policy.dir ~/.cache/openpi/openpi-assets/checkpoints/pi05_libero"
docker compose -f examples/libero/compose.yml up --build
```

3. 若 EGL 报错，改用：

```bash
MUJOCO_GL=glx docker compose -f examples/libero/compose.yml up --build
```

---

## 8. 为什么加 `sudo` 就会好

核心原因：

1. Docker daemon 监听的是 Unix socket：`/var/run/docker.sock`
2. 这个 socket 通常权限是 `root:docker`，权限位一般是 `srw-rw----`
3. 普通用户只有在当前会话已经带上 `docker` 组时，才能直接执行 `docker` 命令

当你执行 `sudo docker ...` 时：

- 命令以 root 身份运行
- root 总是有权限访问 `/var/run/docker.sock`
- 所以能绕过“当前 shell 还没拿到 docker 组权限”的问题

这就是为什么同一台机器上：

- `docker compose ...` 可能失败（permission denied）
- `sudo docker compose ...` 能继续构建

注意：`sudo` 解决的是“权限问题”，不是“网络问题”。
网络问题仍需 daemon 代理配置（第 4.3 节）。

---

## 9. 长期正确做法（免 sudo）

目标：后续可以直接跑 `docker compose`，不再每次加 `sudo`。

```bash
sudo usermod -aG docker "$USER"
```

然后必须让新组权限生效（任选其一）：

1. 重新登录系统（最稳）
2. 或重启机器

生效后验证：

```bash
groups
docker info
```

当 `groups` 能看到 `docker` 且 `docker info` 无 permission denied，就可以用非 sudo 命令：

```bash
SERVER_ARGS="--env LIBERO" docker compose -f examples/libero/compose.yml up --build
```
