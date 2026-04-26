# Dockerfile for serving a PI policy.
# Based on UV's instructions: https://docs.astral.sh/uv/guides/integration/docker/#developing-in-a-container

# Build the container:
# docker build . -t openpi_server -f scripts/docker/serve_policy.Dockerfile

# Run the container:
# docker run --rm -it --network=host -v .:/app --gpus=all openpi_server /bin/bash

FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04@sha256:2d913b09e6be8387e1a10976933642c73c840c0b735f0bf3c28d97fc9bc422e0
COPY --from=ghcr.io/astral-sh/uv:0.5.1 /uv /uvx /bin/

# Build-time proxy passthrough (from docker compose build args).
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY
ARG http_proxy
ARG https_proxy
ARG no_proxy

# Make proxy env available to apt/uv/git during build steps.
ENV HTTP_PROXY=${HTTP_PROXY}
ENV HTTPS_PROXY=${HTTPS_PROXY}
ENV NO_PROXY=${NO_PROXY}
ENV http_proxy=${http_proxy}
ENV https_proxy=${https_proxy}
ENV no_proxy=${no_proxy}

WORKDIR /app

# Needed because LeRobot uses git-lfs.
# RUN for i in 1 2 3; do apt-get update && apt-get install -y git git-lfs build-essential clang && break || (echo "Retry $i/3"; sleep 10); done

# Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy

# Write the virtual environment outside of the project directory so it doesn't
# leak out of the container when we mount the application code.
ENV UV_PROJECT_ENVIRONMENT=/.venv

# Install the project's dependencies using the lockfile and settings
RUN for i in 1 2 3; do uv venv --python 3.11.9 $UV_PROJECT_ENVIRONMENT && break || (echo "Retry $i/3"; sleep 10); done

# Some networks/proxies are unstable with HTTP/2 for long git fetches.
RUN git config --global http.version HTTP/1.1 \
        && git config --global http.postBuffer 524288000 \
        && git config --global http.lowSpeedLimit 1000 \
        && git config --global http.lowSpeedTime 60

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=packages/openpi-client/pyproject.toml,target=packages/openpi-client/pyproject.toml \
    --mount=type=bind,source=packages/openpi-client/src,target=packages/openpi-client/src \
        /bin/bash -lc 'set -e; \
            for i in 1 2 3; do \
                echo "[uv sync] attempt $i/3"; \
                GIT_LFS_SKIP_SMUDGE=1 \
                GIT_CONFIG_COUNT=1 \
                GIT_CONFIG_KEY_0=http.version \
                GIT_CONFIG_VALUE_0=HTTP/1.1 \
                uv sync --frozen --no-install-project --no-dev && exit 0; \
                echo "[uv sync] retry after transient network error"; \
                rm -rf /root/.cache/uv/git-v0/db/* || true; \
                sleep 5; \
            done; \
            echo "[uv sync] failed after 3 attempts"; \
            exit 1'

# Copy transformers_replace files while preserving directory structure
COPY src/openpi/models_pytorch/transformers_replace/ /tmp/transformers_replace/
RUN /.venv/bin/python -c "import transformers; print(transformers.__file__)" | xargs dirname | xargs -I{} cp -r /tmp/transformers_replace/* {} && rm -rf /tmp/transformers_replace

CMD /bin/bash -c "uv run scripts/serve_policy.py $SERVER_ARGS"
