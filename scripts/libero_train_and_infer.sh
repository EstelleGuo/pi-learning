#!/bin/bash
set -e

export WANDB_API_KEY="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"

EXPERIMENT_NAME=$(date +%Y%m%d)

echo "=== 开始 LIBERO 训练 ==="
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_libero \
    --exp-name=$EXPERIMENT_NAME \
    --overwrite

CHECKPOINT_ROOT="checkpoints/pi05_libero/$EXPERIMENT_NAME"
CHECKPOINT_STEP=$(find "$CHECKPOINT_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | grep -E '^[0-9]+$' | sort -n | tail -1)
if [ -z "$CHECKPOINT_STEP" ]; then
    echo "❌ 没有找到 checkpoint 目录: $CHECKPOINT_ROOT"
    exit 1
fi

CHECKPOINT_DIR="$CHECKPOINT_ROOT/$CHECKPOINT_STEP"
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "❌ Checkpoint 不存在: $CHECKPOINT_DIR"
    exit 1
fi

echo ""
echo "=== 开始推理服务 ==="
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_libero \
    --policy.dir=$CHECKPOINT_DIR