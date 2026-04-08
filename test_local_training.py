#!/usr/bin/env python3
"""Minimal validation script for local offline parquet training."""

from openpi.training.config import get_config

print("=" * 60)
print("Loading debug_local_libero config...")
print("=" * 60)

config = get_config("debug_local_libero")
print(f"OK config loaded: {config.name}")
print(f"  - model: {config.model.model_type}")
print(f"  - data: {config.data.repo_id}")
print(f"  - batch_size: {config.batch_size}")
print(f"  - num_train_steps: {config.num_train_steps}")

print("\n" + "=" * 60)
print("Initializing data loading...")
print("=" * 60)

from openpi.training import data_loader
import pathlib

assets_dir = pathlib.Path("assets")
model_config = config.model
full_data_config = config.data.create(assets_dir, model_config)

print("OK data config created")
print(f"  - repo_id: {full_data_config.repo_id}")

torch_dataset = data_loader.create_torch_dataset(
    full_data_config, 
    model_config.action_horizon,
    model_config
)

print("OK dataset loaded")
print(f"  - dataset type: {type(torch_dataset).__name__}")
print(f"  - dataset size: {len(torch_dataset)}")

sample = torch_dataset[0]
print("OK sample fetched")
print(f"  - sample keys: {list(sample.keys())}")

print("\n" + "=" * 60)
print("All checks passed")
print("=" * 60)
print("\nRun training with:")
print("  uv run scripts/train.py debug_local_libero --exp-name test_run --overwrite --num-train-steps 10")
