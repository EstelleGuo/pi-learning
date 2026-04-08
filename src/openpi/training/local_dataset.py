"""Local Parquet dataset for offline training without HuggingFace."""

import io
import pathlib
from typing import SupportsIndex

import numpy as np
import pandas as pd
from PIL import Image


class LocalParquetDataset:
    """Lightweight local Parquet dataset wrapper.

    This returns raw keys compatible with the repack transform in
    ``LocalLiberoDataConfig``.
    """
    
    def __init__(self, parquet_path: str | pathlib.Path, action_horizon: int = 10):
        """Initialize the dataset.

        Args:
            parquet_path: Local parquet file path.
            action_horizon: Number of future actions to return per sample.
        """
        self.parquet_path = pathlib.Path(parquet_path)
        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Parquet file not found: {self.parquet_path}")
        
        self.df = pd.read_parquet(self.parquet_path)
        self.action_horizon = action_horizon
        self.n_frames = len(self.df)
        
        print(f"Loaded {self.parquet_path}: {self.n_frames} frames")
        print(f"Columns: {list(self.df.columns)}")
    
    def __len__(self) -> int:
        """Return the number of valid sequence start indices."""
        return max(1, self.n_frames - self.action_horizon)
    
    def __getitem__(self, idx: SupportsIndex) -> dict:
        """Return one sample with a future action chunk."""
        idx = int(idx)
        
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)})")
        
        row = self.df.iloc[idx]
        
        actions = []
        for i in range(idx, min(idx + self.action_horizon, self.n_frames)):
            action = self.df.iloc[i].get("actions")
            if action is not None:
                if isinstance(action, np.ndarray):
                    actions.append(action.astype(np.float32))
                else:
                    actions.append(np.array(action, dtype=np.float32))
        
        if len(actions) < self.action_horizon:
            last_action = actions[-1] if actions else np.zeros(7, dtype=np.float32)
            actions.extend([last_action] * (self.action_horizon - len(actions)))
        
        actions_array = np.stack(actions[:self.action_horizon])
        
        obs = {}
        
        if "image" in row:
            img = row["image"]
            obs["image"] = self._decode_image(img)
        
        if "wrist_image" in row:
            img = row["wrist_image"]
            obs["wrist_image"] = self._decode_image(img)
        
        if "state" in row:
            state = row["state"]
            obs["state"] = (
                state.astype(np.float32) if isinstance(state, np.ndarray)
                else np.array(state, dtype=np.float32)
            )
        
        obs["actions"] = actions_array
        
        if "prompt" in row:
            obs["prompt"] = str(row["prompt"])
        else:
            obs["prompt"] = "manipulate objects"
        
        return obs

    def _decode_image(self, value) -> np.ndarray:
        """Decode image values from ndarray or parquet dict payloads."""
        if isinstance(value, np.ndarray):
            return value.astype(np.uint8)
        if isinstance(value, dict):
            if "bytes" in value and value["bytes"]:
                with Image.open(io.BytesIO(value["bytes"])) as image:
                    return np.asarray(image.convert("RGB"), dtype=np.uint8)
            raise ValueError("Image dict does not contain non-empty 'bytes' field")
        return np.array(value, dtype=np.uint8)
