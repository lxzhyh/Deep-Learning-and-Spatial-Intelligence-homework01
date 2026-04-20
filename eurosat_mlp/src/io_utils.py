from __future__ import annotations

import json
import os
from typing import Any, Dict

import numpy as np


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(
    checkpoint_path: str,
    state_dict: Dict[str, np.ndarray],
    class_names: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    config: Dict[str, Any],
    epoch: int,
    val_acc: float,
) -> None:
    payload: Dict[str, Any] = {
        "meta": json.dumps(
            {
                "class_names": class_names,
                "config": config,
                "epoch": int(epoch),
                "val_acc": float(val_acc),
            },
            ensure_ascii=False,
        ),
        "mean": mean,
        "std": std,
    }

    for key, value in state_dict.items():
        payload[f"state::{key}"] = value

    np.savez_compressed(checkpoint_path, **payload)


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    raw = np.load(checkpoint_path, allow_pickle=False)
    meta = json.loads(str(raw["meta"]))

    state_dict: Dict[str, np.ndarray] = {}
    for key in raw.files:
        if key.startswith("state::"):
            state_dict[key.split("state::", 1)[1]] = raw[key]

    return {
        "meta": meta,
        "mean": raw["mean"],
        "std": raw["std"],
        "state_dict": state_dict,
    }
