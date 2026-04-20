from __future__ import annotations

import csv
import itertools
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from .io_utils import ensure_dir, save_json
from .trainer import TrainConfig, train_model


@dataclass
class SearchConfig:
    data_root: str
    output_dir: str
    split_path: str
    mode: str = "grid"
    image_size: int = 64
    batch_size: int = 128
    epochs: int = 12
    seed: int = 42
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    lr_decay: float = 0.95
    lr_values: tuple[float, ...] = (0.1, 0.05, 0.01)
    l2_values: tuple[float, ...] = (0.0, 1e-4, 1e-3)
    hidden_values: tuple[tuple[int, int], ...] = ((512, 256), (256, 128), (1024, 512))
    activations: tuple[str, ...] = ("relu", "tanh")
    random_trials: int = 10


def _grid_candidates(config: SearchConfig) -> List[Dict[str, Any]]:
    combos = []
    for lr, l2_lambda, hidden_dims, activation in itertools.product(
        config.lr_values,
        config.l2_values,
        config.hidden_values,
        config.activations,
    ):
        combos.append(
            {
                "learning_rate": float(lr),
                "l2_lambda": float(l2_lambda),
                "hidden_dims": tuple(int(v) for v in hidden_dims),
                "activation": str(activation),
            }
        )
    return combos


def _random_candidates(config: SearchConfig) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(config.seed)
    combos: List[Dict[str, Any]] = []

    for _ in range(config.random_trials):
        lr = float(rng.choice(np.array(config.lr_values, dtype=np.float64)))
        l2_lambda = float(rng.choice(np.array(config.l2_values, dtype=np.float64)))
        hidden_dims = tuple(int(v) for v in config.hidden_values[int(rng.integers(len(config.hidden_values)))])
        activation = config.activations[int(rng.integers(len(config.activations)))]

        combos.append(
            {
                "learning_rate": lr,
                "l2_lambda": l2_lambda,
                "hidden_dims": hidden_dims,
                "activation": activation,
            }
        )

    return combos


def run_search(config: SearchConfig) -> Dict[str, Any]:
    ensure_dir(config.output_dir)

    mode = config.mode.lower()
    if mode not in {"grid", "random"}:
        raise ValueError("mode must be 'grid' or 'random'")

    candidates = _grid_candidates(config) if mode == "grid" else _random_candidates(config)

    results: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates, start=1):
        trial_dir = os.path.join(config.output_dir, f"trial_{idx:03d}")
        ensure_dir(trial_dir)

        print(
            f"[Search {idx}/{len(candidates)}] "
            f"lr={cand['learning_rate']}, l2={cand['l2_lambda']}, "
            f"hidden={cand['hidden_dims']}, act={cand['activation']}"
        )

        train_cfg = TrainConfig(
            data_root=config.data_root,
            output_dir=trial_dir,
            split_path=config.split_path,
            image_size=config.image_size,
            batch_size=config.batch_size,
            epochs=config.epochs,
            learning_rate=float(cand["learning_rate"]),
            lr_decay=config.lr_decay,
            hidden_dims=tuple(cand["hidden_dims"]),
            activation=str(cand["activation"]),
            l2_lambda=float(cand["l2_lambda"]),
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
            seed=config.seed + idx,
            run_test_after_train=False,
        )
        trial_result = train_model(train_cfg)

        item = {
            "trial": idx,
            "learning_rate": float(cand["learning_rate"]),
            "l2_lambda": float(cand["l2_lambda"]),
            "hidden_dims": list(cand["hidden_dims"]),
            "activation": str(cand["activation"]),
            "best_val_acc": float(trial_result["best_val_acc"]),
            "best_val_loss": float(trial_result["best_val_loss"]),
            "checkpoint_path": str(trial_result["checkpoint_path"]),
            "output_dir": str(trial_result["output_dir"]),
        }
        results.append(item)

    results.sort(key=lambda x: x["best_val_acc"], reverse=True)

    save_json(
        os.path.join(config.output_dir, "search_results.json"),
        {
            "mode": mode,
            "num_trials": len(results),
            "results": results,
        },
    )

    csv_path = os.path.join(config.output_dir, "search_results.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "trial",
                "learning_rate",
                "l2_lambda",
                "hidden_dims",
                "activation",
                "best_val_acc",
                "best_val_loss",
                "checkpoint_path",
                "output_dir",
            ],
        )
        writer.writeheader()
        for row in results:
            row_copy = dict(row)
            row_copy["hidden_dims"] = "-".join(str(v) for v in row_copy["hidden_dims"])
            writer.writerow(row_copy)

    best = results[0] if results else {}
    summary = {
        "best": best,
        "results": results,
        "csv_path": csv_path,
    }
    save_json(os.path.join(config.output_dir, "search_summary.json"), summary)
    return summary
