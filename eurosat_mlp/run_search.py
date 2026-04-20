from __future__ import annotations

import argparse
import os
from typing import List, Tuple

from src.hparam_search import SearchConfig, run_search


def _parse_float_list(text: str) -> tuple[float, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return tuple(float(p) for p in parts)


def _parse_str_list(text: str) -> tuple[str, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return tuple(parts)


def _parse_hidden_list(text: str) -> tuple[tuple[int, int], ...]:
    groups = [g.strip() for g in text.split(",") if g.strip()]
    values: List[Tuple[int, int]] = []
    for g in groups:
        if "-" not in g:
            raise ValueError(f"Invalid hidden dims format: {g}. Use e.g. 512-256")
        a, b = g.split("-", 1)
        values.append((int(a), int(b)))
    return tuple(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grid/Random hyperparameter search for EuroSAT MLP")

    default_data_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "EuroSAT_RGB"))
    default_output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "outputs", "search"))

    parser.add_argument("--data-root", type=str, default=default_data_root)
    parser.add_argument("--output-dir", type=str, default=default_output_dir)
    parser.add_argument("--split-path", type=str, default="")

    parser.add_argument("--mode", type=str, default="grid", choices=["grid", "random"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-decay", type=float, default=0.95)

    parser.add_argument("--lr-values", type=str, default="0.1,0.05,0.01")
    parser.add_argument("--l2-values", type=str, default="0,1e-4,1e-3")
    parser.add_argument("--hidden-values", type=str, default="512-256,256-128,1024-512")
    parser.add_argument("--activations", type=str, default="relu,tanh")
    parser.add_argument("--random-trials", type=int, default=10)

    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    split_path = args.split_path or os.path.join(args.output_dir, "split.json")

    config = SearchConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        split_path=split_path,
        mode=args.mode,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        lr_decay=args.lr_decay,
        lr_values=_parse_float_list(args.lr_values),
        l2_values=_parse_float_list(args.l2_values),
        hidden_values=_parse_hidden_list(args.hidden_values),
        activations=_parse_str_list(args.activations),
        random_trials=args.random_trials,
    )

    summary = run_search(config)

    print("=== Hyperparameter Search Finished ===")
    best = summary.get("best", {})
    if best:
        print(f"Best Val Acc: {best['best_val_acc']:.4f}")
        print(f"Best Config: lr={best['learning_rate']}, l2={best['l2_lambda']}, hidden={best['hidden_dims']}, act={best['activation']}")
        print(f"Best Checkpoint: {best['checkpoint_path']}")
    print(f"Search CSV: {summary['csv_path']}")


if __name__ == "__main__":
    main()
