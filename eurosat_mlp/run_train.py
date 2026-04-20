from __future__ import annotations

import argparse
import os

from src.trainer import TrainConfig, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train three-layer MLP on EuroSAT with custom autodiff")

    default_data_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "EuroSAT_RGB"))
    default_output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "outputs", "train_baseline"))

    parser.add_argument("--data-root", type=str, default=default_data_root)
    parser.add_argument("--output-dir", type=str, default=default_output_dir)
    parser.add_argument("--split-path", type=str, default="")

    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--lr-decay", type=float, default=0.95)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "sigmoid", "tanh"])
    parser.add_argument("--hidden-dims", type=int, nargs=2, default=[512, 256])
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-stats-samples", type=int, default=4000)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    split_path = args.split_path or os.path.join(args.output_dir, "split.json")

    config = TrainConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        split_path=split_path,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        lr_decay=args.lr_decay,
        hidden_dims=(args.hidden_dims[0], args.hidden_dims[1]),
        activation=args.activation,
        l2_lambda=args.l2,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        max_stats_samples=args.max_stats_samples,
        run_test_after_train=True,
    )

    result = train_model(config)

    print("=== Training Finished ===")
    print(f"Best Val Acc: {result['best_val_acc']:.4f}")
    if "test_acc" in result:
        print(f"Test Acc: {result['test_acc']:.4f}")
    print(f"Best Model: {result['checkpoint_path']}")
    print(f"Outputs: {result['output_dir']}")


if __name__ == "__main__":
    main()
