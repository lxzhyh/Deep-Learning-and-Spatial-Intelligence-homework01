from __future__ import annotations

import argparse
import os

from src.trainer import evaluate_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained EuroSAT MLP checkpoint")
    default_ckpt = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "outputs", "train_baseline", "best_model.npz")
    )

    parser.add_argument("--checkpoint", type=str, default=default_ckpt)
    parser.add_argument("--data-root", type=str, default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "EuroSAT_RGB")))
    parser.add_argument("--split-path", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=128)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    checkpoint_dir = os.path.dirname(args.checkpoint)
    split_path = args.split_path or os.path.join(checkpoint_dir, "split.json")
    output_dir = args.output_dir or os.path.join(checkpoint_dir, "test_eval")

    summary = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        split_path=split_path,
        output_dir=output_dir,
        batch_size=args.batch_size,
    )

    print("=== Test Evaluation Finished ===")
    print(f"Test Acc: {summary['test_acc']:.4f}")
    print(f"Test Loss: {summary['test_loss']:.4f}")
    print("Confusion Matrix:")
    for row in summary["confusion_matrix"]:
        print(" ".join(str(int(v)) for v in row))
    print(f"Output Dir: {output_dir}")


if __name__ == "__main__":
    main()
