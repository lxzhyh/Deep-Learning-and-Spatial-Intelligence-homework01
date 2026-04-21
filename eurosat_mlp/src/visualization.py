from __future__ import annotations

import math
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_figure(fig: plt.Figure, out_path: str, dpi: int = 180) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def axes_grid(axes: plt.Axes | np.ndarray, rows: int) -> np.ndarray:
    if rows == 1:
        return np.array([axes])
    return np.asarray(axes)


def plot_training_curves(history: dict[str, list[float]], out_path: str) -> None:
    epochs = np.arange(1, len(history.get("train_loss", [])) + 1)
    if len(epochs) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="train_loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="val_loss", linewidth=2)
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train_acc", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="val_acc", linewidth=2)
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    save_figure(fig, out_path)


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix")

    threshold = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

    save_figure(fig, out_path)


def plot_first_layer_weights(
    first_layer_weight: np.ndarray,
    image_size: int,
    out_path: str,
    max_filters: int = 64,
) -> None:
    num_filters = min(first_layer_weight.shape[1], max_filters)
    cols = 8
    rows = int(math.ceil(num_filters / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes_grid(axes, rows)

    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")

        if idx >= num_filters:
            continue

        w = first_layer_weight[:, idx].reshape(image_size, image_size, 3)
        w_min, w_max = float(w.min()), float(w.max())
        w = (w - w_min) / (w_max - w_min + 1e-8)
        ax.imshow(w)
        ax.set_title(f"N{idx}", fontsize=8)

    fig.suptitle("First-Layer Weights as Spatial Patterns", fontsize=12)
    save_figure(fig, out_path)


def plot_misclassified_samples(
    records: Sequence[dict[str, str]],
    out_path: str,
    max_items: int = 16,
) -> None:
    if len(records) == 0:
        return

    records = list(records)[:max_items]
    cols = 4
    rows = int(math.ceil(len(records) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes_grid(axes, rows)

    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")

        if idx >= len(records):
            continue

        rec = records[idx]
        img = Image.open(rec["path"]).convert("RGB")
        ax.imshow(np.asarray(img))
        ax.set_title(f"T:{rec['true_name']}  P:{rec['pred_name']}", fontsize=9)

    fig.suptitle("Misclassified Test Samples", fontsize=12)
    save_figure(fig, out_path)
