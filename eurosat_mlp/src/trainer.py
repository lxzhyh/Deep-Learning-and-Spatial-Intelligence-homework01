from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from .autograd import Tensor
from .data import BatchIterator, DataSplit, compute_channel_stats, load_split, save_split, scan_dataset, stratified_split
from .io_utils import ensure_dir, load_json, save_checkpoint, save_json
from .losses import l2_regularization, softmax_cross_entropy
from .metrics import accuracy_score, confusion_matrix
from .model import MLP3Layer
from .optim import SGD
from .visualization import (
    plot_confusion_matrix,
    plot_first_layer_weights,
    plot_misclassified_samples,
    plot_training_curves,
)


@dataclass
class TrainConfig:
    data_root: str
    output_dir: str
    split_path: str
    image_size: int = 64
    batch_size: int = 128
    epochs: int = 30
    learning_rate: float = 0.05
    lr_decay: float = 0.95
    hidden_dims: tuple[int, int] = (512, 256)
    activation: str = "relu"
    l2_lambda: float = 1e-4
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    max_stats_samples: int = 4000
    run_test_after_train: bool = True


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def _prepare_split(config: TrainConfig) -> DataSplit:
    if os.path.exists(config.split_path):
        return load_split(config.split_path)

    class_names, samples = scan_dataset(config.data_root)
    split = stratified_split(
        class_names=class_names,
        samples=samples,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.seed,
    )
    ensure_dir(os.path.dirname(config.split_path) or ".")
    save_split(split, config.split_path)
    return split


def _compute_or_load_stats(config: TrainConfig, split: DataSplit) -> tuple[np.ndarray, np.ndarray]:
    stats_path = os.path.join(config.output_dir, "normalization_stats.npz")
    if os.path.exists(stats_path):
        stats = np.load(stats_path)
        return stats["mean"], stats["std"]

    mean, std = compute_channel_stats(
        split.train,
        image_size=config.image_size,
        seed=config.seed,
        max_samples=config.max_stats_samples,
    )
    np.savez_compressed(stats_path, mean=mean, std=std)
    return mean, std


def _eval_model(
    model: MLP3Layer,
    iterator: BatchIterator,
    num_classes: int,
    l2_lambda: float,
) -> Dict[str, Any]:
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    total_loss = 0.0
    total_count = 0

    for x, y in iterator:
        logits = model(Tensor(x, requires_grad=False))
        ce = softmax_cross_entropy(logits, y)
        loss = ce
        if l2_lambda > 0:
            loss = ce + (l2_lambda * l2_regularization(model.parameters()))

        preds = np.argmax(logits.data, axis=1)

        batch_size = y.shape[0]
        total_loss += float(loss.data) * batch_size
        total_count += batch_size
        all_true.append(y)
        all_pred.append(preds)

    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.int64)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": acc,
        "y_true": y_true,
        "y_pred": y_pred,
        "cm": cm,
    }


def _collect_misclassified_records(
    model: MLP3Layer,
    iterator: BatchIterator,
    class_names: Sequence[str],
    max_items: int = 32,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []

    for x, y, paths in iterator:
        logits = model(Tensor(x, requires_grad=False))
        preds = np.argmax(logits.data, axis=1)

        for i in range(len(y)):
            if int(preds[i]) == int(y[i]):
                continue
            records.append(
                {
                    "path": paths[i],
                    "true_name": class_names[int(y[i])],
                    "pred_name": class_names[int(preds[i])],
                }
            )
            if len(records) >= max_items:
                return records

    return records


def _train_one_epoch(
    model: MLP3Layer,
    optimizer: SGD,
    iterator: BatchIterator,
    l2_lambda: float,
) -> Dict[str, float]:
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    total_loss = 0.0
    total_count = 0

    for x, y in iterator:
        optimizer.zero_grad()

        logits = model(Tensor(x, requires_grad=False))
        ce = softmax_cross_entropy(logits, y)
        loss = ce
        if l2_lambda > 0:
            loss = ce + (l2_lambda * l2_regularization(model.parameters()))

        loss.backward()
        optimizer.step()

        preds = np.argmax(logits.data, axis=1)
        batch_size = y.shape[0]

        total_loss += float(loss.data) * batch_size
        total_count += batch_size
        all_true.append(y)
        all_pred.append(preds)

    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.int64)

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": accuracy_score(y_true, y_pred),
    }


def _config_to_serializable(config: TrainConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["hidden_dims"] = list(config.hidden_dims)
    return payload


def train_model(config: TrainConfig) -> Dict[str, Any]:
    np.random.seed(config.seed)
    ensure_dir(config.output_dir)

    split = _prepare_split(config)
    mean, std = _compute_or_load_stats(config, split)

    num_classes = len(split.class_names)
    input_dim = config.image_size * config.image_size * 3

    model = MLP3Layer(
        input_dim=input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=num_classes,
        activation=config.activation,
    )
    optimizer = SGD(model.parameters(), lr=config.learning_rate)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = -1.0
    checkpoint_path = os.path.join(config.output_dir, "best_model.npz")

    current_lr = config.learning_rate
    for epoch in range(1, config.epochs + 1):
        train_loader = BatchIterator(
            split.train,
            batch_size=config.batch_size,
            image_size=config.image_size,
            mean=mean,
            std=std,
            flatten=True,
            shuffle=True,
            seed=config.seed + epoch,
            return_paths=False,
        )
        val_loader = BatchIterator(
            split.val,
            batch_size=config.batch_size,
            image_size=config.image_size,
            mean=mean,
            std=std,
            flatten=True,
            shuffle=False,
            seed=config.seed,
            return_paths=False,
        )

        train_result = _train_one_epoch(model, optimizer, train_loader, config.l2_lambda)
        val_result = _eval_model(model, val_loader, num_classes, config.l2_lambda)

        history["train_loss"].append(float(train_result["loss"]))
        history["val_loss"].append(float(val_result["loss"]))
        history["train_acc"].append(float(train_result["acc"]))
        history["val_acc"].append(float(val_result["acc"]))
        history["lr"].append(float(current_lr))

        print(
            f"Epoch {epoch:03d}/{config.epochs} | "
            f"lr={current_lr:.6f} | "
            f"train_loss={train_result['loss']:.4f} train_acc={train_result['acc']:.4f} | "
            f"val_loss={val_result['loss']:.4f} val_acc={val_result['acc']:.4f}"
        )

        if float(val_result["acc"]) > best_val_acc:
            best_val_acc = float(val_result["acc"])
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                state_dict=model.state_dict(),
                class_names=split.class_names,
                mean=mean,
                std=std,
                config=_config_to_serializable(config),
                epoch=epoch,
                val_acc=best_val_acc,
            )

        current_lr = current_lr * config.lr_decay
        optimizer.set_lr(current_lr)

    save_json(os.path.join(config.output_dir, "history.json"), history)
    plot_training_curves(history, os.path.join(config.output_dir, "training_curves.png"))

    best_ckpt = np.load(checkpoint_path, allow_pickle=False)
    state = {
        key.split("state::", 1)[1]: best_ckpt[key]
        for key in best_ckpt.files
        if key.startswith("state::")
    }
    model.load_state_dict(state)

    val_loader = BatchIterator(
        split.val,
        batch_size=config.batch_size,
        image_size=config.image_size,
        mean=mean,
        std=std,
        flatten=True,
        shuffle=False,
        seed=config.seed,
        return_paths=False,
    )
    best_val_result = _eval_model(model, val_loader, num_classes, config.l2_lambda)

    result: Dict[str, Any] = {
        "best_val_acc": float(best_val_result["acc"]),
        "best_val_loss": float(best_val_result["loss"]),
        "checkpoint_path": checkpoint_path,
        "split_path": config.split_path,
        "output_dir": config.output_dir,
    }

    if config.run_test_after_train:
        test_loader = BatchIterator(
            split.test,
            batch_size=config.batch_size,
            image_size=config.image_size,
            mean=mean,
            std=std,
            flatten=True,
            shuffle=False,
            seed=config.seed,
            return_paths=False,
        )
        test_result = _eval_model(model, test_loader, num_classes, config.l2_lambda)
        test_cm = test_result["cm"]

        np.save(os.path.join(config.output_dir, "test_confusion_matrix.npy"), test_cm)
        np.savetxt(
            os.path.join(config.output_dir, "test_confusion_matrix.csv"),
            test_cm,
            fmt="%d",
            delimiter=",",
        )

        plot_confusion_matrix(
            test_cm,
            split.class_names,
            os.path.join(config.output_dir, "test_confusion_matrix.png"),
        )
        plot_first_layer_weights(
            model.fc1.weight.data,
            image_size=config.image_size,
            out_path=os.path.join(config.output_dir, "first_layer_weights.png"),
            max_filters=64,
        )

        test_loader_with_paths = BatchIterator(
            split.test,
            batch_size=config.batch_size,
            image_size=config.image_size,
            mean=mean,
            std=std,
            flatten=True,
            shuffle=False,
            seed=config.seed,
            return_paths=True,
        )
        misclassified = _collect_misclassified_records(
            model,
            test_loader_with_paths,
            class_names=split.class_names,
            max_items=32,
        )
        save_json(os.path.join(config.output_dir, "misclassified_samples.json"), {"items": misclassified})
        plot_misclassified_samples(
            misclassified,
            out_path=os.path.join(config.output_dir, "misclassified_samples.png"),
            max_items=16,
        )

        result.update(
            {
                "test_acc": float(test_result["acc"]),
                "test_loss": float(test_result["loss"]),
            }
        )

    save_json(os.path.join(config.output_dir, "summary.json"), result)
    return result


def evaluate_checkpoint(
    checkpoint_path: str,
    data_root: str,
    split_path: str,
    output_dir: str,
    batch_size: int = 128,
) -> Dict[str, Any]:
    ensure_dir(output_dir)

    from .io_utils import load_checkpoint

    ckpt = load_checkpoint(checkpoint_path)
    meta = ckpt["meta"]
    config = meta["config"]

    split = load_split(split_path)
    class_names = split.class_names

    image_size = int(config["image_size"])
    hidden_dims = tuple(int(v) for v in config["hidden_dims"])
    activation = str(config["activation"])

    model = MLP3Layer(
        input_dim=image_size * image_size * 3,
        hidden_dims=hidden_dims,
        num_classes=len(class_names),
        activation=activation,
    )
    model.load_state_dict(ckpt["state_dict"])

    test_loader = BatchIterator(
        split.test,
        batch_size=batch_size,
        image_size=image_size,
        mean=ckpt["mean"],
        std=ckpt["std"],
        flatten=True,
        shuffle=False,
        seed=int(config.get("seed", 42)),
        return_paths=False,
    )
    test_result = _eval_model(model, test_loader, len(class_names), l2_lambda=float(config.get("l2_lambda", 0.0)))

    cm = test_result["cm"]
    np.save(os.path.join(output_dir, "test_confusion_matrix.npy"), cm)
    np.savetxt(os.path.join(output_dir, "test_confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    plot_confusion_matrix(cm, class_names, os.path.join(output_dir, "test_confusion_matrix.png"))

    summary = {
        "checkpoint_path": checkpoint_path,
        "split_path": split_path,
        "test_acc": float(test_result["acc"]),
        "test_loss": float(test_result["loss"]),
        "classes": class_names,
        "confusion_matrix": cm.tolist(),
    }
    save_json(os.path.join(output_dir, "test_summary.json"), summary)
    return summary
