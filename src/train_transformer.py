"""Pipeline de Treinamento e Avaliação do `PoseTransformerEncoder` (P1 - Matheus).

Projetado para rodar de forma idêntica no `BioPose_Notebook.ipynb` e no Worker do
Google Colab Pro (com AMP FP16 automático em GPU T4, warmup linear + cosine decay,
gradient clipping e early stopping por Macro-F1 de validação).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.architectures import (
    BasePoseClassifier,
    PoseTransformerEncoder,
    save_model_checkpoint,
)
from src.pose_extractor import (
    CLASS_NAMES,
    DEFAULT_SEQ_LEN,
    NUM_CLASSES,
    NUM_FEATURES,
    BioPoseWindowDataset,
)


def set_global_seed(seed: int = 42) -> None:
    """Fixa sementes de Python, NumPy e PyTorch para comparação justa entre os 3 modelos."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TransformerTrainConfig:
    """Hiperparâmetros padrão do `PoseTransformerEncoder` (P1)."""

    seq_len: int = DEFAULT_SEQ_LEN
    num_features: int = NUM_FEATURES
    num_classes: int = NUM_CLASSES
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.15
    batch_size: int = 32
    epochs: int = 45
    lr: float = 8e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 4
    grad_clip_norm: float = 1.0
    label_smoothing: float = 0.05
    early_stopping_patience: int = 10
    use_amp_fp16: bool = True
    seed: int = 42


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Calcula Acurácia, Macro-F1, F1 por classe e Matriz de Confusão sem dependências extras."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.size == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class_f1": {name: 0.0 for name in CLASS_NAMES[:num_classes]},
            "confusion_matrix": np.zeros((num_classes, num_classes), dtype=np.int64).tolist(),
        }

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_val, p_val in zip(y_t, y_p, strict=False):
        if 0 <= t_val < num_classes and 0 <= p_val < num_classes:
            cm[t_val, p_val] += 1

    accuracy = float(np.trace(cm) / max(1, y_t.size))
    f1_scores: list[float] = []
    per_class_f1: dict[str, float] = {}
    present_f1: list[float] = []

    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        denom = 2.0 * tp + fp + fn
        f1_c = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_scores.append(f1_c)
        cls_name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"class_{c}"
        per_class_f1[cls_name] = round(f1_c, 4)
        if support > 0:
            present_f1.append(f1_c)

    macro_f1 = float(np.mean(present_f1 if present_f1 else f1_scores))
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }


def compute_balanced_class_weights(
    y_train: torch.Tensor,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Calcula pesos inversamente proporcionais à frequência de cada classe no treino."""
    counts = torch.bincount(y_train.long(), minlength=num_classes).float()
    present = counts > 0
    weights = torch.ones(num_classes, dtype=torch.float32)
    if torch.any(present):
        total = counts[present].sum()
        num_present = float(present.sum().item())
        weights[present] = total / (num_present * counts[present])
        weights = weights / weights[present].mean().clamp(min=1e-6)
    return weights


@torch.no_grad()
def evaluate_pose_model(
    model: BasePoseClassifier,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Avalia qualquer `BasePoseClassifier` (`MLP`, `BiGRU` ou `PoseTransformer`) em um DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    for batch_x, batch_y in loader:
        bx = batch_x.to(device, non_blocking=True)
        by = batch_y.to(device, non_blocking=True)
        logits = model(bx)
        loss = criterion(logits, by)

        bs = int(by.shape[0])
        total_loss += float(loss.item()) * bs
        total_samples += bs
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
        targets_all.append(by.cpu().numpy())

    y_true = np.concatenate(targets_all, axis=0) if targets_all else np.zeros((0,), dtype=np.int64)
    y_pred = np.concatenate(preds_all, axis=0) if preds_all else np.zeros((0,), dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=model.num_classes)
    metrics["loss"] = round(total_loss / max(1, total_samples), 4)
    return metrics


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> LambdaLR:
    def lr_lambda(current_epoch: int) -> float:
        if current_epoch < warmup_epochs:
            return float(current_epoch + 1) / float(max(1, warmup_epochs))
        progress = float(current_epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs)
        )
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_pose_transformer(
    dataset_payload: dict[str, Any],
    config: TransformerTrainConfig | None = None,
    checkpoint_path: str | Path | None = None,
    train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Treina o `PoseTransformerEncoder` (P1) respeitando o split sem vazamento do dataset."""
    cfg = config or TransformerTrainConfig()
    set_global_seed(cfg.seed)

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = bool(cfg.use_amp_fp16 and target_device.type == "cuda")

    x_all: torch.Tensor = dataset_payload["X"]
    y_all: torch.Tensor = dataset_payload["y"]
    splits: dict[str, list[int]] = dataset_payload["splits"]

    cfg.seq_len = int(x_all.shape[1])
    cfg.num_features = int(x_all.shape[2])

    train_ds = BioPoseWindowDataset(
        x_all,
        y_all,
        indices=splits["train"],
        transform=train_transform,
    )
    val_indices = splits["val"] if splits.get("val") else splits["train"]
    val_ds = BioPoseWindowDataset(x_all, y_all, indices=val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        pin_memory=(target_device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        pin_memory=(target_device.type == "cuda"),
    )

    model = PoseTransformerEncoder(
        num_features=cfg.num_features,
        num_classes=cfg.num_classes,
        seq_len=cfg.seq_len,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
    ).to(target_device)

    class_weights = compute_balanced_class_weights(train_ds.y, num_classes=cfg.num_classes).to(
        target_device
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=cfg.epochs,
        warmup_epochs=cfg.warmup_epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }
    best_val_f1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            bx = batch_x.to(target_device, non_blocking=True)
            by = batch_y.to(target_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(bx)
                loss = criterion(logits, by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = int(by.shape[0])
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=-1) == by).sum().item())
            total += bs

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)
        val_metrics = evaluate_pose_model(model, val_loader, criterion, target_device)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))
        history["lr"].append(round(current_lr, 6))

        if float(val_metrics["macro_f1"]) > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = val_metrics
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    saved_path: Path | None = None
    if checkpoint_path is not None:
        saved_path = save_model_checkpoint(
            model,
            output_path=checkpoint_path,
            extra_metadata={
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "val_metrics": best_val_metrics,
                "train_config": asdict(cfg),
                "history": history,
            },
        )

    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "val_metrics": best_val_metrics,
        "history": history,
        "checkpoint_path": str(saved_path) if saved_path is not None else None,
        "trainable_params": model.count_trainable_parameters(),
    }
