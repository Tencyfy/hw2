from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from torch.optim import Optimizer
from tqdm import tqdm


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


@dataclass
class ExperimentResult:
    run_name: str
    best_val_acc: float
    test_acc: float
    best_epoch: int
    model_name: str
    pretrained: bool
    attention: str
    epochs: int
    batch_size: int
    backbone_lr: float
    head_lr: float


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == labels).float().mean().item()


def run_epoch(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_correct += (torch.argmax(logits, dim=1) == labels).sum().item()
        total += bs

    avg_loss = running_loss / max(total, 1)
    avg_acc = running_correct / max(total, 1)
    return avg_loss, avg_acc


def evaluate(model: nn.Module, loader: Iterable, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        return run_epoch(model, loader, criterion, device, optimizer=None)


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    optimizer: Optimizer,
    scheduler,
    device: torch.device,
    epochs: int,
    output_dir: str | Path,
    run_name: str,
    metadata: dict,
) -> ExperimentResult:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    best_val_acc = -1.0
    best_epoch = -1
    history: list[EpochMetrics] = []
    best_ckpt = output_dir / f"{run_name}_best.pt"

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            scheduler.step()

        history.append(
            EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
            )
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "metadata": metadata}, best_ckpt)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    checkpoint = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(checkpoint["model"])
    _, test_acc = evaluate(model, test_loader, criterion, device)

    history_path = output_dir / f"{run_name}_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(h) for h in history], f, indent=2)

    result = ExperimentResult(
        run_name=run_name,
        best_val_acc=best_val_acc,
        test_acc=test_acc,
        best_epoch=best_epoch,
        model_name=metadata["model_name"],
        pretrained=metadata["pretrained"],
        attention=metadata["attention"],
        epochs=metadata["epochs"],
        batch_size=metadata["batch_size"],
        backbone_lr=metadata["backbone_lr"],
        head_lr=metadata["head_lr"],
    )

    result_path = output_dir / f"{run_name}_result.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)

    print(f"Best epoch: {best_epoch}, best val acc: {best_val_acc:.4f}, test acc: {test_acc:.4f}")
    return result
