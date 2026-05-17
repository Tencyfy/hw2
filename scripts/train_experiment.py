from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.dataset import build_dataloaders
from src.models import build_model
from src.trainer import train_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, pretrained: bool, backbone_lr: float, head_lr: float, weight_decay: float):
    head_params = []
    backbone_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fc") or ".head." in name or name.startswith("head"):
            head_params.append(p)
        else:
            backbone_params.append(p)

    if pretrained:
        param_groups = [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ]
    else:
        all_params = [p for p in model.parameters() if p.requires_grad]
        param_groups = [{"params": all_params, "lr": head_lr}]

    optimizer = AdamW(param_groups, weight_decay=weight_decay)
    return optimizer


def parse_args():
    parser = argparse.ArgumentParser(description="Train Oxford Flowers 102 experiments")
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--run-name", type=str, required=True)

    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34", "vit_tiny", "swin_t"])
    parser.add_argument("--attention", type=str, default="none", choices=["none", "se", "cbam"])
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=True)

    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")

    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return torch.device("cuda")

    # auto mode: prefer CUDA only if available and architecture is supported by current build.
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        sm_tag = f"sm_{cap[0]}{cap[1]}"
        arch_list = torch.cuda.get_arch_list()
        if sm_tag in arch_list:
            return torch.device("cuda")
        print(
            f"CUDA device capability {sm_tag} not supported by current PyTorch build "
            f"({arch_list}). Falling back to CPU."
        )

    return torch.device("cpu")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    train_loader, val_loader, test_loader = build_dataloaders(
        root_dir=args.data_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    attention = None if args.attention == "none" else args.attention
    model_build = build_model(
        model_name=args.model,
        num_classes=102,
        pretrained=args.pretrained,
        attention=attention,
    )

    model = model_build.model.to(device)
    optimizer = build_optimizer(
        model=model,
        pretrained=args.pretrained,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    metadata = {
        "model_name": args.model,
        "pretrained": args.pretrained,
        "attention": args.attention,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
    }

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=args.epochs,
        output_dir=args.output_dir,
        run_name=args.run_name,
        metadata=metadata,
    )

    result_file = Path(args.output_dir) / f"{args.run_name}_result.json"
    with result_file.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)


if __name__ == "__main__":
    main()
