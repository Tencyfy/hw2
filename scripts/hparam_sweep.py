from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter sweep for pretrained baseline")
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    parser.add_argument("--epochs-list", type=int, nargs="+", default=[15, 25, 35, 50])
    parser.add_argument("--backbone-lr-list", type=float, nargs="+", default=[5e-5, 1e-4, 2e-4])
    parser.add_argument("--head-lr-list", type=float, nargs="+", default=[5e-4, 1e-3, 2e-3])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(args.epochs_list, args.backbone_lr_list, args.head_lr_list))
    print(f"Total runs: {len(combos)}")

    for idx, (epochs, backbone_lr, head_lr) in enumerate(combos, start=1):
        run_name = f"sweep_{args.model}_e{epochs}_blr{backbone_lr}_hlr{head_lr}".replace(".", "p")
        result_file = Path(args.output_dir) / f"{run_name}_result.json"
        if result_file.exists():
            print(f"[{idx}/{len(combos)}] Skip existing: {run_name}")
            continue

        cmd = [
            sys.executable,
            "-m",
            "scripts.train_experiment",
            "--data-root",
            args.data_root,
            "--output-dir",
            args.output_dir,
            "--run-name",
            run_name,
            "--model",
            args.model,
            "--pretrained",
            "--attention",
            "none",
            "--epochs",
            str(epochs),
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--backbone-lr",
            str(backbone_lr),
            "--head-lr",
            str(head_lr),
            "--device",
            args.device,
        ]
        print(f"[{idx}/{len(combos)}] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
