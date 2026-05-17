from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run assignment experiments automatically after baseline")
    parser.add_argument("--data-root", type=str, default=".")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--wait-run-name", type=str, default="baseline_resnet18_pretrained")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_train_if_needed(python_exec: str, output_dir: Path, run_name: str, extra_args: list[str]) -> None:
    result_file = output_dir / f"{run_name}_result.json"
    if result_file.exists():
        print(f"Skip existing run: {run_name}", flush=True)
        return

    cmd = [
        python_exec,
        "-m",
        "scripts.train_experiment",
        "--data-root",
        args.data_root,
        "--output-dir",
        str(output_dir),
        "--run-name",
        run_name,
    ] + extra_args
    run_cmd(cmd)


def wait_for_baseline(output_dir: Path, run_name: str, poll_seconds: int) -> None:
    target = output_dir / f"{run_name}_result.json"
    while not target.exists():
        print(f"Waiting for baseline result: {target}", flush=True)
        time.sleep(poll_seconds)
    print(f"Detected baseline completion: {target}", flush=True)


if __name__ == "__main__":
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    python_exec = sys.executable

    # 1) Wait for baseline completion
    wait_for_baseline(output_dir, args.wait_run_name, args.poll_seconds)

    # 2) Hyperparameter analysis
    sweep_cmd = [
        python_exec,
        "-m",
        "scripts.hparam_sweep",
        "--data-root",
        args.data_root,
        "--output-dir",
        str(output_dir),
        "--model",
        args.model,
        "--epochs-list",
        "15",
        "25",
        "35",
        "50",
        "--backbone-lr-list",
        "5e-5",
        "1e-4",
        "2e-4",
        "--head-lr-list",
        "5e-4",
        "1e-3",
        "2e-3",
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
    ]
    run_cmd(sweep_cmd)

    # 3) Pretraining ablation
    run_train_if_needed(
        python_exec,
        output_dir,
        "ablation_pretrained_resnet18",
        [
            "--model",
            args.model,
            "--pretrained",
            "--attention",
            "none",
            "--epochs",
            "25",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--backbone-lr",
            "1e-4",
            "--head-lr",
            "1e-3",
        ],
    )

    run_train_if_needed(
        python_exec,
        output_dir,
        "ablation_scratch_resnet18",
        [
            "--model",
            args.model,
            "--no-pretrained",
            "--attention",
            "none",
            "--epochs",
            "25",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--head-lr",
            "1e-3",
        ],
    )

    # 4) Attention experiments
    run_train_if_needed(
        python_exec,
        output_dir,
        "attn_se_resnet18",
        [
            "--model",
            args.model,
            "--pretrained",
            "--attention",
            "se",
            "--epochs",
            "25",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--backbone-lr",
            "1e-4",
            "--head-lr",
            "1e-3",
        ],
    )

    run_train_if_needed(
        python_exec,
        output_dir,
        "attn_cbam_resnet18",
        [
            "--model",
            args.model,
            "--pretrained",
            "--attention",
            "cbam",
            "--epochs",
            "25",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--backbone-lr",
            "1e-4",
            "--head-lr",
            "1e-3",
        ],
    )

    # Optional lightweight transformer
    run_train_if_needed(
        python_exec,
        output_dir,
        "vit_tiny_pretrained",
        [
            "--model",
            "vit_tiny",
            "--pretrained",
            "--attention",
            "none",
            "--epochs",
            "25",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--backbone-lr",
            "1e-4",
            "--head-lr",
            "1e-3",
        ],
    )

    run_train_if_needed(
        python_exec,
        output_dir,
        "swin_t_pretrained",
        [
            "--model",
            "swin_t",
            "--pretrained",
            "--attention",
            "none",
            "--epochs",
            "25",
            "--batch-size",
            str(args.batch_size),
            "--num-workers",
            str(args.num_workers),
            "--backbone-lr",
            "1e-4",
            "--head-lr",
            "1e-3",
        ],
    )

    # 5) Aggregate summary
    run_cmd(
        [
            python_exec,
            "-m",
            "scripts.compare_results",
            "--results-dir",
            str(output_dir),
            "--output-csv",
            str(output_dir / "summary.csv"),
        ]
    )

    print("All assignment experiments finished.", flush=True)
