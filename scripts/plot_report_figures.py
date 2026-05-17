from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def load_history(run_name: str) -> pd.DataFrame:
    p = RESULTS / f"{run_name}_history.json"
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def line_baseline_vs_vit() -> None:
    baseline = load_history("baseline_resnet18_pretrained")
    vit = load_history("vit_tiny_pretrained")

    plt.figure(figsize=(8, 5))
    plt.plot(baseline["epoch"], baseline["val_acc"], label="ResNet18 Baseline", linewidth=2)
    plt.plot(vit["epoch"], vit["val_acc"], label="ViT-Tiny", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy Curve: Baseline vs ViT-Tiny")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "curve_baseline_vs_vit.png", dpi=180)
    plt.close()


def curve_baseline_loss_acc() -> None:
    baseline = load_history("baseline_resnet18_pretrained")

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(baseline["epoch"], baseline["train_loss"], label="train_loss", color="#4e79a7", linewidth=2)
    ax1.plot(baseline["epoch"], baseline["val_loss"], label="val_loss", color="#e15759", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(baseline["epoch"], baseline["val_acc"], label="val_acc", color="#59a14f", linewidth=2)
    ax2.set_ylabel("Validation Accuracy")

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right")
    plt.title("Baseline Curves: Train/Val Loss and Val Accuracy")
    plt.tight_layout()
    plt.savefig(FIGURES / "curve_baseline_loss_acc.png", dpi=180)
    plt.close()


def line_ablation() -> None:
    pre = load_history("ablation_pretrained_resnet18")
    scr = load_history("ablation_scratch_resnet18")

    plt.figure(figsize=(8, 5))
    plt.plot(pre["epoch"], pre["val_acc"], label="Pretrained", linewidth=2)
    plt.plot(scr["epoch"], scr["val_acc"], label="Scratch", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Ablation: Pretrained vs Scratch (ResNet18)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "curve_ablation_pretrain_vs_scratch.png", dpi=180)
    plt.close()


def bar_attention_and_models() -> None:
    summary = pd.read_csv(RESULTS / "summary.csv")
    targets = [
        "baseline_resnet18_pretrained",
        "attn_se_resnet18",
        "attn_cbam_resnet18",
        "vit_tiny_pretrained",
        "swin_t_pretrained",
    ]
    df = summary[summary["run_name"].isin(targets)].copy()
    order = targets
    df["run_name"] = pd.Categorical(df["run_name"], categories=order, ordered=True)
    df = df.sort_values("run_name")

    plt.figure(figsize=(9, 5))
    plt.bar(df["run_name"], df["test_acc"], color=["#4e79a7", "#59a14f", "#e15759", "#f28e2b", "#76b7b2"])
    plt.ylim(0.3, 1.0)
    plt.ylabel("Test Accuracy")
    plt.title("Model Comparison on Test Set")
    plt.xticks(rotation=20)
    for x, y in zip(df["run_name"], df["test_acc"]):
        plt.text(x, y + 0.01, f"{y:.4f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES / "bar_model_test_acc.png", dpi=180)
    plt.close()


def heatmap_hparams() -> None:
    summary = pd.read_csv(RESULTS / "summary.csv")
    sweep = summary[summary["run_name"].str.startswith("sweep_")].copy()
    subset = sweep[sweep["epochs"] == 50]

    pivot = subset.pivot_table(index="backbone_lr", columns="head_lr", values="test_acc", aggfunc="mean")
    pivot = pivot.sort_index().sort_index(axis=1)

    plt.figure(figsize=(7, 5))
    im = plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(im, label="Test Accuracy")
    plt.yticks(range(len(pivot.index)), [f"{v:.0e}" for v in pivot.index])
    plt.xticks(range(len(pivot.columns)), [f"{v:.0e}" for v in pivot.columns])
    plt.xlabel("Head LR")
    plt.ylabel("Backbone LR")
    plt.title("Hyperparameter Effect (Epochs=50)")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            plt.text(j, i, f"{pivot.values[i, j]:.4f}", ha="center", va="center", color="white", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES / "heatmap_hparams_epoch50.png", dpi=180)
    plt.close()


def curve_epoch50_all_combos_loss_acc() -> None:
    summary = pd.read_csv(RESULTS / "summary.csv")
    sweep = summary[summary["run_name"].str.startswith("sweep_")].copy()
    subset = sweep[sweep["epochs"] == 50].copy()
    if subset.empty:
        return

    subset = subset.sort_values(["backbone_lr", "head_lr"], ascending=[True, True]).reset_index(drop=True)

    fig, axes = plt.subplots(3, 3, figsize=(18, 14), sharex=True)
    axes = axes.flatten()

    for idx, row in subset.iterrows():
        if idx >= 9:
            break
        ax1 = axes[idx]
        run_name = str(row["run_name"])
        hist = load_history(run_name)

        l1 = ax1.plot(hist["epoch"], hist["train_loss"], label="train_loss", color="#4e79a7", linewidth=1.5)
        l2 = ax1.plot(hist["epoch"], hist["val_loss"], label="val_loss", color="#e15759", linewidth=1.5)
        ax1.grid(alpha=0.25)
        ax1.tick_params(axis="both", labelsize=8)

        ax2 = ax1.twinx()
        l3 = ax2.plot(hist["epoch"], hist["train_acc"], label="train_acc", color="#f28e2b", linewidth=1.2)
        l4 = ax2.plot(hist["epoch"], hist["val_acc"], label="val_acc", color="#59a14f", linewidth=1.2)
        ax2.tick_params(axis="y", labelsize=8)

        blr = float(row["backbone_lr"])
        hlr = float(row["head_lr"])
        ax1.set_title(f"blr={blr:.0e}, hlr={hlr:.0e}", fontsize=10)

        if idx % 3 == 0:
            ax1.set_ylabel("Loss", fontsize=9)
        if idx >= 6:
            ax1.set_xlabel("Epoch", fontsize=9)
        if idx % 3 == 2:
            ax2.set_ylabel("Accuracy", fontsize=9)

        if idx == 0:
            legend_lines = l1 + l2 + l3 + l4

    fig.suptitle("Epoch=50 All Hyperparameter Combinations: Train/Val Loss and Train/Val Accuracy", fontsize=14)
    fig.legend(legend_lines, [line.get_label() for line in legend_lines], loc="upper center", ncol=4, frameon=False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(FIGURES / "curve_epoch50_all_combos_loss_acc.png", dpi=180)
    plt.close()


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    curve_baseline_loss_acc()
    line_baseline_vs_vit()
    line_ablation()
    bar_attention_and_models()
    heatmap_hparams()
    curve_epoch50_all_combos_loss_acc()
    print("Saved figures to:", FIGURES)


if __name__ == "__main__":
    main()
