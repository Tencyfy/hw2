# Assignment 2 - Oxford 102 Flowers

This project implements the full workflow required in the homework:

1. Baseline finetuning (ResNet-18/34 with pretrained ImageNet weights)
2. Hyperparameter analysis (epochs and learning-rate combinations)
3. Pretraining ablation (pretrained vs random initialization)
4. Attention/transformer experiments (SE/CBAM/ViT/Swin)

## 1) Install dependencies

Use the `project` conda environment, then install requirements:

```bash
pip install -r requirements.txt
```

## 2) Baseline experiment (pretrained finetune)

Recommended baseline command:

```bash
python -m scripts.train_experiment \
  --data-root . \
  --output-dir results \
  --run-name baseline_resnet18_pretrained \
  --model resnet18 \
  --pretrained \
  --attention none \
  --epochs 25 \
  --batch-size 32 \
  --backbone-lr 1e-4 \
  --head-lr 1e-3
```

## 3) Hyperparameter analysis

Run combinations of epochs/backbone-lr/head-lr:

```bash
python -m scripts.hparam_sweep \
  --data-root . \
  --output-dir results \
  --model resnet18 \
  --epochs-list 15 25 35 \
  --backbone-lr-list 5e-5 1e-4 2e-4 \
  --head-lr-list 5e-4 1e-3 2e-3
```

## 4) Pretraining ablation

Pretrained run:

```bash
python -m scripts.train_experiment \
  --data-root . \
  --output-dir results \
  --run-name ablation_pretrained_resnet18 \
  --model resnet18 \
  --pretrained \
  --attention none \
  --epochs 25 \
  --batch-size 32 \
  --backbone-lr 1e-4 \
  --head-lr 1e-3
```

Random initialization run:

```bash
python -m scripts.train_experiment \
  --data-root . \
  --output-dir results \
  --run-name ablation_scratch_resnet18 \
  --model resnet18 \
  --no-pretrained \
  --attention none \
  --epochs 25 \
  --batch-size 32 \
  --head-lr 1e-3
```

## 5) Attention mechanism experiments

ResNet18 + SE:

```bash
python -m scripts.train_experiment \
  --data-root . \
  --output-dir results \
  --run-name attn_se_resnet18 \
  --model resnet18 \
  --pretrained \
  --attention se \
  --epochs 25 \
  --batch-size 32 \
  --backbone-lr 1e-4 \
  --head-lr 1e-3
```

ResNet18 + CBAM:

```bash
python -m scripts.train_experiment \
  --data-root . \
  --output-dir results \
  --run-name attn_cbam_resnet18 \
  --model resnet18 \
  --pretrained \
  --attention cbam \
  --epochs 25 \
  --batch-size 32 \
  --backbone-lr 1e-4 \
  --head-lr 1e-3
```

Optional lightweight transformer baseline (ViT-Tiny):

```bash
python -m scripts.train_experiment \
  --data-root . \
  --output-dir results \
  --run-name vit_tiny_pretrained \
  --model vit_tiny \
  --pretrained \
  --attention none \
  --epochs 25 \
  --batch-size 32 \
  --backbone-lr 1e-4 \
  --head-lr 1e-3
```

## 6) Summarize all results

```bash
python -m scripts.compare_results --results-dir results --output-csv results/summary.csv
```

All per-run metrics are saved as:

- `results/*_history.json`
- `results/*_result.json`

Final ranking table is saved as:

- `results/summary.csv`

## Notes

- Labels are converted from 1-based to 0-based for cross entropy.
- Baseline finetuning uses smaller LR for backbone and larger LR for classifier head.
- If GPU memory is limited, lower batch size to 16.
