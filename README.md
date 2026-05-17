# Assignment 2 - Oxford 102 Flowers

## 项目简介

本项目用于完成 Oxford 102 Flowers 图像分类实验，覆盖以下任务：

1. Baseline：ResNet-18 预训练微调。
2. 超参数分析：不同 epoch 与学习率组合对比。
3. 预训练消融：pretrained vs scratch。
4. 结构对比：SE、CBAM、ViT-Tiny、Swin-T。

## 项目结构说明

### 代码层级结构图

```text
assignment2/
├─ src/                         # 训练核心逻辑层
│  ├─ dataset.py                # 数据读取与 train/val/test DataLoader 构建
│  ├─ models.py                 # 模型构建（ResNet/SE/CBAM/ViT/Swin）
│  ├─ trainer.py                # 训练循环、验证、best checkpoint 测试
│  └─ __init__.py
├─ scripts/                     # 实验执行与可视化层
│  ├─ train_experiment.py       # 单次实验入口（训练+验证+测试）
│  ├─ hparam_sweep.py           # 超参数批量实验
│  ├─ plot_report_figures.py    # 报告图绘制（loss/acc/热力图/柱状图）
│  └─ __init__.py
├─ requirements.txt             # 依赖列表
├─ .gitignore                   # 忽略规则
└─ README.md
```

### 核心模块用途

1. src/dataset.py：读取 setid.mat/imagelabels.mat，构建 train/val/test DataLoader。
2. src/models.py：构建 ResNet、注意力增强模型与 ViT/Swin，替换 102 类输出层。
3. src/trainer.py：训练与验证循环，按 best val checkpoint 进行最终测试。

### 核心脚本用途

1. scripts/train_experiment.py：单次实验入口。
2. scripts/hparam_sweep.py：超参数网格搜索。
3. scripts/plot_report_figures.py：生成报告图（曲线/热力图/柱状图）。

## 脚本使用说明

### 1) scripts/train_experiment.py

用途：运行一次完整训练（训练 + 验证 + 测试），并输出该实验的 history/result。

示例：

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

常用参数：

1. --model：resnet18 / resnet34 / vit_tiny / swin_t。
2. --pretrained 或 --no-pretrained：是否使用预训练权重。
3. --attention：none / se / cbam。
4. --device：auto / cpu / cuda。

### 2) scripts/hparam_sweep.py

用途：批量运行超参数组合实验（epoch、backbone lr、head lr）。

示例：

```bash
python -m scripts.hparam_sweep \
	--data-root . \
	--output-dir results \
	--model resnet18 \
	--epochs-list 15 25 35 50 \
	--backbone-lr-list 5e-5 1e-4 2e-4 \
	--head-lr-list 5e-4 1e-3 2e-3
```

输出：在 results 目录生成每个组合对应的 _history.json / _result.json / _best.pt。

### 3) scripts/plot_report_figures.py

用途：从 results 下已有结果文件自动绘制报告图。

示例：

```bash
python -m scripts.plot_report_figures
```

输出：在 figures 目录生成曲线图、柱状图、热力图及 epoch=50 组合子图。

说明：请先确保 results 中已有对应实验结果文件。

### 材料文件

1. requirements.txt
2. README.md
3. .gitignore
