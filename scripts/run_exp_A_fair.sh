#!/bin/bash
# 实验 A：公平对比训练脚本（150 epochs）
# 所有模型训练相同轮次，确保公平性

set -e

BASE_DIR="/home/yannayanna/projects/llie_benchmark"
cd "$BASE_DIR"

echo "=========================================="
echo "实验 A：公平对比训练（150 epochs）"
echo "=========================================="
echo ""
echo "训练设置:"
echo "  - 训练集：LOLv1 (435 张)"
echo "  - Batch size: 16"
echo "  - Crop size: 256×256"
echo "  - 迭代次数：4,000 iters"
echo "  - 训练轮次：~150 epochs"
echo "  - 学习率：1e-4"
echo ""
echo "预计时间：每模型 ~25-40 分钟，总计 ~2-3 小时"
echo ""
echo "=========================================="
echo "开始训练"
echo "=========================================="
echo ""

# Zero-DCE++
echo "【1/4】Zero-DCE++"
python scripts/train.py \
    --config configs/baselines/zerodcepp_lolv1_fair.yaml
echo ""

# SCI
echo "【2/4】SCI"
python scripts/train.py \
    --config configs/baselines/sci_lolv1_fair.yaml
echo ""

# RUAS
echo "【3/4】RUAS"
python scripts/train.py \
    --config configs/baselines/ruas_lolv1_fair.yaml
echo ""

# Retinex-Net
echo "【4/4】Retinex-Net"
python scripts/train.py \
    --config configs/baselines/retinexnet_lolv1_fair.yaml
echo ""

echo "=========================================="
echo "✓ 实验 A 公平对比训练完成！"
echo "输出目录：runs/A_cross_domain_fair/"
echo "=========================================="
