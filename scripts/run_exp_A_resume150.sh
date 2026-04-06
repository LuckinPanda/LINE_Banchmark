#!/bin/bash
set -e
BASE_DIR="/home/yannayanna/projects/llie_benchmark"
cd "$BASE_DIR"
CKPT_BASE="runs/A_cross_domain_fair"
LOG_DIR="logs/train_resume_ep150"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "实验 A：150 epochs (4200 iters) - Resume 训练"
echo "$(date)"
echo "=========================================="

echo "[1/4] Retinex-Net (iter_500 -> 4200)"
python scripts/train.py \
    --config configs/baselines/retinexnet_lolv1_fair.yaml \
    --resume "$CKPT_BASE/retinexnet/LOLv1/seed0/bs16_crop256_iters4k/checkpoints/iter_500.pth" \
    2>&1 | tee "$LOG_DIR/retinexnet.log"
echo "✓ Retinex-Net done"

echo "[2/4] Zero-DCE++ (iter_4000 -> 4200)"
python scripts/train.py \
    --config configs/baselines/zerodcepp_lolv1_fair.yaml \
    --resume "$CKPT_BASE/Zero-DCE++/LOLv1/seed0/bs16_crop256_iters4k/checkpoints/final.pth" \
    2>&1 | tee "$LOG_DIR/zerodcepp.log"
echo "✓ Zero-DCE++ done"

echo "[3/4] SCI (iter_4000 -> 4200)"
python scripts/train.py \
    --config configs/baselines/sci_lolv1_fair.yaml \
    --resume "$CKPT_BASE/SCI/LOLv1/seed0/bs16_crop256_iters4k/checkpoints/final.pth" \
    2>&1 | tee "$LOG_DIR/sci.log"
echo "✓ SCI done"

echo "[4/4] RUAS (iter_4000 -> 4200)"
python scripts/train.py \
    --config configs/baselines/ruas_lolv1_fair.yaml \
    --resume "$CKPT_BASE/RUAS/LOLv1/seed0/bs16_crop256_iters4k/checkpoints/final.pth" \
    2>&1 | tee "$LOG_DIR/ruas.log"
echo "✓ RUAS done"

echo "=========================================="
echo "✓ 全部训练完成 - $(date)"
echo "=========================================="
