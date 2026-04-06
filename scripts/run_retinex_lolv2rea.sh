#!/bin/bash
# 使用LOLv2-Rea训练的URetinex-Net++模型进行推理
# 日期: 2025-03-12

set -e

CKPT_BASE="/home/yannayanna/projects/URetinex-Net-PLUS/model_ckpt_lolv2rea"
FUSION="${CKPT_BASE}/adjust/layers=[1, 2, 3]-stage=3-size=96-batch=4-naive_A--weight3_fusion-NetHigh:False-Loss:[rec-grad-spatial]-weights:[l_grad:1.0-l_spa:10.00_min_ratio:1.00].pth"

# 数据目录
LOW_DIR="/home/yannayanna/projects/llie_benchmark/data/LOLv2-Rea/Test/Low"
HIGH_DIR="/home/yannayanna/projects/llie_benchmark/data/LOLv2-Rea/Test/Normal"
SAVE_DIR="/home/yannayanna/projects/llie_benchmark/results/retinex_lolv2rea"

mkdir -p "$SAVE_DIR"

echo "=========================================="
echo "Running URetinex-Net++ inference (LOLv2-Rea trained)"
echo "=========================================="
echo "Fusion Model: $FUSION"
echo "Low Dir: $LOW_DIR"
echo "High Dir: $HIGH_DIR"
echo "Save Dir: $SAVE_DIR"
echo "=========================================="

cd /home/yannayanna/projects/llie_benchmark

python scripts/infer_retinex_lolv2rea.py \
    --gpu_id 0 \
    --fusion_model_A_path "$FUSION" \
    --low_dir "$LOW_DIR" \
    --high_dir "$HIGH_DIR" \
    --output_dir "$SAVE_DIR" \
    --ratio 5.0

echo "Inference complete! Results saved to: $SAVE_DIR"
