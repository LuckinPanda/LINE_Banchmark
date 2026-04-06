#!/bin/bash
# ============================================================
# 实验 A 完整流水线
# 训练所有基线方法 + 推理 + 评测
# ============================================================

set -e
cd /home/yannayanna/projects/llie_benchmark

TOTAL_ITERS=4000  # 约 100 epochs (与 Ours 模型对齐)

echo "=============================================="
echo "LLIE Benchmark - Experiment A Pipeline"
echo "=============================================="

# ============================================================
# Phase 1: 训练所有基线 (LOLv2-Rea)
# ============================================================
echo ""
echo "[Phase 1] Training baselines on LOLv2-Rea..."

# RUAS (如果已训练则跳过)
RUAS_CKPT="runs/A_in_domain/RUAS/LOLv2-Rea/seed0/bs16_crop256_iters${TOTAL_ITERS//000/k}/checkpoints/final.pth"
if [ ! -f "$RUAS_CKPT" ]; then
    echo "Training RUAS..."
    python scripts/train.py --config configs/baselines/ruas_lolv2.yaml \
        --override train.total_iters=$TOTAL_ITERS
else
    echo "RUAS already trained, skipping..."
fi

# Zero-DCE++
ZERODCE_CKPT="runs/A_in_domain/Zero-DCE++/LOLv2-Rea/seed0/bs16_crop256_iters${TOTAL_ITERS//000/k}/checkpoints/final.pth"
if [ ! -f "$ZERODCE_CKPT" ]; then
    echo "Training Zero-DCE++..."
    python scripts/train.py --config configs/baselines/zerodcepp_lolv2.yaml \
        --override train.total_iters=$TOTAL_ITERS
else
    echo "Zero-DCE++ already trained, skipping..."
fi

# SCI
SCI_CKPT="runs/A_in_domain/SCI/LOLv2-Rea/seed0/bs16_crop256_iters${TOTAL_ITERS//000/k}/checkpoints/final.pth"
if [ ! -f "$SCI_CKPT" ]; then
    echo "Training SCI..."
    python scripts/train.py --config configs/baselines/sci_lolv2.yaml \
        --override train.total_iters=$TOTAL_ITERS
else
    echo "SCI already trained, skipping..."
fi

echo "[Phase 1] Training complete!"

# ============================================================
# Phase 2: 推理
# ============================================================
echo ""
echo "[Phase 2] Running inference..."

mkdir -p results/pred

# 对每个方法进行推理
for method in RUAS Zero-DCE++ SCI; do
    method_dir=$(echo $method | tr '[:upper:]' '[:lower:]' | tr -d '+')
    
    # 查找 final 或 best checkpoint
    best_ckpt=$(find runs/A_in_domain/$method/LOLv2-Rea -name "final.pth" -o -name "best.pth" 2>/dev/null | head -1)
    
    if [ -n "$best_ckpt" ] && [ -f "$best_ckpt" ]; then
        echo "Inference with $method..."
        
        # 同域测试
        python scripts/infer.py \
            --ckpt "$best_ckpt" \
            --list splits/lolv2_rea_test.txt \
            --out "results/pred/$method/lolv2_rea"
        
        # LOL-eval15 外测
        python scripts/infer.py \
            --ckpt "$best_ckpt" \
            --list splits/lol_eval15.txt \
            --out "results/pred/$method/lol_eval15"
    else
        echo "Warning: No checkpoint found for $method"
    fi
done

echo "[Phase 2] Inference complete!"

# ============================================================
# Phase 3: 评测
# ============================================================
echo ""
echo "[Phase 3] Evaluating metrics..."

mkdir -p results/tables

# 初始化结果表
echo "Method,Dataset,PSNR,SSIM,LPIPS" > results/tables/exp_A_results.csv

for method in RUAS Zero-DCE++ SCI; do
    for dataset in lolv2_rea lol_eval15; do
        pred_dir="results/pred/$method/$dataset"
        if [ -d "$pred_dir" ]; then
            echo "Evaluating $method on $dataset..."
            python scripts/eval_metrics.py \
                --pred "$pred_dir" \
                --list "splits/${dataset}_test.txt" \
                --out results/tables/exp_A_results.csv \
                --append \
                --method "$method" \
                --dataset "$dataset"
        fi
    done
done

echo "[Phase 3] Evaluation complete!"

# ============================================================
# 完成
# ============================================================
echo ""
echo "=============================================="
echo "Experiment A Pipeline Finished!"
echo "Results saved to: results/tables/exp_A_results.csv"
echo "=============================================="
cat results/tables/exp_A_results.csv
