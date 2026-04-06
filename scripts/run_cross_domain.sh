#!/bin/bash
# ============================================================
# 跨域评测脚本 - LOL eval15 和 LSRW
# ============================================================

set -e
cd /home/yannayanna/projects/llie_benchmark

echo "=============================================="
echo "Cross-Domain Evaluation on LOL eval15 & LSRW"
echo "=============================================="

# ============================================================
# LOL eval15 推理
# ============================================================
echo ""
echo "[LOL eval15] Running inference..."

# 深度学习方法
for method in RUAS Zero-DCE++ SCI; do
    ckpt=$(find runs/A_in_domain/$method/LOLv2-Rea -name "final.pth" 2>/dev/null | head -1)
    if [ -n "$ckpt" ] && [ -f "$ckpt" ]; then
        echo "Inference with $method on LOL eval15..."
        python scripts/infer.py \
            --ckpt "$ckpt" \
            --list splits/lol_eval15.txt \
            --out "results/pred/$method/lol_eval15"
    fi
done

# 传统方法
echo "Inference with LIME on LOL eval15..."
python scripts/traditional/lime.py \
    --input_dir data/LOLv1_eval15/low \
    --output_dir results/pred/LIME/lol_eval15

echo "Inference with NPE on LOL eval15..."
python scripts/traditional/npe.py \
    --input_dir data/LOLv1_eval15/low \
    --output_dir results/pred/NPE/lol_eval15

# ============================================================
# LSRW 推理
# ============================================================
echo ""
echo "[LSRW] Running inference..."

# 深度学习方法
for method in RUAS Zero-DCE++ SCI; do
    ckpt=$(find runs/A_in_domain/$method/LOLv2-Rea -name "final.pth" 2>/dev/null | head -1)
    if [ -n "$ckpt" ] && [ -f "$ckpt" ]; then
        echo "Inference with $method on LSRW..."
        python scripts/infer.py \
            --ckpt "$ckpt" \
            --list splits/lsrw_test.txt \
            --out "results/pred/$method/lsrw"
    fi
done

# 传统方法
echo "Inference with LIME on LSRW..."
python scripts/traditional/lime.py \
    --input_dir data/LSRW/Test/Low \
    --output_dir results/pred/LIME/lsrw

echo "Inference with NPE on LSRW..."
python scripts/traditional/npe.py \
    --input_dir data/LSRW/Test/Low \
    --output_dir results/pred/NPE/lsrw

# ============================================================
# 评测
# ============================================================
echo ""
echo "[Evaluation] Computing metrics..."

mkdir -p results/tables

# LOL eval15 评测
echo "Evaluating on LOL eval15..."
for method in RUAS Zero-DCE++ SCI LIME NPE; do
    pred_dir="results/pred/$method/lol_eval15"
    if [ -d "$pred_dir" ]; then
        echo "  Evaluating $method on LOL eval15..."
        python scripts/eval_metrics.py \
            --pred "$pred_dir" \
            --list splits/lol_eval15.txt \
            --out results/tables/cross_domain_lol_eval15.csv \
            --append \
            --method "$method" \
            --dataset LOL_eval15 2>/dev/null || true
    fi
done

# LSRW 评测
echo "Evaluating on LSRW..."
for method in RUAS Zero-DCE++ SCI LIME NPE; do
    pred_dir="results/pred/$method/lsrw"
    if [ -d "$pred_dir" ]; then
        echo "  Evaluating $method on LSRW..."
        python scripts/eval_metrics.py \
            --pred "$pred_dir" \
            --list splits/lsrw_test.txt \
            --out results/tables/cross_domain_lsrw.csv \
            --append \
            --method "$method" \
            --dataset LSRW 2>/dev/null || true
    fi
done

echo ""
echo "=============================================="
echo "Cross-Domain Evaluation Complete!"
echo "=============================================="
echo "Results saved to:"
echo "  - results/tables/cross_domain_lol_eval15.csv"
echo "  - results/tables/cross_domain_lsrw.csv"
