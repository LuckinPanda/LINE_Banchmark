#!/bin/bash
# Run cross-domain evaluation on SID dataset

cd /home/yannayanna/projects/llie_benchmark
DATASET="SID_sRGB"
LIST="splits/sid_test.txt"

echo "=============================================="
echo "Cross-domain Evaluation on SID"
echo "=============================================="

# 1. Deep Learning Methods
echo ""
echo ">>> 1. Zero-DCE++"
python scripts/infer.py \
    --method zero-dce++ \
    --ckpt runs/B_data_eff/Zero-DCE++/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth \
    --list ${LIST} \
    --out results/pred/Zero-DCE++/${DATASET} 2>/dev/null || echo "Skipped (no checkpoint)"

echo ""
echo ">>> 2. SCI"  
python scripts/infer.py \
    --method sci \
    --ckpt runs/B_data_eff/SCI/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth \
    --list ${LIST} \
    --out results/pred/SCI/${DATASET} 2>/dev/null || echo "Skipped (no checkpoint)"

echo ""
echo ">>> 3. RUAS"
python scripts/infer.py \
    --method ruas \
    --ckpt runs/B_data_eff/RUAS/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth \
    --list ${LIST} \
    --out results/pred/RUAS/${DATASET} 2>/dev/null || echo "Skipped (no checkpoint)"

echo ""
echo ">>> 4. Retinex-Net"
python scripts/models/retinex_net.py \
    --list ${LIST} \
    --out results/pred/Retinex-Net/${DATASET} \
    --ratio 5.0

# 2. Traditional Methods
echo ""
echo ">>> 5. Classic-Retinex (MSRCR)"
python scripts/infer_traditional.py \
    --method Classic-Retinex \
    --list ${LIST} \
    --out results/pred/Classic-Retinex/${DATASET}

echo ""
echo ">>> 6. LIME"
python scripts/infer_traditional.py \
    --method LIME \
    --list ${LIST} \
    --out results/pred/LIME/${DATASET}

echo ""
echo ">>> 7. NPE"
python scripts/infer_traditional.py \
    --method NPE \
    --list ${LIST} \
    --out results/pred/NPE/${DATASET}

# 3. Ours
echo ""
echo ">>> 8. Ours (Retinex-AdaReNet)"
cd /home/yannayanna/projects/retinex_adarenet
python infer.py \
    --illum-ckpt checkpoints/illum_ckpt.pth \
    --denoise-ckpt checkpoints/denoise_adapt_ckpt.pth \
    --input-dir /home/yannayanna/datasets/cross_domain_test/${DATASET} \
    --output-dir /home/yannayanna/projects/llie_benchmark/results/pred/Ours/${DATASET}
cd /home/yannayanna/projects/llie_benchmark

echo ""
echo "=============================================="
echo "SID Cross-domain Inference Complete!"
echo "=============================================="
find results/pred -name "*.png" -path "*${DATASET}*" | wc -l
echo "images generated"
