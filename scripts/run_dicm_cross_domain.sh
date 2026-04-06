#!/bin/bash
# 在DICM数据集上运行所有方法的跨域测试
# DICM: 69张真实低光图片，无配对GT（仅用于无参考评估）

set -e
cd /home/yannayanna/projects/llie_benchmark

DATASET="DICM"
LIST="splits/dicm_test.txt"

echo "=============================================="
echo "DICM跨域测试 (无参考) - 69张图片"
echo "=============================================="

# 1. 深度学习方法 - 使用LOLv2-Rea训练的模型
echo ""
echo ">>> 1. Zero-DCE++ (LOLv2-Rea trained)"
python scripts/infer.py \
    --ckpt runs/A_in_domain/Zero-DCE++/LOLv2-Rea/seed0/bs16_crop256_iters4k/checkpoints/final.pth \
    --list ${LIST} \
    --out results/pred/Zero-DCE++/${DATASET}

echo ""
echo ">>> 2. SCI (LOLv2-Rea trained)"
python scripts/infer.py \
    --ckpt runs/A_in_domain/SCI/LOLv2-Rea/seed0/bs16_crop256_iters4k/checkpoints/final.pth \
    --list ${LIST} \
    --out results/pred/SCI/${DATASET}

echo ""
echo ">>> 3. RUAS (LOLv2-Rea trained)"
python scripts/infer.py \
    --ckpt runs/A_in_domain/RUAS/LOLv2-Rea/seed0/bs16_crop256_iters4k/checkpoints/final.pth \
    --list ${LIST} \
    --out results/pred/RUAS/${DATASET}

# 2. 传统方法
echo ""
echo ">>> 4. Classic-Retinex (MSRCR)"
python scripts/infer_traditional.py \
    --method Classic-Retinex \
    --list ${LIST} \
    --out results/pred/Classic-Retinex/${DATASET}

echo ""
echo ">>> 5. LIME"
python scripts/infer_traditional.py \
    --method LIME \
    --list ${LIST} \
    --out results/pred/LIME/${DATASET}

echo ""
echo ">>> 6. NPE"  
python scripts/infer_traditional.py \
    --method NPE \
    --list ${LIST} \
    --out results/pred/NPE/${DATASET}

# 3. Ours方法 (使用retinex_adarenet)  
echo ""
echo ">>> 7. Ours (Retinex-AdaReNet)"
cd /home/yannayanna/projects/retinex_adarenet
python infer.py --config configs/infer_dicm.yaml --mode zero_shot
cd /home/yannayanna/projects/llie_benchmark

echo ""
echo "=============================================="
echo "DICM推理完成！"
echo "=============================================="
echo "结果保存在 results/pred/*/DICM/"
find results/pred -name "*.png" -path "*DICM*" | wc -l
echo "张图片"

# 3. Ours方法 (使用retinex_adarenet)
echo ""
echo ">>> 7. Ours (Retinex-AdaReNet)"
cd /home/yannayanna/projects/retinex_adarenet
python infer.py \
    --illum-ckpt checkpoints/illum_ckpt.pth \
    --denoise-ckpt checkpoints/denoise_adapt_ckpt.pth \
    --list /home/yannayanna/projects/llie_benchmark/${LIST} \
    --out /home/yannayanna/projects/llie_benchmark/results/pred/Ours/${DATASET} \
    --data-root ${DATA_ROOT}

cd /home/yannayanna/projects/llie_benchmark

echo ""
echo "=============================================="
echo "DICM推理完成！"
echo "=============================================="
ls -la results/pred/*/${DATASET}/ | head -20
