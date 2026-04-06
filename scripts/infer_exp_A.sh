#!/bin/bash
# 实验 A 推理脚本
# 对 5 个测试集运行 4 个深度学习模型 + 3 个传统方法

set -e

BASE_DIR="/home/yannayanna/projects/llie_benchmark"
cd "$BASE_DIR"

echo "=========================================="
echo "实验 A：跨域推理"
echo "=========================================="
echo ""

# 测试集
TESTSETS=("LOLv2-Rea" "LSRW" "BrighteningTrain" "DICM" "SID_sRGB")

# 深度学习方法
DEEP_METHODS=("Zero-DCE++" "SCI" "RUAS" "Retinex-Net")

# 传统方法
TRADITIONAL_METHODS=("LIME" "NPE" "Classic-Retinex")

echo "测试集：${TESTSETS[@]}"
echo "深度学习：${DEEP_METHODS[@]}"
echo "传统方法：${TRADITIONAL_METHODS[@]}"
echo ""

# 推理深度学习模型
for METHOD in "${DEEP_METHODS[@]}"; do
    echo "=========================================="
    echo "推理：$METHOD"
    echo "=========================================="
    
    # 查找最佳 checkpoint
    CKPT_PATH="runs/A_lolv1_cross_domain/$METHOD/LOLv1/seed0/checkpoints/best.pth"
    
    if [ ! -f "$CKPT_PATH" ]; then
        echo "⚠️  未找到 checkpoint: $CKPT_PATH"
        echo "   跳过 $METHOD"
        echo ""
        continue
    fi
    
    for TESTSET in "${TESTSETS[@]}"; do
        echo "----------------------------------------"
        echo "测试集：$TESTSET"
        echo "----------------------------------------"
        
        python scripts/infer.py \
            --checkpoint "$CKPT_PATH" \
            --testset "$TESTSET" \
            --output "results/pred/A_lolv1/$METHOD/$TESTSET"
        
        echo "✓ $METHOD - $TESTSET 完成"
        echo ""
    done
    
    echo "✓ $METHOD 推理完成"
    echo ""
done

echo "=========================================="
echo "深度学习推理完成！"
echo "=========================================="
echo ""

# 推理传统方法
echo "=========================================="
echo "推理：传统方法"
echo "=========================================="
echo ""

python scripts/infer_traditional.py \
    --methods "${TRADITIONAL_METHODS[@]}" \
    --testsets "${TESTSETS[@]}" \
    --output "results/pred/A_lolv1"

echo "=========================================="
echo "✓ 实验 A 推理全部完成！"
echo "预测结果：results/pred/A_lolv1/"
echo "=========================================="
