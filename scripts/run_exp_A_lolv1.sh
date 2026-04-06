#!/bin/bash
# 实验 A：LOLv1 跨域对比实验
# 训练 4 个深度学习模型，在 LOLv1 完整训练集上训练

set -e

BASE_DIR="/home/yannayanna/projects/llie_benchmark"
cd "$BASE_DIR"

echo "=========================================="
echo "实验 A：LOLv1 跨域对比实验"
echo "=========================================="
echo ""

# 训练配置
SEED=0
CONFIG_DIR="configs/baselines"

echo "训练设备：$(python -c 'import torch; print(f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU")')"
echo "随机种子：$SEED"
echo ""

# 训练函数
train_model() {
    local method_name=$1
    local config_file=$2
    local exp_group=$3
    
    echo "----------------------------------------"
    echo "训练：$method_name"
    echo "配置：$config_file"
    echo "实验组：$exp_group"
    echo "----------------------------------------"
    
    python scripts/train.py \
        --config "$config_file" \
        --override "seed=$SEED,exp_group=$exp_group"
    
    echo "✓ $method_name 训练完成"
    echo ""
}

# 训练 4 个深度学习模型
train_model "Zero-DCE++" \
    "$CONFIG_DIR/zerodcepp_lolv1.yaml" \
    "A_lolv1_cross_domain"

train_model "SCI" \
    "$CONFIG_DIR/sci_lolv1.yaml" \
    "A_lolv1_cross_domain"

train_model "RUAS" \
    "$CONFIG_DIR/ruas_lolv1.yaml" \
    "A_lolv1_cross_domain"

train_model "Retinex-Net" \
    "$CONFIG_DIR/retinexnet_lolv1.yaml" \
    "A_lolv1_cross_domain"

echo "=========================================="
echo "✓ 实验 A 训练完成！"
echo "模型保存在：runs/A_lolv1_cross_domain/"
echo "=========================================="
