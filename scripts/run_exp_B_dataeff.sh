#!/bin/bash
# 实验 B：数据效率研究
# 使用不同比例的 LOLv1 训练集训练模型

set -e

BASE_DIR="/home/yannayanna/projects/llie_benchmark"
cd "$BASE_DIR"

echo "=========================================="
echo "实验 B：数据效率研究"
echo "=========================================="
echo ""

# 训练配置
SEED=0
CONFIG_DIR="configs/baselines"
SPLITS_DIR="splits"

# 训练比例
RATIOS=(15 20 30 50 75 80 100)

echo "训练设备：$(python -c 'import torch; print(f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU")')"
echo "训练比例：${RATIOS[@]}"
echo "随机种子：$SEED"
echo ""

# 对每个比例训练 4 个模型
for RATIO in "${RATIOS[@]}"; do
    echo "=========================================="
    echo "开始训练 ${RATIO}% 比例子集"
    echo "=========================================="
    
    if [ "$RATIO" -eq 100 ]; then
        SPLIT_FILE="splits/lolv1_train.txt"
        RATIO_TAG="r100"
    else
        SPLIT_FILE="splits/lolv1_train_r${RATIO}.txt"
        RATIO_TAG="r${RATIO}"
    fi
    
    # 训练 4 个模型
    for METHOD_CONFIG in "zerodcepp_lolv1.yaml:Zero-DCE++" "sci_lolv1.yaml:SCI" "ruas_lolv1.yaml:RUAS" "retinexnet_lolv1.yaml:Retinex-Net"; do
        CONFIG_FILE="${METHOD_CONFIG%%:*}"
        METHOD_NAME="${METHOD_CONFIG##*:}"
        
        echo "----------------------------------------"
        echo "训练：$METHOD_NAME (${RATIO}%)"
        echo "配置：$CONFIG_FILE"
        echo "划分：$SPLIT_FILE"
        echo "----------------------------------------"
        
        python scripts/train.py \
            --config "$CONFIG_DIR/$CONFIG_FILE" \
            --override "seed=$SEED,exp_group=B_data_eff,train_list=$SPLIT_FILE,train_set=LOLv1_${RATIO_TAG}"
        
        echo "✓ $METHOD_NAME (${RATIO}%) 完成"
        echo ""
    done
    
    echo "✓ ${RATIO}% 比例训练完成"
    echo ""
done

echo "=========================================="
echo "✓ 实验 B 训练完成！"
echo "模型保存在：runs/B_data_eff/"
echo "=========================================="
