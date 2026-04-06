#!/bin/bash
# 训练完成后：推理 + 评测 + 生成 Table-1
# 在 run_exp_A_resume150.sh 完成后运行
set -e
BASE_DIR="/home/yannayanna/projects/llie_benchmark"
cd "$BASE_DIR"
LOG_DIR="logs/train_resume_ep150"
mkdir -p "$LOG_DIR" results/pred results/tables

echo "=========================================="
echo "推理 + 评测 Pipeline"
echo "$(date)"
echo "=========================================="

# 1. 深度模型推理（全部5个测试集）
echo ""
echo "【Step 1】深度模型推理"
python scripts/infer_exp_A_deep.py \
    --methods Zero-DCE++ SCI RUAS Retinex-Net \
    --testsets LOLv2-Rea LSRW BrighteningTrain DICM SID_sRGB \
    2>&1 | tee "$LOG_DIR/infer_deep.log"
echo "✓ 深度模型推理完成"

# 2. 传统方法推理
echo ""
echo "【Step 2】传统方法推理"
python scripts/infer_traditional.py \
    --methods LIME NPE Classic-Retinex \
    --testsets LOLv2-Rea LSRW BrighteningTrain DICM SID_sRGB \
    --output results/pred \
    2>&1 | tee "$LOG_DIR/infer_traditional.log"
echo "✓ 传统方法推理完成"

# 3. 评测 + 生成 Table-1
echo ""
echo "【Step 3】评测 + 生成 Table-1"
python scripts/eval_exp_A_table1.py --force \
    2>&1 | tee "$LOG_DIR/eval_table1.log"
echo "✓ Table-1 生成完成"

echo ""
echo "=========================================="
echo "✓ 全流程完成！"
echo "Table-1: results/tables/Table1_main.csv"
echo "$(date)"
echo "=========================================="
