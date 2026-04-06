#!/bin/bash
# ============================================================
# LLIE Benchmark - 实验 A: 同域训练测试
# 
# 使用方法:
#   ./run_exp_A.sh           # 运行所有基线
#   ./run_exp_A.sh ruas      # 仅运行 RUAS
#   ./run_exp_A.sh zerodce   # 仅运行 Zero-DCE++
# ============================================================

set -e

cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)

echo "============================================================"
echo "LLIE Benchmark - Experiment A: In-domain Training"
echo "Project Root: $PROJECT_ROOT"
echo "============================================================"

# 解析参数
METHOD=${1:-"all"}

# 公共设置
DATASETS=("lolv2" "lsrw" "bright")
METHODS=("ruas" "zerodce" "sci")

train_method() {
    local method=$1
    local dataset=$2
    local config_file=""
    
    case $method in
        ruas)
            config_file="configs/baselines/ruas_${dataset}.yaml"
            ;;
        zerodce)
            config_file="configs/baselines/zerodcepp_${dataset}.yaml"
            ;;
        sci)
            config_file="configs/baselines/sci_${dataset}.yaml"
            ;;
        ours)
            config_file="configs/ours/ours_${dataset}.yaml"
            ;;
    esac
    
    if [ -f "$config_file" ]; then
        echo ""
        echo ">>> Training $method on $dataset"
        echo "    Config: $config_file"
        echo ""
        
        python scripts/train.py --config "$config_file"
    else
        echo "Warning: Config not found: $config_file"
    fi
}

infer_and_eval() {
    local method=$1
    local train_dataset=$2
    local test_dataset=$3
    local ckpt_path=$4
    
    if [ -f "$ckpt_path" ]; then
        echo ""
        echo ">>> Inference: $method (trained on $train_dataset) -> test on $test_dataset"
        
        local pred_dir="runs/A_in_domain/$method/$train_dataset/pred/$test_dataset"
        
        python scripts/infer.py \
            --ckpt "$ckpt_path" \
            --list "splits/${test_dataset}_test.txt" \
            --out "$pred_dir"
        
        python scripts/eval_metrics.py \
            --pred "$pred_dir" \
            --list "splits/${test_dataset}_test.txt" \
            --out "results/tables/A_in_domain.csv" \
            --append \
            --method "$method" \
            --train_set "$train_dataset" \
            --dataset "$test_dataset"
    fi
}

run_traditional() {
    local method=$1  # LIME or NPE
    
    for dataset in lolv2_rea lsrw bright lol_eval15; do
        echo ""
        echo ">>> Running $method on $dataset"
        
        python scripts/infer_traditional.py \
            --method $method \
            --list "splits/${dataset}_test.txt" \
            --out "results/pred_trad/${method}/${dataset}"
        
        python scripts/eval_metrics.py \
            --pred "results/pred_trad/${method}/${dataset}" \
            --list "splits/${dataset}_test.txt" \
            --out "results/tables/A_in_domain.csv" \
            --append \
            --method "$method" \
            --train_set "N/A" \
            --dataset "$dataset"
    done
}

# ============================================================
# 主执行流程
# ============================================================

# 1. 训练阶段
echo ""
echo "=========================================="
echo "Phase 1: Training"
echo "=========================================="

if [ "$METHOD" == "all" ]; then
    for m in "${METHODS[@]}"; do
        for d in "${DATASETS[@]}"; do
            dataset_name="${d}"
            if [ "$d" == "lolv2" ]; then
                dataset_name="lolv2"
            fi
            train_method "$m" "$dataset_name"
        done
    done
elif [ "$METHOD" != "traditional" ]; then
    for d in "${DATASETS[@]}"; do
        train_method "$METHOD" "$d"
    done
fi

# 2. 推理和评测阶段
echo ""
echo "=========================================="
echo "Phase 2: Inference and Evaluation"
echo "=========================================="

# 对训练好的模型进行推理
# 根据实际的 checkpoint 路径进行调整

# 3. 传统方法
if [ "$METHOD" == "all" ] || [ "$METHOD" == "traditional" ]; then
    echo ""
    echo "Running traditional methods..."
    run_traditional "LIME"
    run_traditional "NPE"
fi

echo ""
echo "============================================================"
echo "Experiment A Complete!"
echo "Results saved to: results/tables/A_in_domain.csv"
echo "============================================================"
