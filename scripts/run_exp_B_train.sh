#!/bin/bash
# ============================================================
# Experiment B: Data Efficiency Training Script
# ============================================================
# Trains deep learning methods at different data ratios
# Methods: Ours, Zero-DCE++, SCI, ReLLIE
# Ratios: 1%, 5%, 10%, 25%, 50%, 100%
# Datasets: LOLv2-Rea, LSRW

set -e
cd "$(dirname "$0")/.."

RATIOS=(1 5 10 25 50 100)
SEEDS=(0)
TARGET_EPOCHS=${TARGET_EPOCHS:-100}  # 每个ratio固定训练轮数（公平）
BASE_BATCH_SIZE=${BASE_BATCH_SIZE:-16}
EXP_GROUP=${EXP_GROUP:-B_data_eff_epoch100}

# Methods and their configs
declare -A METHODS_LOLV2=(
    ["Ours"]="configs/ours/ours_lolv2.yaml"
    ["Zero-DCE++"]="configs/baselines/zerodcepp_lolv2.yaml"
    ["SCI"]="configs/baselines/sci_lolv2.yaml"
    ["ReLLIE"]="configs/baselines/rellie_lolv2.yaml"
    ["RetinexNet"]="configs/baselines/retinexnet_lolv2.yaml"
)

declare -A METHODS_LSRW=(
    ["Ours"]="configs/ours/ours_lsrw.yaml"
    ["Zero-DCE++"]="configs/baselines/zerodcepp_lsrw.yaml"
    ["SCI"]="configs/baselines/sci_lsrw.yaml"
    ["ReLLIE"]="configs/baselines/rellie_lsrw.yaml"
    ["RetinexNet"]="configs/baselines/retinexnet_lsrw.yaml"
)

# Parse arguments
DATASET=${1:-"lolv2"}  # lolv2 or lsrw
METHOD=${2:-"all"}     # method name or "all"
RATIO=${3:-"all"}      # ratio or "all"

echo "============================================================"
echo "Experiment B: Data Efficiency"
echo "Dataset: $DATASET"
echo "Method: $METHOD"
echo "Ratio: $RATIO"
echo "Target epochs: $TARGET_EPOCHS"
echo "Base batch size: $BASE_BATCH_SIZE"
echo "Exp group: $EXP_GROUP"
echo "============================================================"

run_training() {
    local method=$1
    local config=$2
    local ratio=$3
    local dataset=$4
    local seed=${5:-0}
    
    local train_list="splits/${dataset}_train_r${ratio}.txt"
    local run_tag="r${ratio}_seed${seed}"

    # 动态换算total_iters，确保不同ratio的epoch数一致
    local n_samples
    n_samples=$(wc -l < "$train_list")
    local effective_bs=$BASE_BATCH_SIZE
    if [ "$n_samples" -lt "$effective_bs" ]; then
        effective_bs=$n_samples
    fi
    if [ "$effective_bs" -lt 1 ]; then
        effective_bs=1
    fi
    local steps_per_epoch=$(( (n_samples + effective_bs - 1) / effective_bs ))
    local total_iters=$(( steps_per_epoch * TARGET_EPOCHS ))
    
    # Format iters for path (matches get_run_dir logic in train.py)
    local iters_str
    if [ "$total_iters" -ge 1000000 ]; then
        iters_str="$((total_iters / 1000000))M"
    elif [ "$total_iters" -ge 1000 ]; then
        iters_str="$((total_iters / 1000))k"
    else
        iters_str="$total_iters"
    fi
    
    # Check if already trained - match actual path format from get_run_dir()
    # Format: runs/{EXP_GROUP}/{Method}/{TrainSet}/seed{S}/bs{B}_crop{C}_iters{I}_{run_tag}
    local ckpt_dir="runs/${EXP_GROUP}/${method}/${dataset}/seed0/bs16_crop256_iters${iters_str}_r${ratio}/checkpoints"
    if [ -f "${ckpt_dir}/final.pth" ]; then
        echo "[SKIP] $method $dataset r${ratio}% - already trained"
        return 0
    fi
    
    echo "[$(date '+%H:%M:%S')] Training $method on $dataset with ratio=${ratio}%..."
    echo "  samples=$n_samples, effective_bs=$effective_bs, steps/epoch=$steps_per_epoch, total_iters=$total_iters"
    
    mkdir -p logs
    
    if [ -f "$train_list" ]; then
        python scripts/train.py \
            --config "$config" \
            --override "train_list=${train_list},exp_group=${EXP_GROUP},run_tag=r${ratio},train.total_iters=${total_iters}" \
            2>&1 | tee "logs/B_${method}_${dataset}_r${ratio}.log"
    else
        echo "ERROR: $train_list not found!"
        return 1
    fi
}

# Select methods based on dataset
if [ "$DATASET" = "lolv2" ]; then
    declare -n METHODS=METHODS_LOLV2
    DATASET_NAME="lolv2_rea"
elif [ "$DATASET" = "lsrw" ]; then
    declare -n METHODS=METHODS_LSRW
    DATASET_NAME="lsrw"
else
    echo "Unknown dataset: $DATASET"
    exit 1
fi

# Run training
for method in "${!METHODS[@]}"; do
    if [ "$METHOD" != "all" ] && [ "$METHOD" != "$method" ]; then
        continue
    fi
    
    config="${METHODS[$method]}"
    
    for ratio in "${RATIOS[@]}"; do
        if [ "$RATIO" != "all" ] && [ "$RATIO" != "$ratio" ]; then
            continue
        fi
        
        for seed in "${SEEDS[@]}"; do
            run_training "$method" "$config" "$ratio" "$DATASET_NAME" "$seed"
        done
    done
done

echo "============================================================"
echo "Training completed!"
echo "============================================================"
