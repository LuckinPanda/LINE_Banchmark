#!/bin/bash
# ============================================================
# Experiment B: Run all data efficiency experiments
# ============================================================

set -e
cd "$(dirname "$0")/.."

RATIOS=(1 5 10 25 50 100)
TARGET_EPOCHS=${TARGET_EPOCHS:-100}
BASE_BATCH_SIZE=${BASE_BATCH_SIZE:-16}

mkdir -p logs

echo "============================================================"
echo "Starting Experiment B: Data Efficiency"
echo "Time: $(date)"
echo "Target epochs per ratio: ${TARGET_EPOCHS}"
echo "Base batch size: ${BASE_BATCH_SIZE}"
echo "============================================================"

# LOLv2-Rea experiments
echo ""
echo "=== LOLv2-Rea Dataset ==="
echo ""

for method in "Zero-DCE++" "SCI" "Ours" "ReLLIE"; do
    for ratio in "${RATIOS[@]}"; do
        echo "[$(date '+%H:%M:%S')] Training $method with ${ratio}% data..."
        
        # Select config based on method
        case $method in
            "Zero-DCE++") config="configs/baselines/zerodcepp_lolv2.yaml" ;;
            "SCI") config="configs/baselines/sci_lolv2.yaml" ;;
            "Ours") config="configs/ours/ours_lolv2.yaml" ;;
            "ReLLIE") config="configs/baselines/rellie_lolv2.yaml" ;;
        esac
        
        # Clean method name for directory
        method_clean=$(echo "$method" | tr '+' 'p')
        
        # Check if already trained
        ckpt="runs/B_data_eff/${method}/LOLv2-Rea/seed0/r${ratio}/checkpoints/final.pth"
        if [ -f "$ckpt" ]; then
            echo "  [SKIP] Already trained"
            continue
        fi

        train_list="splits/lolv2_rea_train_r${ratio}.txt"
        n_samples=$(wc -l < "$train_list")
        effective_bs=$BASE_BATCH_SIZE
        if [ "$n_samples" -lt "$effective_bs" ]; then
            effective_bs=$n_samples
        fi
        if [ "$effective_bs" -lt 1 ]; then
            effective_bs=1
        fi
        steps_per_epoch=$(( (n_samples + effective_bs - 1) / effective_bs ))
        total_iters=$(( steps_per_epoch * TARGET_EPOCHS ))
        echo "  samples=$n_samples, effective_bs=$effective_bs, steps/epoch=$steps_per_epoch, total_iters=$total_iters"
        
        python scripts/train.py \
            --config "$config" \
            --override "train_list=${train_list},exp_group=B_data_eff,train.total_iters=${total_iters}" \
            >> "logs/B_lolv2_${method_clean}_r${ratio}.log" 2>&1
        
        echo "  [DONE]"
    done
done

echo ""
echo "=== LSRW Dataset ==="
echo ""

for method in "Zero-DCE++" "SCI" "Ours" "ReLLIE"; do
    for ratio in "${RATIOS[@]}"; do
        echo "[$(date '+%H:%M:%S')] Training $method with ${ratio}% data..."
        
        case $method in
            "Zero-DCE++") config="configs/baselines/zerodcepp_lsrw.yaml" ;;
            "SCI") config="configs/baselines/sci_lsrw.yaml" ;;
            "Ours") config="configs/ours/ours_lsrw.yaml" ;;
            "ReLLIE") config="configs/baselines/rellie_lsrw.yaml" ;;
        esac
        
        method_clean=$(echo "$method" | tr '+' 'p')
        
        ckpt="runs/B_data_eff/${method}/LSRW/seed0/r${ratio}/checkpoints/final.pth"
        if [ -f "$ckpt" ]; then
            echo "  [SKIP] Already trained"
            continue
        fi

        train_list="splits/lsrw_train_r${ratio}.txt"
        n_samples=$(wc -l < "$train_list")
        effective_bs=$BASE_BATCH_SIZE
        if [ "$n_samples" -lt "$effective_bs" ]; then
            effective_bs=$n_samples
        fi
        if [ "$effective_bs" -lt 1 ]; then
            effective_bs=1
        fi
        steps_per_epoch=$(( (n_samples + effective_bs - 1) / effective_bs ))
        total_iters=$(( steps_per_epoch * TARGET_EPOCHS ))
        echo "  samples=$n_samples, effective_bs=$effective_bs, steps/epoch=$steps_per_epoch, total_iters=$total_iters"
        
        python scripts/train.py \
            --config "$config" \
            --override "train_list=${train_list},exp_group=B_data_eff,train.total_iters=${total_iters}" \
            >> "logs/B_lsrw_${method_clean}_r${ratio}.log" 2>&1
        
        echo "  [DONE]"
    done
done

echo ""
echo "============================================================"
echo "All training completed at $(date)"
echo "============================================================"
