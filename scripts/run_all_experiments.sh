#!/bin/bash
# ============================================================
# LLIE Benchmark - 一键执行所有实验
# 按照 Checklist 顺序依次执行
# ============================================================

set -e  # 遇到错误立即退出

# 切换到项目根目录
cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)

echo "============================================================"
echo "LLIE Benchmark - Starting All Experiments"
echo "Project Root: $PROJECT_ROOT"
echo "============================================================"

# 激活 conda 环境（如需要）
# source activate llie

# ============================================================
# Step 1: 生成数据划分
# ============================================================
echo ""
echo "[Step 1] Generating data splits..."
echo "------------------------------------------------------------"

python scripts/make_splits.py \
    --data_root data/ \
    --output_dir splits/ \
    --seed 0

echo "[Step 1] Done!"

# ============================================================
# Step 2: 实验 A - 同域训练测试
# ============================================================
echo ""
echo "[Step 2] Experiment A: In-domain Training"
echo "------------------------------------------------------------"

# A-1: Train on LOLv2-Rea
echo "Training Ours on LOLv2-Rea..."
python scripts/train.py --config configs/ours/ours_lolv2.yaml

echo "Training Zero-DCE++ on LOLv2-Rea..."
python scripts/train.py --config configs/baselines/zerodcepp_lolv2.yaml

echo "Training SCI on LOLv2-Rea..."
python scripts/train.py --config configs/baselines/sci_lolv2.yaml

echo "Training ReLLIE on LOLv2-Rea..."
python scripts/train.py --config configs/baselines/rellie_lolv2.yaml

# A-2: Train on LSRW (需要为每个方法创建 LSRW 配置)
echo "Training on LSRW..."
python scripts/train.py --config configs/ours/ours_lsrw.yaml

# A-3: Train on BrighteningTrain
echo "Training on BrighteningTrain..."
python scripts/train.py --config configs/ours/ours_bright.yaml

# A-4: 传统方法推理
echo "Running traditional methods..."
for dataset in lolv2_rea lsrw bright; do
    for method in LIME NPE; do
        python scripts/infer_traditional.py \
            --method $method \
            --list splits/${dataset}_test.txt \
            --out results/pred_trad/${method}/${dataset}
    done
done

echo "[Step 2] Done!"

# ============================================================
# Step 3: 实验 A - 推理与评测
# ============================================================
echo ""
echo "[Step 3] Experiment A: Inference and Evaluation"
echo "------------------------------------------------------------"

# 对每个训练好的模型进行推理和评测
# 这里需要根据实际的 checkpoint 路径调整

# 示例：Ours on LOLv2-Rea
OURS_LOLV2_CKPT="runs/A_in_domain/Ours/LOLv2-Rea/seed0/bs16_crop256_iters200k/checkpoints/best.pth"

if [ -f "$OURS_LOLV2_CKPT" ]; then
    # 同域测试
    python scripts/infer.py \
        --ckpt $OURS_LOLV2_CKPT \
        --list splits/lolv2_rea_test.txt \
        --out runs/A_in_domain/Ours/LOLv2-Rea/seed0/bs16_crop256_iters200k/pred/LOLv2-Rea
    
    # LOL-eval15 外测
    python scripts/infer.py \
        --ckpt $OURS_LOLV2_CKPT \
        --list splits/lol_eval15.txt \
        --out runs/A_in_domain/Ours/LOLv2-Rea/seed0/bs16_crop256_iters200k/pred/LOL-eval15
    
    # 评测
    python scripts/eval_metrics.py \
        --pred runs/A_in_domain/Ours/LOLv2-Rea/seed0/bs16_crop256_iters200k/pred/LOLv2-Rea \
        --list splits/lolv2_rea_test.txt \
        --out results/tables/A_lolv2.csv \
        --method Ours --dataset LOLv2-Rea --train_set LOLv2-Rea
fi

echo "[Step 3] Done!"

# ============================================================
# Step 4: 实验 B - 数据效率
# ============================================================
echo ""
echo "[Step 4] Experiment B: Data Efficiency"
echo "------------------------------------------------------------"

for ratio in 1 5 10 25 50 100; do
    echo "Training with ${ratio}% data..."
    
    python scripts/train.py \
        --config configs/ours/ours_lolv2.yaml \
        --override train_list=splits/lolv2_rea_train_r${ratio}.txt \
        --run_tag r${ratio}
done

echo "[Step 4] Done!"

# ============================================================
# Step 5: 实验 C - 零样本泛化
# ============================================================
echo ""
echo "[Step 5] Experiment C: Zero-shot Generalization"
echo "------------------------------------------------------------"

# 使用 A 组训练的模型在其他数据集上测试
# 示例：LSRW 训练 -> 测试 LOLv2/Bright/eval15

OURS_LSRW_CKPT="runs/A_in_domain/Ours/LSRW/seed0/bs16_crop256_iters200k/checkpoints/best.pth"

if [ -f "$OURS_LSRW_CKPT" ]; then
    for target in lolv2_rea bright lol_eval15; do
        python scripts/infer.py \
            --ckpt $OURS_LSRW_CKPT \
            --list splits/${target}_test.txt \
            --out runs/C_zero_shot/Ours/LSRW_to_${target}/pred
        
        python scripts/eval_metrics.py \
            --pred runs/C_zero_shot/Ours/LSRW_to_${target}/pred \
            --list splits/${target}_test.txt \
            --out results/tables/C_zero_shot.csv \
            --append \
            --method Ours --train_set LSRW --dataset ${target}
    done
fi

echo "[Step 5] Done!"

# ============================================================
# Step 6: 实验 D - 少量样本适应
# ============================================================
echo ""
echo "[Step 6] Experiment D: Few-shot Adaptation"
echo "------------------------------------------------------------"

# LSRW -> LOLv2 适应
for K in 1 5 10 50; do
    echo "Few-shot adaptation with K=${K}..."
    
    python scripts/finetune.py \
        --ckpt $OURS_LSRW_CKPT \
        --train_list splits/lolv2_rea_kshot${K}.txt \
        --val_list splits/lolv2_rea_val.txt \
        --iters 10000 \
        --lr 1e-5 \
        --out runs/D_few_shot/Ours/LSRW_to_LOLv2/K${K}
done

echo "[Step 6] Done!"

# ============================================================
# Step 7: 实验 E - RL 步数分析
# ============================================================
echo ""
echo "[Step 7] Experiment E: RL Steps Analysis"
echo "------------------------------------------------------------"

for steps in 1 2 4 8; do
    echo "Testing with RL steps=${steps}..."
    
    python scripts/infer.py \
        --ckpt $OURS_LSRW_CKPT \
        --list splits/lsrw_test.txt \
        --out runs/E_rl_steps/Ours/LSRW/steps${steps}/pred \
        --override rl_steps=${steps}
    
    python scripts/eval_metrics.py \
        --pred runs/E_rl_steps/Ours/LSRW/steps${steps}/pred \
        --list splits/lsrw_test.txt \
        --out results/tables/E_rl_steps.csv \
        --append
done

echo "[Step 7] Done!"

# ============================================================
# Step 8: 实验 F - 消融实验
# ============================================================
echo ""
echo "[Step 8] Experiment F: Ablation Study"
echo "------------------------------------------------------------"

echo "Training ablation: w/o RL..."
python scripts/train.py --config configs/ours/ours_ablation_no_rl.yaml

echo "Training ablation: w/o KeyReward..."
python scripts/train.py --config configs/ours/ours_ablation_no_reward.yaml

echo "[Step 8] Done!"

# ============================================================
# Step 9: 运行时效率评测
# ============================================================
echo ""
echo "[Step 9] Runtime Efficiency Evaluation"
echo "------------------------------------------------------------"

python scripts/eval_runtime.py \
    --config configs/ours/ours_lolv2.yaml \
             configs/baselines/zerodcepp_lolv2.yaml \
             configs/baselines/sci_lolv2.yaml \
             configs/baselines/rellie_lolv2.yaml \
    --out results/runtime/ \
    --sizes 256,512

echo "[Step 9] Done!"

# ============================================================
# Step 10: 汇总结果
# ============================================================
echo ""
echo "[Step 10] Collecting Results"
echo "------------------------------------------------------------"

python scripts/collect_results.py \
    --exp_dir results/tables/ \
    --out results/tables/ \
    --latex

echo "[Step 10] Done!"

# ============================================================
# 完成
# ============================================================
echo ""
echo "============================================================"
echo "All experiments completed!"
echo "Results saved to: results/"
echo "============================================================"
echo ""
echo "Final outputs:"
echo "  - results/tables/Table1_in_domain_final.csv"
echo "  - results/tables/Table2_zero_shot_final.csv"
echo "  - results/tables/Table3_fewshot_final.csv"
echo "  - results/tables/Table4_ablation_final.csv"
echo "  - results/runtime/Table_runtime.csv"
echo "  - results/plots/*.png"
echo "  - results/qualitative/*.png"
