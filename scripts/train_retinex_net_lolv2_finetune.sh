#!/bin/bash
# Train URetinex-Net++ on LOLv2-Rea dataset - 使用预训练模型微调版本
# 训练流程：1) decomposition低光(微调) 2) decomposition高光(微调) 3) unfolding 4) fusion

set -e

# 时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 路径配置
URETINEX_DIR="/home/yannayanna/projects/URetinex-Net-PLUS"
DATA_DIR="/home/yannayanna/projects/llie_benchmark/data/LOLv2-Rea_unified"
CKPT_DIR="${URETINEX_DIR}/model_ckpt_lolv2rea_finetune"
EVAL_DIR="${URETINEX_DIR}/eval_result_lolv2rea_finetune"
LOG_DIR="/home/yannayanna/projects/llie_benchmark/runs/A_in_domain/Retinex-Net/logs"

# 预训练模型路径
PRETRAIN_DIR="${URETINEX_DIR}/pretrained_model"
PRETRAIN_DECOM_LOW="${PRETRAIN_DIR}/decom/decom_low_light.pth"
PRETRAIN_DECOM_HIGH="${PRETRAIN_DIR}/decom/decom_high_light.pth"
PRETRAIN_UNFOLD="${PRETRAIN_DIR}/unfolding/unfolding_model.pth"
PRETRAIN_FUSION="${PRETRAIN_DIR}/fusion_enhance/fusion.pth"

# 日志文件（带时间戳）
LOG_FILE="${LOG_DIR}/train_retinex_net_finetune_${TIMESTAMP}.log"

# 数据路径
TRAIN_LOW="${DATA_DIR}/Train/Low"
TRAIN_HIGH="${DATA_DIR}/Train/Normal"
TEST_LOW="${DATA_DIR}/Test/Low"
TEST_HIGH="${DATA_DIR}/Test/Normal"

# 创建目录
mkdir -p ${CKPT_DIR}/decom/low
mkdir -p ${CKPT_DIR}/decom/high
mkdir -p ${CKPT_DIR}/unfolding
mkdir -p ${CKPT_DIR}/adjust
mkdir -p ${EVAL_DIR}/eval_decom
mkdir -p ${EVAL_DIR}/eval_unfolding
mkdir -p ${EVAL_DIR}/eval_adjustment
mkdir -p ${LOG_DIR}

cd ${URETINEX_DIR}

echo "=============================================="
echo "Stage 1/4: Finetune Decomposition (Low-light)"
echo "Using pretrained: ${PRETRAIN_DECOM_LOW}"
echo "=============================================="
# 预训练模型在epoch 2000，微调100 epochs到2100
python decom_training.py --size 48 \
    --epoch 2100 \
    --batch_size 4 \
    --eval_epoch 20 \
    --n_cpu 4 \
    --saving_eval_dir "${EVAL_DIR}/eval_decom/" \
    --decom_model_dir "${CKPT_DIR}/decom/" \
    --patch_low "${TRAIN_LOW}" \
    --patch_high "${TRAIN_HIGH}" \
    --eval_low "${TEST_LOW}" \
    --eval_high "${TEST_HIGH}" \
    --img_light "low" \
    --resume_path "${PRETRAIN_DECOM_LOW}"

echo "=============================================="
echo "Stage 2/4: Finetune Decomposition (High-light)"
echo "Using pretrained: ${PRETRAIN_DECOM_HIGH}"
echo "=============================================="
# 预训练模型在epoch 2000，微调100 epochs到2100
python decom_training.py --size 48 \
    --epoch 2100 \
    --batch_size 4 \
    --eval_epoch 20 \
    --n_cpu 4 \
    --saving_eval_dir "${EVAL_DIR}/eval_decom/" \
    --decom_model_dir "${CKPT_DIR}/decom/" \
    --patch_low "${TRAIN_LOW}" \
    --patch_high "${TRAIN_HIGH}" \
    --eval_low "${TEST_LOW}" \
    --eval_high "${TEST_HIGH}" \
    --img_light "high" \
    --resume_path "${PRETRAIN_DECOM_HIGH}"

echo "=============================================="
echo "Stage 3/4: Finetune Unfolding Module"
echo "=============================================="
python unfolding_training.py --R_model 'HalfDnCNNSE' --gamma 0.5 \
    --L_model 'Illumination_Alone' --lamda 0.5 \
    --loss_options 'RL2(1.0)-RSSIM(1.0)-RVGG(1.0)-Ltv(20)' \
    --round 3 --batch_size 4 --init 'normal' --epoch 100 \
    --size 48 --eval_epoch 10 \
    --lr 1e-4 --write_imgs 10 \
    --l_R_l2 1.0 --l_R_vgg 1.0 --l_R_ssim 1.0 --l_Ltv 20 \
    --l_Pconstraint 1 --l_Qconstraint 1 \
    --Loffset 0.05 --Roffset 0.05 \
    --milestones 50 80 --freeze_decom --second_stage "False" \
    --Decom_model_low_path "${CKPT_DIR}/decom/low/decom_model.pth" \
    --Decom_model_high_path "${CKPT_DIR}/decom/high/decom_model.pth" \
    --unfolding_model_dir "${CKPT_DIR}/unfolding/" \
    --saving_eval_dir "${EVAL_DIR}/eval_unfolding/" \
    --patch_low "${TRAIN_LOW}" \
    --patch_high "${TRAIN_HIGH}" \
    --eval_low "${TEST_LOW}" \
    --eval_high "${TEST_HIGH}" \
    --log_dir "${LOG_DIR}/unfolding_training_finetune" \
    --gpu_id 0 \
    --pretrain_unfolding_model_path "${PRETRAIN_UNFOLD}"

echo "=============================================="
echo "Stage 4/4: Train Fusion/Adjustment Module"  
echo "=============================================="
# 找到unfolding模型路径
UNFOLD_MODEL=$(ls -t ${CKPT_DIR}/unfolding/*.pth | head -1)
echo "Using unfolding model: ${UNFOLD_MODEL}"

python adjust_L_training.py \
    --loss_options 'ALL' \
    --batch_size 4 --init 'normal' --epoch 100 \
    --size 48 --eval_epoch 10 \
    --lr 1e-4 --write_imgs 10 \
    --milestones 50 80 \
    --Decom_model_low_path "${CKPT_DIR}/decom/low/decom_model.pth" \
    --Decom_model_high_path "${CKPT_DIR}/decom/high/decom_model.pth" \
    --unfolding_model_path "${UNFOLD_MODEL}" \
    --adjust_model_dir "${CKPT_DIR}/adjust/" \
    --saving_eval_dir "${EVAL_DIR}/eval_adjustment/" \
    --patch_low "${TRAIN_LOW}" \
    --patch_high "${TRAIN_HIGH}" \
    --eval_low "${TEST_LOW}" \
    --eval_high "${TEST_HIGH}" \
    --log_dir "${LOG_DIR}/fusion_training_finetune" \
    --gpu_id 0 \
    --pretrain_adjust_model_path "${PRETRAIN_FUSION}"

echo "=============================================="
echo "Training completed!"
echo "Model checkpoints saved to: ${CKPT_DIR}"
echo "=============================================="
