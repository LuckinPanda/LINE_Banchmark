#!/bin/bash
# 实验 A 训练监控脚本

echo "=========================================="
echo "实验 A 训练监控"
echo "=========================================="
echo ""

# 监控函数
monitor_training() {
    while true; do
        clear
        echo "=========================================="
        echo "实验 A 训练进度监控"
        echo "更新时间：$(date '+%Y-%m-%d %H:%M:%S')"
        echo "=========================================="
        echo ""
        
        # 检查训练进程
        echo "📊 训练进程状态:"
        echo "----------------------------------------"
        ps aux | grep "train.py" | grep -v grep | grep -v monitor || echo "无训练进程运行"
        echo ""
        
        # 显示各模型训练状态
        echo "📈 模型训练进度:"
        echo "----------------------------------------"
        
        METHODS=("Zero-DCE++" "SCI" "RUAS" "Retinex-Net")
        RUN_DIR="runs/A_lolv1_cross_domain"
        
        for METHOD in "${METHODS[@]}"; do
            # 查找最新的运行子目录
            SEED_DIR="$RUN_DIR/$METHOD/LOLv1/seed0"
            
            if [ -d "$SEED_DIR" ]; then
                # 找到最新的子目录 (bs16_crop256_iters200k)
                LATEST_SUBDIR=$(ls -t "$SEED_DIR" 2>/dev/null | head -1)
                
                if [ -n "$LATEST_SUBDIR" ]; then
                    CKPT_DIR="$SEED_DIR/$LATEST_SUBDIR/checkpoints"
                    
                    # 检查 checkpoint
                    LATEST_CKPT=$(ls -t "$CKPT_DIR"/*.pth 2>/dev/null | head -1)
                    
                    if [ -n "$LATEST_CKPT" ]; then
                        LAST_MODIFIED=$(stat -c %y "$LATEST_CKPT" 2>/dev/null | cut -d'.' -f1)
                        CKPT_NAME=$(basename "$LATEST_CKPT")
                        echo "✓ $METHOD: $CKPT_NAME - $LAST_MODIFIED"
                        
                        # 显示最新迭代数
                        if [[ "$CKPT_NAME" =~ epoch_([0-9]+) ]]; then
                            echo "   Epoch: ${BASH_REMATCH[1]}"
                        fi
                    else
                        echo "⏳ $METHOD: 等待第一个 checkpoint..."
                    fi
                    
                    # 显示 TensorBoard 日志
                    LOG_DIR="$SEED_DIR/$LATEST_SUBDIR/logs"
                    if [ -d "$LOG_DIR" ]; then
                        EVENTS=$(ls "$LOG_DIR"/events.out.tfevents.* 2>/dev/null | wc -l)
                        echo "   TensorBoard logs: $EVENTS files"
                    fi
                else
                    echo "⏸️  $METHOD: 未开始"
                fi
            else
                echo "⏸️  $METHOD: 未开始"
            fi
        done
        
        echo ""
        echo "💾 GPU 使用状态:"
        echo "----------------------------------------"
        nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "N/A"
        
        echo ""
        echo "📊 磁盘使用:"
        echo "----------------------------------------"
        du -sh "$RUN_DIR" 2>/dev/null | awk '{print "总大小: " $1}' || echo "N/A"
        
        echo ""
        echo "=========================================="
        echo "按 Ctrl+C 退出监控"
        echo "刷新间隔：10 秒"
        echo "=========================================="
        
        sleep 10
    done
}

# 运行监控
monitor_training
