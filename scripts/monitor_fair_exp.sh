#!/bin/bash
# 监控公平对比实验训练进度

echo "=========================================="
echo "实验 A 公平对比训练监控"
echo "=========================================="
echo ""

# 检查训练进程
echo "【训练进程】"
ps aux | grep train.py | grep -v grep | awk '{print "PID:", $2, "CPU:", $3"%", "MEM:", $4"%"}'
echo ""

# GPU 状态
echo "【GPU 状态】"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
echo ""

# 训练目录
echo "【训练输出目录】"
if [ -d "runs/A_cross_domain_fair" ]; then
    find runs/A_cross_domain_fair -type d -name checkpoints -exec ls -lh {} \; 2>/dev/null | head -20
else
    echo "等待训练开始..."
fi
echo ""

# 最新 checkpoint
echo "【最新 Checkpoint】"
find runs/A_cross_domain_fair -name "*.pth" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -5 | cut -d' ' -f2-
echo ""

echo "=========================================="
echo "提示："
echo "- 按 Ctrl+C 退出监控"
echo "- TensorBoard: tensorboard --logdir runs/A_cross_domain_fair --port 6006"
echo "=========================================="
