#!/bin/bash
# SID数据集完整处理流程
# 在下载完成后运行此脚本

set -e

DATASETS_DIR="/home/yannayanna/datasets"
BENCHMARK_DIR="/home/yannayanna/projects/llie_benchmark"
SID_DIR="$DATASETS_DIR/SID"

echo "============================================================"
echo "SID数据集处理流程"
echo "============================================================"

# 1. 检查下载状态
if [ ! -f "$SID_DIR/Sony.zip" ]; then
    echo "错误: Sony.zip 未找到，请先下载"
    exit 1
fi

ZIP_SIZE=$(du -b "$SID_DIR/Sony.zip" | cut -f1)
if [ "$ZIP_SIZE" -lt 20000000000 ]; then
    echo "警告: Sony.zip 可能下载不完整 (当前大小: $(du -h $SID_DIR/Sony.zip | cut -f1))"
    echo "预期大小: ~25GB"
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 2. 解压
echo ""
echo "[1/4] 解压 Sony.zip..."
cd "$SID_DIR"
if [ ! -d "Sony" ]; then
    unzip -q Sony.zip
    echo "解压完成"
else
    echo "已存在 Sony 目录，跳过解压"
fi

# 3. 创建符号链接
echo ""
echo "[2/4] 创建符号链接..."
cd "$BENCHMARK_DIR"
mkdir -p data
if [ ! -L "data/SID_Sony" ]; then
    ln -s "$SID_DIR/Sony" data/SID_Sony
    echo "创建链接: data/SID_Sony -> $SID_DIR/Sony"
fi

# 4. RAW转sRGB
echo ""
echo "[3/4] RAW转换为sRGB (这需要较长时间)..."
mkdir -p data/SID_sRGB
python scripts/prepare_sid.py \
    --input "$SID_DIR/Sony" \
    --output data/SID_sRGB \
    --subset Sony

# 5. 创建splits
echo ""
echo "[4/4] 创建splits文件..."
python scripts/prepare_sid.py \
    --splits_only \
    --srgb_dir data/SID_sRGB \
    --splits_dir splits

echo ""
echo "============================================================"
echo "SID数据集处理完成!"
echo "============================================================"
echo "测试集splits: splits/sid_test.txt"
echo "可以运行跨域测试了"
