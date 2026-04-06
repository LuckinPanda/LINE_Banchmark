#!/usr/bin/env python3
"""
SID (See-in-the-Dark) 数据集处理脚本
将RAW格式(.ARW)转换为sRGB PNG图像用于低光增强评测

SID数据集结构:
- short/: 短曝光RAW图像（低光）
- long/: 长曝光RAW图像（参考/GT）

Usage:
    # 解压并转换数据集
    python scripts/prepare_sid.py --input /path/to/SID/Sony --output data/SID_sRGB
    
    # 只生成splits文件（已处理）
    python scripts/prepare_sid.py --splits_only --srgb_dir data/SID_sRGB
"""

import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np

try:
    import rawpy
except ImportError:
    print("需要安装 rawpy: pip install rawpy")
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("需要安装 opencv: pip install opencv-python")
    sys.exit(1)


def raw_to_srgb(raw_path: str, output_path: str, use_camera_wb: bool = True) -> bool:
    """
    将RAW图像转换为sRGB PNG
    
    Args:
        raw_path: RAW文件路径 (.ARW/.RAF)
        output_path: 输出PNG路径
        use_camera_wb: 是否使用相机白平衡
    
    Returns:
        是否成功
    """
    try:
        with rawpy.imread(raw_path) as raw:
            # 后处理参数
            rgb = raw.postprocess(
                use_camera_wb=use_camera_wb,
                half_size=False,  # 全分辨率
                no_auto_bright=True,  # 不自动调整亮度
                output_bps=8,  # 8位输出
            )
        
        # 保存为PNG (BGR格式)
        cv2.imwrite(output_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return True
    except Exception as e:
        print(f"转换失败 {raw_path}: {e}")
        return False


def process_sid_dataset(input_dir: str, output_dir: str, subset: str = 'Sony'):
    """
    处理SID数据集
    
    Args:
        input_dir: SID数据集目录 (包含short/和long/子目录)
        output_dir: 输出目录
        subset: 'Sony' 或 'Fuji'
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # 创建输出目录
    (output_path / 'low').mkdir(parents=True, exist_ok=True)
    (output_path / 'high').mkdir(parents=True, exist_ok=True)
    
    # 获取文件扩展名
    ext = '.ARW' if subset == 'Sony' else '.RAF'
    
    # 查找短曝光图像
    short_dir = input_path / 'short'
    long_dir = input_path / 'long'
    
    if not short_dir.exists():
        print(f"错误: 未找到 {short_dir}")
        return
    
    short_files = sorted(short_dir.glob(f'*{ext}'))
    print(f"找到 {len(short_files)} 个短曝光图像")
    
    # 处理每个短曝光图像
    processed = 0
    for short_file in tqdm(short_files, desc="转换RAW到sRGB"):
        # 解析文件名: 10019_00_0.033s.ARW
        name_parts = short_file.stem.split('_')
        if len(name_parts) < 2:
            continue
        
        img_id = name_parts[0]  # 10019
        seq_num = name_parts[1]  # 00
        
        # 对应的长曝光图像
        long_pattern = f"{img_id}_00_*{ext}"
        long_files = list(long_dir.glob(long_pattern))
        
        if not long_files:
            continue
        
        long_file = long_files[0]
        
        # 输出文件名
        out_low = output_path / 'low' / f"{img_id}_{seq_num}.png"
        out_high = output_path / 'high' / f"{img_id}_00.png"
        
        # 转换短曝光
        if not out_low.exists():
            if raw_to_srgb(str(short_file), str(out_low)):
                processed += 1
        
        # 转换长曝光（只需要一次）
        if not out_high.exists():
            raw_to_srgb(str(long_file), str(out_high))
    
    print(f"处理完成: {processed} 个图像")


def create_splits(srgb_dir: str, output_dir: str):
    """
    创建SID测试集splits文件
    
    文件名格式: 10019_00.png
    - 首位 '1' = test, '0' = train, '2' = val
    """
    srgb_path = Path(srgb_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    low_dir = srgb_path / 'low'
    high_dir = srgb_path / 'high'
    
    if not low_dir.exists():
        print(f"错误: 未找到 {low_dir}")
        return
    
    # 分类图像
    train_pairs = []
    val_pairs = []
    test_pairs = []
    
    for low_file in sorted(low_dir.glob('*.png')):
        name = low_file.stem  # 10019_00
        img_id = name.split('_')[0]  # 10019
        
        # 对应的高质量图像
        high_file = high_dir / f"{img_id}_00.png"
        if not high_file.exists():
            continue
        
        # 根据首位数字分类
        first_digit = img_id[0]
        pair = f"{low_file}|{high_file}"
        
        if first_digit == '0':
            train_pairs.append(pair)
        elif first_digit == '1':
            test_pairs.append(pair)
        elif first_digit == '2':
            val_pairs.append(pair)
    
    # 写入splits文件
    if train_pairs:
        with open(output_path / 'sid_train.txt', 'w') as f:
            f.write('\n'.join(train_pairs))
        print(f"训练集: {len(train_pairs)} 对")
    
    if val_pairs:
        with open(output_path / 'sid_val.txt', 'w') as f:
            f.write('\n'.join(val_pairs))
        print(f"验证集: {len(val_pairs)} 对")
    
    if test_pairs:
        with open(output_path / 'sid_test.txt', 'w') as f:
            f.write('\n'.join(test_pairs))
        print(f"测试集: {len(test_pairs)} 对")


def main():
    parser = argparse.ArgumentParser(description='SID数据集处理')
    parser.add_argument('--input', type=str, help='SID RAW数据目录')
    parser.add_argument('--output', type=str, default='data/SID_sRGB', help='sRGB输出目录')
    parser.add_argument('--subset', type=str, default='Sony', choices=['Sony', 'Fuji'])
    parser.add_argument('--splits_only', action='store_true', help='只生成splits文件')
    parser.add_argument('--srgb_dir', type=str, help='已转换的sRGB目录（用于splits_only）')
    parser.add_argument('--splits_dir', type=str, default='splits', help='splits输出目录')
    
    args = parser.parse_args()
    
    if args.splits_only:
        if not args.srgb_dir:
            args.srgb_dir = args.output
        create_splits(args.srgb_dir, args.splits_dir)
    else:
        if not args.input:
            print("请指定 --input 参数")
            return
        
        print(f"处理 SID {args.subset} 数据集...")
        process_sid_dataset(args.input, args.output, args.subset)
        
        print(f"\n生成splits文件...")
        create_splits(args.output, args.splits_dir)


if __name__ == '__main__':
    main()
