#!/usr/bin/env python3
"""
数据集划分脚本 - 生成统一的 splits/*.txt 文件
使用固定 seed=0，一次生成，永不改动

输出格式：每行一对 low_path|gt_path

Usage:
    python scripts/make_splits.py --data_root data/ --output_dir splits/
"""

import os
import random
import argparse
from pathlib import Path
from typing import List, Tuple

SEED = 0


def get_paired_files(low_dir: str, gt_dir: str) -> List[Tuple[str, str]]:
    """获取配对的低光和正常图像路径"""
    low_path = Path(low_dir)
    gt_path = Path(gt_dir)
    
    if not low_path.exists():
        print(f"Warning: {low_dir} does not exist")
        return []
    if not gt_path.exists():
        print(f"Warning: {gt_dir} does not exist")
        return []
    
    # 获取低光图像
    low_files = sorted([f for f in low_path.iterdir() 
                       if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']])
    
    pairs = []
    for low_file in low_files:
        # 尝试多种匹配方式
        gt_file = None
        # 完全相同文件名
        candidates = [
            gt_path / low_file.name,
            gt_path / (low_file.stem.replace('low', 'normal') + low_file.suffix),
            gt_path / (low_file.stem.replace('Low', 'Normal') + low_file.suffix),
            gt_path / (low_file.stem.replace('low', 'high') + low_file.suffix),
            gt_path / (low_file.stem.replace('Low', 'High') + low_file.suffix),
        ]
        for cand in candidates:
            if cand.exists():
                gt_file = cand
                break
        
        # 如果还没找到，尝试模糊匹配
        if gt_file is None:
            stem = low_file.stem.split('_')[0]  # 取前缀
            for f in gt_path.iterdir():
                if f.stem.startswith(stem):
                    gt_file = f
                    break
        
        if gt_file is not None:
            pairs.append((str(low_file), str(gt_file)))
        else:
            print(f"Warning: No GT found for {low_file}")
    
    return pairs


def split_data(pairs: List[Tuple[str, str]], 
               train_ratio: float = 0.8, 
               val_ratio: float = 0.1,
               seed: int = SEED) -> Tuple[List, List, List]:
    """按比例划分数据集"""
    random.seed(seed)
    shuffled = pairs.copy()
    random.shuffle(shuffled)
    
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train = shuffled[:train_end]
    val = shuffled[train_end:val_end]
    test = shuffled[val_end:]
    
    return train, val, test


def write_split_file(pairs: List[Tuple[str, str]], output_path: str):
    """写入划分文件"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        for low, gt in pairs:
            f.write(f"{low}|{gt}\n")
    
    print(f"Wrote {len(pairs)} pairs to {output_path}")


def create_ratio_splits(pairs: List[Tuple[str, str]], 
                        output_prefix: str,
                        ratios: List[int] = [1, 5, 10, 25, 50, 100],
                        seed: int = SEED):
    """为数据效率实验创建不同比例的训练集"""
    random.seed(seed)
    shuffled = pairs.copy()
    random.shuffle(shuffled)
    
    for ratio in ratios:
        n_samples = max(1, int(len(shuffled) * ratio / 100))
        subset = shuffled[:n_samples]
        output_path = f"{output_prefix}_r{ratio}.txt"
        write_split_file(subset, output_path)


def main():
    parser = argparse.ArgumentParser(description='Generate dataset splits')
    parser.add_argument('--data_root', type=str, default='data/',
                       help='Root directory of datasets')
    parser.add_argument('--output_dir', type=str, default='splits/',
                       help='Output directory for split files')
    parser.add_argument('--seed', type=int, default=SEED,
                       help='Random seed (default: 0, do not change)')
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ========== LOLv2-Rea ==========
    print("\n=== Processing LOLv2-Rea ===")
    lolv2_train_low = data_root / "LOLv2-Rea/Train/Low"
    lolv2_train_gt = data_root / "LOLv2-Rea/Train/Normal"
    lolv2_test_low = data_root / "LOLv2-Rea/Test/Low"
    lolv2_test_gt = data_root / "LOLv2-Rea/Test/Normal"
    
    # 训练集
    lolv2_train_pairs = get_paired_files(str(lolv2_train_low), str(lolv2_train_gt))
    if lolv2_train_pairs:
        train, val, _ = split_data(lolv2_train_pairs, train_ratio=0.9, val_ratio=0.1)
        write_split_file(train, output_dir / "lolv2_rea_train.txt")
        write_split_file(val, output_dir / "lolv2_rea_val.txt")
        # 数据效率实验的比例划分
        create_ratio_splits(train, str(output_dir / "lolv2_rea_train"), 
                           ratios=[1, 5, 10, 25, 50, 100])
    
    # 测试集
    lolv2_test_pairs = get_paired_files(str(lolv2_test_low), str(lolv2_test_gt))
    if lolv2_test_pairs:
        write_split_file(lolv2_test_pairs, output_dir / "lolv2_rea_test.txt")
    
    # ========== LSRW ==========
    print("\n=== Processing LSRW ===")
    lsrw_train_low = data_root / "LSRW/Train/Low"
    lsrw_train_gt = data_root / "LSRW/Train/High"  # LSRW 用 High 而不是 Normal
    lsrw_test_low = data_root / "LSRW/Test/Low"
    lsrw_test_gt = data_root / "LSRW/Test/High"
    
    lsrw_train_pairs = get_paired_files(str(lsrw_train_low), str(lsrw_train_gt))
    if lsrw_train_pairs:
        train, val, _ = split_data(lsrw_train_pairs, train_ratio=0.9, val_ratio=0.1)
        write_split_file(train, output_dir / "lsrw_train.txt")
        write_split_file(val, output_dir / "lsrw_val.txt")
        create_ratio_splits(train, str(output_dir / "lsrw_train"),
                           ratios=[1, 5, 10, 25, 50, 100])
    
    lsrw_test_pairs = get_paired_files(str(lsrw_test_low), str(lsrw_test_gt))
    if lsrw_test_pairs:
        write_split_file(lsrw_test_pairs, output_dir / "lsrw_test.txt")
    
    # ========== BrighteningTrain ==========
    print("\n=== Processing BrighteningTrain ===")
    bright_low = data_root / "BrighteningTrain/low"   # 小写
    bright_gt = data_root / "BrighteningTrain/high"   # 小写
    
    bright_pairs = get_paired_files(str(bright_low), str(bright_gt))
    if bright_pairs:
        # 无官方划分，使用 80/10/10
        train, val, test = split_data(bright_pairs, train_ratio=0.8, val_ratio=0.1)
        write_split_file(train, output_dir / "bright_train.txt")
        write_split_file(val, output_dir / "bright_val.txt")
        write_split_file(test, output_dir / "bright_test.txt")
    
    # ========== LOL-eval15 ==========
    print("\n=== Processing LOL-eval15 ===")
    lol_eval_low = data_root / "LOLv1_eval15/low"   # 小写
    lol_eval_gt = data_root / "LOLv1_eval15/high"   # 小写
    
    # 尝试多个可能的路径
    alt_paths = [
        (data_root / "LOL-eval15/low", data_root / "LOL-eval15/high"),
        (data_root / "LOL_eval15/low", data_root / "LOL_eval15/high"),
        (data_root / "eval15/low", data_root / "eval15/high"),
    ]
    
    eval_pairs = get_paired_files(str(lol_eval_low), str(lol_eval_gt))
    if not eval_pairs:
        for low_p, gt_p in alt_paths:
            eval_pairs = get_paired_files(str(low_p), str(gt_p))
            if eval_pairs:
                break
    
    if eval_pairs:
        write_split_file(eval_pairs, output_dir / "lol_eval15.txt")
    
    # ========== SID (RAW) ==========
    print("\n=== Processing SID ===")
    sid_train = data_root / "SID/train"
    sid_test = data_root / "SID/test"
    
    # SID 是 RAW 数据，结构可能不同，这里做简单处理
    if sid_train.exists():
        # 假设有 input/gt 子目录
        sid_train_pairs = get_paired_files(str(sid_train / "input"), str(sid_train / "gt"))
        if sid_train_pairs:
            write_split_file(sid_train_pairs, output_dir / "sid_train.txt")
    
    if sid_test.exists():
        sid_test_pairs = get_paired_files(str(sid_test / "input"), str(sid_test / "gt"))
        if sid_test_pairs:
            write_split_file(sid_test_pairs, output_dir / "sid_test.txt")
    
    # ========== 生成 Few-shot 划分 ==========
    print("\n=== Generating Few-shot splits ===")
    for dataset, train_file in [
        ("lolv2_rea", output_dir / "lolv2_rea_train.txt"),
        ("lsrw", output_dir / "lsrw_train.txt"),
    ]:
        if train_file.exists():
            with open(train_file, 'r') as f:
                pairs = [line.strip().split('|') for line in f if '|' in line]
            
            random.seed(SEED)
            random.shuffle(pairs)
            
            for k in [1, 5, 10, 50]:
                subset = pairs[:k]
                output_path = output_dir / f"{dataset}_kshot{k}.txt"
                write_split_file(subset, str(output_path))
    
    print("\n=== Done! ===")
    print(f"All split files saved to {output_dir}")


if __name__ == '__main__':
    main()
