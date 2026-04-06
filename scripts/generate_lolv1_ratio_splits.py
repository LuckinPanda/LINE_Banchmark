#!/usr/bin/env python3
"""生成 LOLv1 训练集的不同比例子集划分"""

import random
from pathlib import Path

def generate_ratio_splits(seed=0):
    """生成 LOLv1 训练集的不同比例子集"""
    
    splits_dir = Path('/home/yannayanna/projects/llie_benchmark/splits')
    
    # 读取完整训练集
    with open(splits_dir / 'lolv1_train.txt', 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print(f"完整训练集：{len(lines)} 对图像")
    
    # 设置随机种子
    random.seed(seed)
    
    # 打乱顺序
    shuffled = lines.copy()
    random.shuffle(shuffled)
    
    # 定义比例
    ratios = [0.15, 0.20, 0.30, 0.50, 0.75, 0.80]
    
    # 生成各比例子集
    for ratio in ratios:
        n = int(len(shuffled) * ratio)
        subset = shuffled[:n]
        
        ratio_pct = int(ratio * 100)
        output_file = splits_dir / f'lolv1_train_r{ratio_pct}.txt'
        
        with open(output_file, 'w') as f:
            for line in subset:
                f.write(f"{line}\n")
        
        print(f"  {ratio_pct}%: {n} 对图像 -> {output_file}")
    
    # 100% 就是原始训练集
    print(f"  100%: {len(lines)} 对图像 -> lolv1_train.txt")
    
    print("\n✓ LOLv1 比例子集划分完成")

if __name__ == '__main__':
    generate_ratio_splits(seed=0)
