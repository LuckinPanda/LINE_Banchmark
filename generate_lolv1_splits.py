#!/usr/bin/env python3
"""生成 LOLv1 的训练/测试/验证划分文件"""

from pathlib import Path

def generate_lolv1_splits():
    """生成 LOLv1 的数据划分文件"""
    
    splits_dir = Path('/home/yannayanna/projects/llie_benchmark/splits')
    lolv1_train_dir = Path('/home/yannayanna/projects/llie_benchmark/data/LOLv1_train')
    lolv1_test_dir = Path('/home/yannayanna/projects/llie_benchmark/data/LOLv1_eval15')
    
    # 训练集（LOLv1-Train: 485 对）
    train_low = sorted((lolv1_train_dir / 'low').glob('*.png'))
    train_high = sorted((lolv1_train_dir / 'high').glob('*.png'))
    
    print(f"LOLv1 训练集：{len(train_low)} 对图像")
    
    with open(splits_dir / 'lolv1_train.txt', 'w') as f:
        for low, high in zip(train_low, train_high):
            low_rel = f"data/LOLv1_train/low/{low.name}"
            high_rel = f"data/LOLv1_train/high/{high.name}"
            f.write(f"{low_rel}|{high_rel}\n")
    
    # 测试集（LOLv1-Eval15: 15 对）
    test_low = sorted((lolv1_test_dir / 'low').glob('*.png'))
    test_high = sorted((lolv1_test_dir / 'high').glob('*.png'))
    
    print(f"LOLv1 测试集：{len(test_low)} 对图像")
    
    with open(splits_dir / 'lolv1_test.txt', 'w') as f:
        for low, high in zip(test_low, test_high):
            low_rel = f"data/LOLv1_eval15/low/{low.name}"
            high_rel = f"data/LOLv1_eval15/high/{high.name}"
            f.write(f"{low_rel}|{high_rel}\n")
    
    # 验证集（从训练集中取最后 50 个）
    val_low = train_low[-50:]
    val_high = train_high[-50:]
    train_low = train_low[:-50]
    train_high = train_high[:-50]
    
    print(f"LOLv1 验证集：{len(val_low)} 对图像")
    print(f"LOLv1 训练集（调整后）: {len(train_low)} 对图像")
    
    # 重新写入训练集（排除验证集）
    with open(splits_dir / 'lolv1_train.txt', 'w') as f:
        for low, high in zip(train_low, train_high):
            low_rel = f"data/LOLv1_train/low/{low.name}"
            high_rel = f"data/LOLv1_train/high/{high.name}"
            f.write(f"{low_rel}|{high_rel}\n")
    
    # 写入验证集
    with open(splits_dir / 'lolv1_val.txt', 'w') as f:
        for low, high in zip(val_low, val_high):
            low_rel = f"data/LOLv1_train/low/{low.name}"
            high_rel = f"data/LOLv1_train/high/{high.name}"
            f.write(f"{low_rel}|{high_rel}\n")
    
    print("✓ LOLv1 划分文件生成完成")
    print(f"  - splits/lolv1_train.txt ({len(train_low)} 对)")
    print(f"  - splits/lolv1_val.txt ({len(val_low)} 对)")
    print(f"  - splits/lolv1_test.txt ({len(test_low)} 对)")

if __name__ == '__main__':
    generate_lolv1_splits()
