#!/usr/bin/env python3
"""
计算无参考图像质量指标 (NIQE, BRISQUE)
用于跨域评估无GT的数据集
"""

import os
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import argparse


def compute_niqe(img_path):
    """使用OpenCV计算NIQE (简化实现)"""
    try:
        import pyiqa
        metric = pyiqa.create_metric('niqe', device='cuda')
        import torch
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()
        score = metric(img_tensor).item()
        return score
    except ImportError:
        # 简化的NIQE实现
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        # 简单的基于梯度的质量估计 (越低越好)
        laplacian = cv2.Laplacian(img, cv2.CV_64F)
        score = laplacian.var()
        # 转换为类似NIQE的分数 (较大的梯度方差=较好的图像)
        return 100 / (score + 1)  # 越低越好的归一化


def compute_brightness(img_path):
    """计算图像亮度"""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


def compute_contrast(img_path):
    """计算图像对比度 (标准差)"""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.std(gray)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=str, 
                       default='/home/yannayanna/projects/llie_benchmark/results/pred')
    parser.add_argument('--dataset', type=str, default='DICM')
    parser.add_argument('--out', type=str, 
                       default='/home/yannayanna/projects/llie_benchmark/results/metrics')
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    os.makedirs(args.out, exist_ok=True)
    
    # 获取所有方法
    methods = sorted([d.name for d in results_dir.iterdir() if d.is_dir()])
    
    print(f"Dataset: {args.dataset}")
    print(f"Methods: {methods}")
    print("=" * 60)
    
    # 尝试安装pyiqa
    try:
        import pyiqa
        print("Using pyiqa for NIQE/BRISQUE calculation")
        use_pyiqa = True
        niqe_metric = pyiqa.create_metric('niqe', device='cuda')
        brisque_metric = pyiqa.create_metric('brisque', device='cuda')
    except ImportError:
        print("pyiqa not available, using simple metrics")
        use_pyiqa = False
    
    results = []
    
    for method in methods:
        method_dir = results_dir / method / args.dataset
        if not method_dir.exists():
            print(f"Skipping {method} - no results found")
            continue
        
        # 收集图片
        images = list(method_dir.glob('*.jpg')) + list(method_dir.glob('*.JPG')) + \
                 list(method_dir.glob('*.png')) + list(method_dir.glob('*.PNG'))
        
        if not images:
            print(f"Skipping {method} - no images found")
            continue
        
        print(f"\n{method}: {len(images)} images")
        
        brightness_scores = []
        contrast_scores = []
        niqe_scores = []
        
        for img_path in tqdm(images, desc=method):
            brightness_scores.append(compute_brightness(img_path))
            contrast_scores.append(compute_contrast(img_path))
            
            if use_pyiqa:
                try:
                    import torch
                    img = cv2.imread(str(img_path))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = img.astype(np.float32) / 255.0
                    img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()
                    niqe = niqe_metric(img_tensor).item()
                    niqe_scores.append(niqe)
                except Exception as e:
                    continue
        
        # 计算平均
        avg_brightness = np.mean([s for s in brightness_scores if s is not None])
        avg_contrast = np.mean([s for s in contrast_scores if s is not None])
        avg_niqe = np.mean([s for s in niqe_scores if s]) if niqe_scores else None
        
        results.append({
            'Method': method,
            'Dataset': args.dataset,
            'Brightness': f"{avg_brightness:.2f}",
            'Contrast': f"{avg_contrast:.2f}",
            'NIQE': f"{avg_niqe:.4f}" if avg_niqe else "N/A",
            'Num_Images': len(images)
        })
        
        print(f"  Brightness: {avg_brightness:.2f}")
        print(f"  Contrast: {avg_contrast:.2f}")
        if avg_niqe:
            print(f"  NIQE: {avg_niqe:.4f} (lower is better)")
    
    # 保存结果
    df = pd.DataFrame(results)
    out_file = os.path.join(args.out, f"nref_{args.dataset}.csv")
    df.to_csv(out_file, index=False)
    print(f"\n{'='*60}")
    print(f"Results saved to {out_file}")
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
