#!/usr/bin/env python3
"""
统一评测脚本 - 计算 PSNR/SSIM/LPIPS/NIQE

Usage:
    python scripts/eval_metrics.py \
        --pred runs/A_in_domain/Ours/LOLv2-Rea/seed0/bs16_crop256_iters200k/pred/LOLv2-Rea \
        --list splits/lolv2_rea_test.txt \
        --out results/tables/A_lolv2.csv

    # 追加模式
    python scripts/eval_metrics.py --pred <PRED> --list <LIST> --out results/tables/A_lolv2.csv --append
"""

import os
import sys
import csv
import argparse
from pathlib import Path
from tqdm import tqdm

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.metrics import MetricsAccumulator


def load_image(path: str) -> torch.Tensor:
    """加载图像为 tensor"""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img).unsqueeze(0)


def evaluate(args):
    """评测主函数"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 读取文件列表
    pairs = []
    with open(args.list, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or '|' not in line:
                continue
            low_path, gt_path = line.split('|', 1)
            pairs.append((low_path.strip(), gt_path.strip()))
    
    pred_dir = Path(args.pred)
    
    # 初始化指标累积器
    metrics_acc = MetricsAccumulator(
        use_lpips=args.use_lpips,
        use_niqe=args.use_niqe,
        device=device
    )
    
    # 预加载 LPIPS 模型（只加载一次）
    from scripts.utils.metrics import compute_metrics, LPIPSMetric
    lpips_model = LPIPSMetric(device=device) if args.use_lpips else None
    
    # 逐图评测
    per_image_results = []
    
    print(f"Evaluating {len(pairs)} images...")
    
    for low_path, gt_path in tqdm(pairs):
        name = Path(low_path).stem
        
        # 尝试多种预测路径
        pred_candidates = [
            pred_dir / f"{name}.png",
            pred_dir / f"{name}.jpg",
            pred_dir / Path(low_path).name,
        ]
        
        pred_path = None
        for cand in pred_candidates:
            if cand.exists():
                pred_path = cand
                break
        
        if pred_path is None:
            print(f"Warning: Prediction not found for {name}")
            continue
        
        # 加载图像
        try:
            pred = load_image(str(pred_path))
            gt = load_image(gt_path)
        except Exception as e:
            print(f"Warning: Error loading images for {name}: {e}")
            continue
        
        # 确保尺寸匹配
        if pred.shape != gt.shape:
            # Resize prediction to match GT
            pred = torch.nn.functional.interpolate(
                pred, size=gt.shape[2:],
                mode='bilinear', align_corners=False
            )
        
        # 计算指标（使用预加载的 lpips_model）
        metrics = compute_metrics(pred, gt, lpips_model, args.use_niqe)
        
        metrics_acc.psnr_list.append(metrics['psnr'])
        metrics_acc.ssim_list.append(metrics['ssim'])
        metrics_acc.lpips_list.append(metrics['lpips'])
        metrics_acc.niqe_list.append(metrics['niqe'])
        
        per_image_results.append({
            'name': name,
            **metrics
        })
    
    # 计算平均值
    avg_metrics = metrics_acc.compute()
    
    # 打印结果
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"PSNR:  {avg_metrics['psnr']:.4f}")
    print(f"SSIM:  {avg_metrics['ssim']:.4f}")
    print(f"LPIPS: {avg_metrics['lpips']:.4f}")
    if args.use_niqe:
        print(f"NIQE:  {avg_metrics['niqe']:.4f}")
    print("=" * 60)
    
    # 保存结果
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 确定模式
    mode = 'a' if args.append and out_path.exists() else 'w'
    write_header = mode == 'w' or not out_path.exists()
    
    # 获取元数据
    dataset = args.dataset or pred_dir.parent.name
    method = args.method or pred_dir.parents[3].name if len(pred_dir.parents) > 3 else 'Unknown'
    train_set = args.train_set or pred_dir.parents[2].name if len(pred_dir.parents) > 2 else 'Unknown'
    
    # 写入 CSV
    with open(out_path, mode, newline='') as f:
        writer = csv.writer(f)
        
        if write_header:
            writer.writerow(['Dataset', 'Method', 'TrainSet', 'PSNR', 'SSIM', 'LPIPS', 'NIQE', 'Notes'])
        
        writer.writerow([
            dataset,
            method,
            train_set,
            f"{avg_metrics['psnr']:.4f}",
            f"{avg_metrics['ssim']:.4f}",
            f"{avg_metrics['lpips']:.4f}",
            f"{avg_metrics['niqe']:.4f}" if args.use_niqe else '-',
            args.notes or ''
        ])
    
    print(f"Results saved to {out_path}")
    
    # 保存逐图结果
    if args.save_per_image:
        per_image_path = out_path.with_stem(out_path.stem + '_per_image')
        with open(per_image_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['name', 'psnr', 'ssim', 'lpips', 'niqe'])
            writer.writeheader()
            writer.writerows(per_image_results)
        print(f"Per-image results saved to {per_image_path}")
    
    return avg_metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate image quality metrics')
    parser.add_argument('--pred', type=str, required=True,
                       help='Directory containing predicted images')
    parser.add_argument('--list', type=str, required=True,
                       help='Path to test list file')
    parser.add_argument('--out', type=str, required=True,
                       help='Output CSV file path')
    parser.add_argument('--append', action='store_true',
                       help='Append to existing CSV file')
    parser.add_argument('--use_lpips', action='store_true', default=True,
                       help='Compute LPIPS')
    parser.add_argument('--use_niqe', action='store_true',
                       help='Compute NIQE')
    parser.add_argument('--save_per_image', action='store_true',
                       help='Save per-image results')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Dataset name for CSV')
    parser.add_argument('--method', type=str, default=None,
                       help='Method name for CSV')
    parser.add_argument('--train_set', type=str, default=None,
                       help='Training set name for CSV')
    parser.add_argument('--notes', type=str, default='',
                       help='Notes column')
    args = parser.parse_args()
    
    evaluate(args)


if __name__ == '__main__':
    main()
