#!/usr/bin/env python3
"""
实验 A 评估脚本
计算所有测试集的 PSNR、SSIM、LPIPS、MAE 指标
"""

import os
import sys
import argparse
import csv
from pathlib import Path
from tqdm import tqdm
import numpy as np

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.metrics import compute_psnr, compute_ssim, compute_lpips, compute_mae
from scripts.utils.dataset import get_test_dataset_paths


def evaluate_method(method: str, testset: str, pred_dir: str, output_csv: Path):
    """评估单个方法在单个测试集上的指标"""
    pred_path = Path(pred_dir) / method / testset
    
    # 获取测试集路径
    img_paths, gt_paths = get_test_dataset_paths(testset)
    
    # 检查是否有 GT
    has_gt = len(gt_paths) > 0 and gt_paths[0] is not None
    
    if not has_gt and testset == 'DICM':
        print(f"⚠️  {testset} 无 GT，跳过定量评估")
        return
    
    results = []
    
    print(f"评估：{method} - {testset}")
    print(f"预测：{pred_path}")
    print(f"图像数：{len(img_paths)}")
    print("")
    
    for idx in tqdm(range(len(img_paths)), desc="计算指标"):
        p = img_paths[idx]
        img_name = p.parent.name if p.stem.lower() == 'input' else p.stem
        pred_file = pred_path / f"{img_name}.png"
        
        if not pred_file.exists():
            print(f"⚠️  预测文件不存在：{pred_file}")
            continue
        
        # 读取预测
        pred = np.array(Image.open(pred_file)).astype(np.float32) / 255.0
        
        if has_gt:
            gt_file = gt_paths[idx]
            gt = np.array(Image.open(gt_file)).astype(np.float32) / 255.0
            
            # 计算指标
            psnr = compute_psnr(pred, gt)
            ssim = compute_ssim(pred, gt)
            lpips = compute_lpips(pred, gt)
            mae = compute_mae(pred, gt)
            
            results.append({
                'Method': method,
                'TestSet': testset,
                'Image': img_name,
                'PSNR': psnr,
                'SSIM': ssim,
                'LPIPS': lpips,
                'MAE': mae
            })
    
    # 计算平均指标
    if results:
        avg_psnr = np.mean([r['PSNR'] for r in results])
        avg_ssim = np.mean([r['SSIM'] for r in results])
        avg_lpips = np.mean([r['LPIPS'] for r in results])
        avg_mae = np.mean([r['MAE'] for r in results])
        
        print(f"PSNR: {avg_psnr:.4f} dB")
        print(f"SSIM: {avg_ssim:.4f}")
        print(f"LPIPS: {avg_lpips:.4f}")
        print(f"MAE: {avg_mae:.4f}")
        print("")
        
        # 写入 CSV
        with open(output_csv, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['Method', 'TestSet', 'PSNR', 'SSIM', 'LPIPS', 'MAE', 'Notes'])
            if f.tell() == 0:
                writer.writeheader()
            
            writer.writerow({
                'Method': method,
                'TestSet': testset,
                'PSNR': avg_psnr,
                'SSIM': avg_ssim,
                'LPIPS': avg_lpips,
                'MAE': avg_mae,
                'Notes': 'Reference-free' if method != 'Retinex-Net' else 'Supervised'
            })


def evaluate_all(output_dir: str):
    """评估所有方法和测试集"""
    methods = ['Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net', 'LIME', 'NPE', 'Classic-Retinex']
    testsets = ['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'DICM', 'SID_sRGB', 'SICE']
    
    output_csv = Path(output_dir) / 'Table1_main.csv'
    
    # 清空 CSV
    if output_csv.exists():
        output_csv.unlink()
    
    print("========================================")
    print("实验 A 评估")
    print("========================================")
    print("")
    
    for method in methods:
        for testset in testsets:
            evaluate_method(method, testset, output_dir, output_csv)
    
    print("========================================")
    print(f"✓ 评估完成！")
    print(f"结果：{output_csv}")
    print("========================================")


def main():
    parser = argparse.ArgumentParser(description='Evaluation script for Experiment A')
    parser.add_argument('--output', type=str, default='results/pred/A_lolv1',
                       help='Prediction output directory')
    
    args = parser.parse_args()
    
    evaluate_all(args.output)


if __name__ == '__main__':
    main()
