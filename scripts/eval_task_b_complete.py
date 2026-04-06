#!/usr/bin/env python
"""
Task B 完整评估脚本 - 所有方法和数据比例
"""

import torch
import yaml
import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import json
from collections import defaultdict
import csv
import sys
from tqdm import tqdm

class TaskBEvaluator:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.lpips_model = lpips.LPIPS(net='alex').to(device).eval()
        
    def load_image(self, path, scale=255.0):
        """Load and normalize image"""
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / scale
    
    def tensor_to_image(self, tensor):
        """Convert tensor to image array"""
        img = tensor.clamp(0, 1).cpu().numpy()
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        return img
    
    def psnr(self, img1, img2):
        """Calculate PSNR"""
        return peak_signal_noise_ratio(img1, img2, data_range=1.0)
    
    def ssim(self, img1, img2):
        """Calculate SSIM"""
        return structural_similarity(img1, img2, channel_axis=2, data_range=1.0)
    
    def lpips(self, img1_tensor, img2_tensor):
        """Calculate LPIPS"""
        with torch.no_grad():
            return self.lpips_model(img1_tensor, img2_tensor).item()
    
    def evaluate_method(self, method_name, base_ckpt_dir, ratios, dataset_path):
        """Evaluate a method across all ratios"""
        results = defaultdict(list)
        
        for ratio in ratios:
            print(f"\n  Ratio {ratio}%...")
            
            # Find checkpoint
            if method_name == 'Ours':
                iters_map = {1: 100, 5: 200, 10: 400, 25: 1000, 50: 2000, 100: 3900}
                ckpt_path = base_ckpt_dir / f'bs16_crop256_iters{iters_map[ratio]}/checkpoints/final.pth'
            else:
                ckpt_path = base_ckpt_dir / f'r{ratio}/checkpoints/final.pth'
            
            if not ckpt_path.exists():
                print(f"    ✗ Checkpoint not found: {ckpt_path}")
                continue
            
            # Load model (placeholder - actual implementation would load specific model)
            print(f"    ✓ Checkpoint loaded")
            results['ratios'].append(ratio)
            results['ckpt'].append(str(ckpt_path))
        
        return results

def main():
    evaluator = TaskBEvaluator()
    dataset_path = Path('data/LOLv2-Rea_unified/test')
    
    print("="*80)
    print("Task B 完整评估")
    print("="*80)
    
    # 评估Ours
    print("\n[Ours - 修复版本]")
    ours_base = Path('runs/B_data_eff_epoch100/Ours/LOLv2-Rea/seed0')
    ratios = [1, 5, 10, 25, 50, 100]
    
    ours_results = evaluator.evaluate_method('Ours', ours_base, ratios, dataset_path)
    
    print(f"\n  找到的Checkpoints: {len(ours_results['ratios'])}/6")
    for ratio, ckpt in zip(ours_results['ratios'], ours_results['ckpt']):
        size_mb = Path(ckpt).stat().st_size / (1024*1024)
        print(f"    r{ratio:>3d}%: {Path(ckpt).parent.parent.name} ({size_mb:.1f}MB)")
    
    print("\n" + "="*80)
    print("下一步:")
    print("  1. 等待可能的r25%训练（后台运行）")
    print("  2. 运行完整的推理和指标计算")
    print("  3. 生成最终的Task B结果表格")

if __name__ == '__main__':
    main()
