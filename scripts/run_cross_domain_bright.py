#!/usr/bin/env python3
"""
Cross-domain evaluation on BrighteningTrain test set
Uses models trained on LOLv2-Rea (100% data) from Experiment B
"""

import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Methods and their checkpoints (trained on LOLv2-Rea with 100% data)
METHODS = {
    'Ours': 'runs/B_data_eff/Ours/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth',
    'Zero-DCE++': 'runs/B_data_eff/Zero-DCE++/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth',
    'SCI': 'runs/B_data_eff/SCI/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth',
    'RUAS': 'runs/B_data_eff/RUAS/LOLv2-Rea/seed0/bs16_crop256_iters4k_r100/checkpoints/final.pth',
    'Retinex-Net': None,  # Uses URetinex-Net++ pretrained model
}

TEST_LIST = 'splits/bright_test.txt'
OUTPUT_DIR = 'results/pred'
DATASET_NAME = 'brightening'


def run_inference():
    """Run inference for all methods on BrighteningTrain test set"""
    print("=" * 60)
    print("Cross-domain Evaluation on BrighteningTrain")
    print("=" * 60)
    
    for method, ckpt in METHODS.items():
        if method == 'Retinex-Net':
            continue  # Handled separately
        ckpt_path = PROJECT_ROOT / ckpt
        if not ckpt_path.exists():
            print(f"[SKIP] {method}: checkpoint not found at {ckpt_path}")
            continue
        
        out_dir = PROJECT_ROOT / OUTPUT_DIR / method / DATASET_NAME
        out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n[{method}] Running inference...")
        cmd = [
            sys.executable, str(PROJECT_ROOT / 'scripts/infer.py'),
            '--ckpt', str(ckpt_path),
            '--list', str(PROJECT_ROOT / TEST_LIST),
            '--out', str(out_dir)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"[{method}] Inference completed: {out_dir}")
        else:
            print(f"[{method}] Inference failed: {result.stderr[:200]}")


def run_traditional_methods():
    """Run traditional methods (Classic-Retinex, LIME, NPE) on BrighteningTrain"""
    print("\n" + "=" * 60)
    print("Running Traditional Methods on BrighteningTrain")
    print("=" * 60)
    
    # Check if traditional inference script exists
    trad_script = PROJECT_ROOT / 'scripts/infer_traditional.py'
    if not trad_script.exists():
        print("[SKIP] Traditional inference script not found")
        return
    
    for method in ['Classic-Retinex', 'LIME', 'NPE']:
        out_dir = PROJECT_ROOT / OUTPUT_DIR / method / DATASET_NAME
        out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n[{method}] Running inference...")
        cmd = [
            sys.executable, str(trad_script),
            '--method', method,
            '--list', str(PROJECT_ROOT / TEST_LIST),
            '--out', str(out_dir)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"[{method}] Inference completed: {out_dir}")
        else:
            print(f"[{method}] Inference failed: {result.stderr[:200]}")


def run_retinex_net():
    """Run Retinex-Net (URetinex-Net++) on BrighteningTrain"""
    print("\n" + "=" * 60)
    print("Running Retinex-Net on BrighteningTrain")
    print("=" * 60)
    
    retinex_script = PROJECT_ROOT / 'scripts/models/retinex_net.py'
    if not retinex_script.exists():
        print("[SKIP] Retinex-Net script not found")
        return
    
    out_dir = PROJECT_ROOT / OUTPUT_DIR / 'Retinex-Net' / DATASET_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[Retinex-Net] Running inference...")
    cmd = [
        sys.executable, str(retinex_script),
        '--list', str(PROJECT_ROOT / TEST_LIST),
        '--out', str(out_dir),
        '--ratio', '5.0'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"[Retinex-Net] Inference completed: {out_dir}")
    else:
        print(f"[Retinex-Net] Inference failed: {result.stderr[:200]}")


def compute_metrics():
    """Compute metrics for all methods"""
    print("\n" + "=" * 60)
    print("Computing Metrics")
    print("=" * 60)
    
    output_csv = PROJECT_ROOT / 'results/tables/cross_domain_brightening.csv'
    
    # Initialize CSV
    with open(output_csv, 'w') as f:
        f.write("Dataset,Method,TrainSet,PSNR,SSIM,LPIPS,NIQE,Notes\n")
    
    all_methods = ['Ours', 'Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net', 'Classic-Retinex', 'LIME', 'NPE']
    
    for method in all_methods:
        pred_dir = PROJECT_ROOT / OUTPUT_DIR / method / DATASET_NAME
        if not pred_dir.exists() or len(list(pred_dir.glob('*.png'))) == 0:
            print(f"[SKIP] {method}: no predictions found")
            continue
        
        train_set = 'LOLv2-Rea' if method in ['Ours', 'Zero-DCE++', 'SCI', 'RUAS'] else ('LOL' if method == 'Retinex-Net' else '-')
        
        print(f"\n[{method}] Computing metrics...")
        cmd = [
            sys.executable, str(PROJECT_ROOT / 'scripts/eval_metrics.py'),
            '--pred', str(pred_dir),
            '--list', str(PROJECT_ROOT / TEST_LIST),
            '--out', str(output_csv),
            '--method', method,
            '--dataset', 'BrighteningTrain',
            '--trainset', train_set,
            '--append'
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"[{method}] Metrics computed")
        else:
            print(f"[{method}] Metrics failed: {result.stderr[:200]}")
    
    print(f"\nResults saved to: {output_csv}")
    
    # Print results
    if output_csv.exists():
        print("\n" + "=" * 60)
        print("Results Summary")
        print("=" * 60)
        with open(output_csv) as f:
            print(f.read())


if __name__ == '__main__':
    os.chdir(PROJECT_ROOT)
    
    run_inference()
    run_retinex_net()
    run_traditional_methods()
    compute_metrics()
