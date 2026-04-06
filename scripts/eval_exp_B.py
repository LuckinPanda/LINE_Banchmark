#!/usr/bin/env python3
"""
Experiment B: Evaluate data efficiency results and generate tables/plots.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def find_checkpoints(exp_dir: Path, methods: list, ratios: list, dataset: str) -> dict:
    """Find all trained checkpoints for each method and ratio."""
    results = {}
    
    for method in methods:
        results[method] = {}
        for ratio in ratios:
            # Try different possible checkpoint paths
            paths_to_try = [
                exp_dir / method / dataset / f"seed0/r{ratio}/checkpoints/final.pth",
                exp_dir / method / dataset / f"seed0/bs16_crop256_iters4k/checkpoints/final.pth",
                exp_dir / method / dataset / f"seed0/checkpoints/final.pth",
            ]
            
            ckpt = None
            for p in paths_to_try:
                if p.exists():
                    ckpt = p
                    break
            
            results[method][ratio] = ckpt
    
    return results


def run_inference_and_eval(ckpt: Path, method: str, split_file: str, 
                           output_dir: Path, dataset_name: str) -> dict:
    """Run inference and compute metrics for a single checkpoint."""
    import torch
    import cv2
    from tqdm import tqdm
    
    # Import evaluation metrics
    from scripts.utils.metrics import LPIPSMetric
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run inference
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model (simplified - would need proper model loading)
    print(f"  Evaluating {method}...")
    
    # Read split file
    with open(split_file) as f:
        pairs = [line.strip().split('|') for line in f if line.strip()]
    
    # Compute metrics
    psnr_list, ssim_list, lpips_list = [], [], []
    
    # For now, return placeholder if inference not implemented
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(device)
        
        for low_path, gt_path in tqdm(pairs, desc=f"  {method}", ncols=80):
            pred_path = output_dir / f"{Path(low_path).stem}.png"
            
            if pred_path.exists():
                pred = cv2.imread(str(pred_path))
                gt = cv2.imread(gt_path)
                
                if pred is not None and gt is not None:
                    psnr_list.append(psnr(gt, pred))
                    ssim_list.append(ssim(gt, pred, channel_axis=2))
                    
                    # LPIPS
                    pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 * 2 - 1
                    gt_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 * 2 - 1
                    with torch.no_grad():
                        lpips_list.append(lpips_fn(pred_t, gt_t).item())
        
        if psnr_list:
            return {
                'PSNR': np.mean(psnr_list),
                'SSIM': np.mean(ssim_list),
                'LPIPS': np.mean(lpips_list)
            }
    except Exception as e:
        print(f"  Warning: {e}")
    
    return None


def collect_results(exp_dir: Path, methods: list, ratios: list, 
                    dataset: str, test_split: str) -> pd.DataFrame:
    """Collect evaluation results for all methods and ratios."""
    results = []
    
    for method in methods:
        for ratio in ratios:
            # Find prediction directory
            pred_dir = exp_dir.parent / "results" / "pred" / f"B_{method}" / f"{dataset}_r{ratio}"
            
            # Evaluate if predictions exist
            if pred_dir.exists():
                metrics = run_inference_and_eval(
                    None, method, test_split, pred_dir, dataset
                )
                if metrics:
                    results.append({
                        'Method': method,
                        'Ratio': ratio,
                        'PSNR': metrics['PSNR'],
                        'SSIM': metrics['SSIM'],
                        'LPIPS': metrics['LPIPS']
                    })
            else:
                # Check for results from run directory
                run_dir = exp_dir / method / dataset / f"seed0"
                # Add placeholder for missing results
                results.append({
                    'Method': method,
                    'Ratio': ratio,
                    'PSNR': None,
                    'SSIM': None,
                    'LPIPS': None
                })
    
    return pd.DataFrame(results)


def plot_curves(df: pd.DataFrame, output_path: Path, dataset_name: str):
    """Generate data efficiency curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    metrics = ['PSNR', 'SSIM', 'LPIPS']
    ylabels = ['PSNR (dB)', 'SSIM', 'LPIPS']
    higher_better = [True, True, False]
    
    colors = {
        'Ours': '#1f77b4',
        'Zero-DCE++': '#ff7f0e',
        'SCI': '#2ca02c',
        'RUAS': '#d62728'
    }
    markers = {
        'Ours': 'o',
        'Zero-DCE++': 's',
        'SCI': '^',
        'RUAS': 'D'
    }
    
    methods = df['Method'].unique()
    ratios = sorted(df['Ratio'].unique())
    
    for ax, metric, ylabel, hb in zip(axes, metrics, ylabels, higher_better):
        for method in methods:
            method_df = df[df['Method'] == method].sort_values('Ratio')
            valid_df = method_df.dropna(subset=[metric])
            
            if len(valid_df) > 0:
                ax.plot(valid_df['Ratio'], valid_df[metric], 
                       marker=markers.get(method, 'o'),
                       color=colors.get(method, 'gray'),
                       label=method, linewidth=2, markersize=8)
        
        ax.set_xlabel('Training Data Ratio (%)', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xscale('log')
        ax.set_xticks(ratios)
        ax.set_xticklabels([str(r) for r in ratios])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
    
    plt.suptitle(f'Data Efficiency on {dataset_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Experiment B results')
    parser.add_argument('--exp_dir', type=str, 
                       default='runs/B_data_eff',
                       help='Experiment directory')
    parser.add_argument('--dataset', type=str, default='lolv2',
                       choices=['lolv2', 'lsrw'],
                       help='Dataset to evaluate')
    args = parser.parse_args()
    
    exp_dir = Path(args.exp_dir)
    
    methods = ['Ours', 'Zero-DCE++', 'SCI', 'RUAS']
    ratios = [1, 5, 10, 25, 50, 100]
    
    if args.dataset == 'lolv2':
        dataset_name = 'LOLv2-Rea'
        test_split = 'splits/lolv2_rea_test.txt'
        output_csv = 'results/tables/Table_B_dataeff_lolv2.csv'
        output_plot = 'results/plots/B_curve_lolv2.png'
    else:
        dataset_name = 'LSRW'
        test_split = 'splits/lsrw_test.txt'
        output_csv = 'results/tables/Table_B_dataeff_lsrw.csv'
        output_plot = 'results/plots/B_curve_lsrw.png'
    
    # Collect results
    print(f"Collecting results for {dataset_name}...")
    df = collect_results(exp_dir, methods, ratios, dataset_name, test_split)
    
    # Save CSV
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved results to {output_csv}")
    
    # Generate plots
    Path(output_plot).parent.mkdir(parents=True, exist_ok=True)
    if not df['PSNR'].isna().all():
        plot_curves(df, Path(output_plot), dataset_name)
    else:
        print("No valid results to plot yet")
    
    # Print summary
    print("\n" + "="*60)
    print(f"Data Efficiency Results - {dataset_name}")
    print("="*60)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
