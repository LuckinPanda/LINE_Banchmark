#!/usr/bin/env python3
"""
Experiment B: Data Efficiency - Complete Evaluation Pipeline
Runs inference on all checkpoints and generates CSV tables + curve plots
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
from tqdm import tqdm
import cv2

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

METHODS = ['Zero-DCE++', 'SCI', 'RUAS', 'Ours']
RATIOS = [1, 5, 10, 25, 50, 100]

DATASETS = {
    'lolv2': {
        'name': 'LOLv2-Rea',
        'test_list': 'splits/lolv2_rea_test.txt'
    },
    'lsrw': {
        'name': 'LSRW',
        'test_list': 'splits/lsrw_test.txt'
    }
}


def load_model(method: str, ckpt_path: Path, config: dict = None):
    """Load model from checkpoint"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Ensure RUAS path is in sys.path for ReLLIE
    RUAS_PATH = PROJECT_ROOT.parent / "RUAS"
    if RUAS_PATH.exists() and str(RUAS_PATH) not in sys.path:
        sys.path.insert(0, str(RUAS_PATH))
    
    # Ensure SCI path is in sys.path (CVPR version)
    SCI_PATH = PROJECT_ROOT.parent / "SCI" / "CVPR"
    if SCI_PATH.exists() and str(SCI_PATH) not in sys.path:
        sys.path.insert(0, str(SCI_PATH))
    
    if method == 'Zero-DCE++':
        from scripts.models.zerodce import ZeroDCEWrapper
        model = ZeroDCEWrapper(config or {})
    elif method == 'SCI':
        # Create SCI model directly with proper imports (using CVPR version)
        try:
            from model import Network as SCINetwork
            
            class SCIWrapperDirect(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = SCINetwork(stage=3)
                
                def forward(self, x):
                    # CVPR version returns (ilist, rlist, inlist, attlist)
                    ilist, rlist, inlist, attlist = self.model(x)
                    # rlist contains reflectance (enhanced images), use the last one
                    if rlist:
                        return rlist[-1]
                    return x
            
            model = SCIWrapperDirect()
            print("Loaded original SCI model (CVPR) for evaluation")
        except Exception as e:
            print(f"Warning: Could not import SCI model: {e}")
            from scripts.models.sci import SCIWrapper
            model = SCIWrapper(config or {})
    elif method == 'RUAS':
        # Create RUAS model directly with proper imports
        try:
            from model_enhance.model import Network as RUASNetwork
            
            class RUASWrapperDirect(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = RUASNetwork()
                
                def forward(self, x):
                    u_list, t_list, _ = self.model(x)
                    return u_list[-1]
            
            model = RUASWrapperDirect()
            print("Loaded original RUAS model for evaluation")
        except ImportError as e:
            print(f"Warning: Could not import RUAS model: {e}")
            from scripts.models.ruas import RUASWrapper
            model = RUASWrapper(config or {})
    elif method == 'Ours':
        from scripts.models.ours import OursWrapper
        model = OursWrapper(config or {})
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        state_dict = ckpt
    
    # Try loading directly first, handle key prefix mismatches if needed
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        # Try removing 'model.' prefix from state_dict keys
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_key = k[6:]  # Remove 'model.' prefix
                new_state_dict[new_key] = v
            else:
                new_state_dict[k] = v
        
        # Try again with modified state_dict
        try:
            model.load_state_dict(new_state_dict)
        except RuntimeError:
            # If still fails, try adding 'model.' prefix
            new_state_dict = {'model.' + k: v for k, v in state_dict.items()}
            model.load_state_dict(new_state_dict)
    
    model = model.to(device)
    model.eval()
    return model, device


def run_inference(model, device, test_list: str, output_dir: Path):
    """Run inference on test set"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(test_list) as f:
        pairs = [line.strip().split('|') for line in f if line.strip()]
    
    with torch.no_grad():
        for low_path, gt_path in tqdm(pairs, desc="Inference", ncols=80, leave=False):
            # Read image
            img = cv2.imread(low_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # To tensor
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            
            # Inference
            try:
                output = model(img_t)
                if isinstance(output, dict):
                    output = output.get('I_hat', output.get('output', list(output.values())[0]))
            except Exception as e:
                print(f"Error processing {low_path}: {e}")
                continue
            
            # Save
            output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
            output = (np.clip(output, 0, 1) * 255).astype(np.uint8)
            output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            
            out_name = Path(low_path).stem + '.png'
            cv2.imwrite(str(output_dir / out_name), output)


def compute_metrics(pred_dir: Path, test_list: str) -> dict:
    """Compute PSNR, SSIM, LPIPS metrics"""
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
    except:
        lpips_fn = None
    
    with open(test_list) as f:
        pairs = [line.strip().split('|') for line in f if line.strip()]
    
    psnr_list, ssim_list, lpips_list = [], [], []
    
    for low_path, gt_path in pairs:
        pred_path = pred_dir / (Path(low_path).stem + '.png')
        
        if not pred_path.exists():
            continue
        
        pred = cv2.imread(str(pred_path))
        gt = cv2.imread(gt_path)
        
        if pred is None or gt is None:
            continue
        
        # Ensure same size
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
        
        psnr_list.append(psnr_fn(gt, pred, data_range=255))
        ssim_list.append(ssim_fn(gt, pred, channel_axis=2, data_range=255))
        
        if lpips_fn:
            pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 * 2 - 1
            gt_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 * 2 - 1
            with torch.no_grad():
                lpips_list.append(lpips_fn(pred_t, gt_t).item())
    
    return {
        'PSNR': np.mean(psnr_list) if psnr_list else 0,
        'SSIM': np.mean(ssim_list) if ssim_list else 0,
        'LPIPS': np.mean(lpips_list) if lpips_list else 0
    }


def evaluate_all(dataset_key: str):
    """Evaluate all methods and ratios for a dataset"""
    dataset = DATASETS[dataset_key]
    dataset_name = dataset['name']
    test_list = PROJECT_ROOT / dataset['test_list']
    exp_dir = PROJECT_ROOT / 'runs' / 'B_data_eff'
    pred_base = PROJECT_ROOT / 'results' / 'pred' / 'exp_B' / dataset_key
    
    print(f"\n{'='*60}")
    print(f"Evaluating Experiment B: {dataset_name}")
    print(f"{'='*60}")
    
    results = []
    
    for method in METHODS:
        print(f"\n--- {method} ---")
        for ratio in RATIOS:
            # Find checkpoint
            ckpt_path = exp_dir / method / dataset_name / 'seed0' / f'bs16_crop256_iters4k_r{ratio}' / 'checkpoints' / 'final.pth'
            
            if not ckpt_path.exists():
                print(f"  r{ratio}%: Checkpoint not found at {ckpt_path}")
                continue
            
            pred_dir = pred_base / method / f'r{ratio}'
            
            # Run inference if not done
            if not pred_dir.exists() or len(list(pred_dir.glob('*.png'))) == 0:
                print(f"  r{ratio}%: Running inference...")
                try:
                    model, device = load_model(method, ckpt_path)
                    run_inference(model, device, str(test_list), pred_dir)
                    del model
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"  r{ratio}%: Inference failed - {e}")
                    continue
            
            # Compute metrics
            metrics = compute_metrics(pred_dir, str(test_list))
            print(f"  r{ratio}%: PSNR={metrics['PSNR']:.2f}, SSIM={metrics['SSIM']:.4f}, LPIPS={metrics['LPIPS']:.4f}")
            
            results.append({
                'Dataset': dataset_name,
                'Method': method,
                'Ratio': ratio,
                'PSNR': metrics['PSNR'],
                'SSIM': metrics['SSIM'],
                'LPIPS': metrics['LPIPS']
            })
    
    return pd.DataFrame(results)


def save_csv_table(df: pd.DataFrame, output_path: Path):
    """Save results as CSV"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")


def plot_curves(df: pd.DataFrame, output_path: Path, metric: str = 'PSNR'):
    """Plot data efficiency curves"""
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = {'Zero-DCE++': '#1f77b4', 'SCI': '#ff7f0e', 'ReLLIE': '#2ca02c', 'Ours': '#d62728'}
    markers = {'Zero-DCE++': 'o', 'SCI': 's', 'ReLLIE': '^', 'Ours': 'D'}
    
    for method in METHODS:
        method_df = df[df['Method'] == method].sort_values('Ratio')
        if not method_df.empty:
            ax.plot(method_df['Ratio'], method_df[metric], 
                   marker=markers.get(method, 'o'),
                   color=colors.get(method, 'gray'),
                   label=method, linewidth=2, markersize=8)
    
    ax.set_xlabel('Training Data Ratio (%)', fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f'Data Efficiency: {df["Dataset"].iloc[0]}', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.set_xticks(RATIOS)
    ax.set_xticklabels([str(r) for r in RATIOS])
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['lolv2', 'lsrw', 'all'], default='all')
    args = parser.parse_args()
    
    datasets = ['lolv2', 'lsrw'] if args.dataset == 'all' else [args.dataset]
    
    for dataset_key in datasets:
        df = evaluate_all(dataset_key)
        
        if not df.empty:
            # Save CSV
            csv_path = PROJECT_ROOT / 'results' / 'tables' / f'Table_B_dataeff_{dataset_key}.csv'
            save_csv_table(df, csv_path)
            
            # Plot curves
            for metric in ['PSNR', 'SSIM']:
                plot_path = PROJECT_ROOT / 'results' / 'plots' / f'B_curve_{dataset_key}_{metric.lower()}.png'
                plot_curves(df, plot_path, metric)
    
    print("\n" + "="*60)
    print("Experiment B Evaluation Complete!")
    print("="*60)


if __name__ == '__main__':
    main()
