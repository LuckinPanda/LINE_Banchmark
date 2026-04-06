#!/usr/bin/env python3
"""
Evaluate Ours on LOLv2-Rea data efficiency (任务B)
固定epoch版本（B_data_eff_epoch100）的评估脚本
"""

import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import json

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.metrics import compute_psnr, compute_ssim
try:
    import lpips
    HAS_LPIPS = True
except:
    HAS_LPIPS = False


def load_model(ckpt_path, device='cuda'):
    """加载模型"""
    from scripts.models.ours import OursWrapper
    model = OursWrapper({})
    
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        state_dict = ckpt
    
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_key = k[6:]
                new_state_dict[new_key] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
    
    model = model.to(device)
    model.eval()
    return model


def run_inference(model, test_list, output_dir, device='cuda'):
    """运行推理"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(test_list) as f:
        pairs = [line.strip().split('|') for line in f if line.strip()]
    
    with torch.no_grad():
        for low_path, gt_path in tqdm(pairs, desc="Inference", ncols=80, leave=False):
            img = cv2.imread(low_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            
            try:
                output = model(img_t)
                if isinstance(output, dict):
                    output = output.get('I_hat', output.get('output', list(output.values())[0]))
            except Exception as e:
                print(f"Error: {low_path}: {e}")
                continue
            
            output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
            output = (np.clip(output, 0, 1) * 255).astype(np.uint8)
            output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            
            out_name = Path(low_path).stem + '.png'
            cv2.imwrite(str(output_dir / out_name), output)


def compute_metrics(pred_dir, test_list):
    """计算指标"""
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if HAS_LPIPS:
        lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(device)
    else:
        lpips_fn = None
    
    with open(test_list) as f:
        pairs = [line.strip().split('|') for line in f if line.strip()]
    
    psnr_list, ssim_list, lpips_list = [], [], []
    
    for low_path, gt_path in pairs:
        pred_path = Path(pred_dir) / (Path(low_path).stem + '.png')
        
        if not pred_path.exists():
            continue
        
        pred = cv2.imread(str(pred_path))
        gt = cv2.imread(gt_path)
        
        if pred is None or gt is None:
            continue
        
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
        'PSNR': float(np.mean(psnr_list)) if psnr_list else 0.0,
        'SSIM': float(np.mean(ssim_list)) if ssim_list else 0.0,
        'LPIPS': float(np.mean(lpips_list)) if lpips_list else 0.0
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    test_list = PROJECT_ROOT / 'splits/lolv2_rea_test.txt'
    exp_dir = PROJECT_ROOT / 'runs/B_data_eff_epoch100/Ours/LOLv2-Rea/seed0'
    pred_base = PROJECT_ROOT / 'results/pred/exp_B_epoch100/lolv2/Ours'
    
    # 映射iters到ratio（根据checkpoint命名规则）
    ratio_map = {
        'bs16_crop256_iters100': 1,      # 1% * 620 samples / 16 = 38.75 -> 39 steps, 100 -> ~2.6 epoch
        'bs16_crop256_iters200': 5,      # 5% * 620 samples / 16 = 193.75 -> 194 steps, 200 -> ~1 epoch
        'bs16_crop256_iters400': 10,     # 10%
        'bs16_crop256_iters2k': 25,      # 25%
        'bs16_crop256_iters3k': 50,      # 50%
        'bs16_crop256_iters6200': 100    # 100% * 620 samples / 16 = 38.75 -> 39 steps * 100 epoch = 3900
    }
    
    # 实际的checkpoint
    actual_ckpts = {
        run_dir.name: run_dir
        for run_dir in exp_dir.iterdir()
        if run_dir.is_dir() and 'iters' in run_dir.name
    }
    
    print(f"Found {len(actual_ckpts)} checkpoint dirs:")
    for name in sorted(actual_ckpts.keys()):
        ckpt_path = actual_ckpts[name] / 'checkpoints/final.pth'
        if ckpt_path.exists():
            print(f"  {name} -> {ckpt_path.stat().st_size / 1e6:.1f}MB")
    
    results = []
    
    for run_dir_name, run_dir in sorted(actual_ckpts.items()):
        ckpt_path = run_dir / 'checkpoints/final.pth'
        
        if not ckpt_path.exists():
            continue
        
        # 通过iters值反推ratio
        if 'iters100' in run_dir_name:
            ratio = 1
        elif 'iters200' in run_dir_name:
            ratio = 5
        elif 'iters400' in run_dir_name:
            ratio = 10
        elif 'iters2k' in run_dir_name:
            ratio = 25
        elif 'iters3k' in run_dir_name:
            ratio = 50
        elif 'iters6' in run_dir_name or 'iters6200' in run_dir_name:
            ratio = 100
        else:
            print(f"Unknown ratio for {run_dir_name}, skipping")
            continue
        
        pred_dir = pred_base / f'r{ratio}'
        
        # 推理
        print(f"\n[{ratio}%] Loading {ckpt_path}...")
        model = load_model(ckpt_path, device)
        
        print(f"[{ratio}%] Running inference...")
        run_inference(model, str(test_list), pred_dir, device)
        del model
        torch.cuda.empty_cache()
        
        # 评估
        print(f"[{ratio}%] Computing metrics...")
        metrics = compute_metrics(pred_dir, str(test_list))
        
        print(f"[{ratio}%] PSNR={metrics['PSNR']:.4f}, SSIM={metrics['SSIM']:.4f}, LPIPS={metrics['LPIPS']:.4f}")
        
        results.append({
            'Dataset': 'LOLv2-Rea',
            'Method': 'Ours',
            'Ratio': ratio,
            'PSNR': metrics['PSNR'],
            'SSIM': metrics['SSIM'],
            'LPIPS': metrics['LPIPS']
        })
    
    if results:
        df = pd.DataFrame(results)
        
        # 保存CSV
        csv_path = PROJECT_ROOT / 'runs/B_data_eff_epoch100/results/Table_B_ours_lolv2_epoch100.csv'
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Saved: {csv_path}")
        
        # 保存JSON（与旧结果对比）
        json_path = PROJECT_ROOT / 'runs/B_data_eff_epoch100/results/metrics_ours_lolv2_epoch100.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Saved: {json_path}")
        
        # 打印表格
        print("\n" + "="*70)
        print("Experiment B (Fixed Epoch=100): Ours on LOLv2-Rea")
        print("="*70)
        print(df.to_string(index=False))
        print("="*70)


if __name__ == '__main__':
    main()
