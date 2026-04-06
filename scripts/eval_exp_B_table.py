#!/usr/bin/env python3
"""
实验 B：评测脚本
计算 PSNR/SSIM/LPIPS/MAE，输出 CSV + 打印透视表

用法：
  python scripts/eval_exp_B_table.py
  python scripts/eval_exp_B_table.py --methods Zero-DCE++ SCI
  python scripts/eval_exp_B_table.py --ratios 15 30 100
  python scripts/eval_exp_B_table.py --testsets LOLv2-Rea LSRW
  python scripts/eval_exp_B_table.py --force   # 重新计算覆盖 CSV
"""

import sys, argparse, csv
import numpy as np
import cv2
import torch
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import get_test_dataset_paths
from scripts.utils.metrics import LPIPSMetric, compute_psnr, compute_ssim, compute_mae

ALL_METHODS = ['Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net', 'Ours']
ALL_RATIOS  = [15, 20, 30, 50, 75, 80, 100]

TESTSET_OUTDIR = {
    'LOLv2-Rea':        'lolv2_rea',
    'LSRW':             'lsrw',
    'BrighteningTrain': 'brightening',
    'LOLv1':            'lolv1',
}

PRED_BASE  = PROJECT_ROOT / 'results/pred/B'
TABLES_DIR = PROJECT_ROOT / 'results/tables'
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_one(method, ratio, testset, lpips_fn, verbose=True):
    pred_dir = PRED_BASE / method / f"r{ratio}" / TESTSET_OUTDIR[testset]
    if not pred_dir.exists():
        if verbose:
            print(f"  ⚠️  预测目录不存在: {pred_dir}")
        return None

    input_paths, gt_paths = get_test_dataset_paths(testset)

    psnr_list, ssim_list, lpips_list, mae_list = [], [], [], []
    n_missing = 0

    for img_path, gt_path in tqdm(
            zip(input_paths, gt_paths),
            total=len(input_paths),
            desc=f"  {method}/r{ratio}/{testset}",
            leave=False):

        pred_file = pred_dir / (img_path.stem + '.png')
        if not pred_file.exists():
            for ext in ['.jpg', '.jpeg']:
                alt = pred_dir / (img_path.stem + ext)
                if alt.exists():
                    pred_file = alt
                    break

        if not pred_file.exists():
            n_missing += 1
            continue

        pred = cv2.imread(str(pred_file), cv2.IMREAD_COLOR)
        if pred is None:
            n_missing += 1
            continue
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if gt_path is not None:
            gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
            if gt is None:
                continue
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

            pred_t = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0)
            gt_t   = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0)

            psnr_list.append(compute_psnr(pred_t, gt_t))
            ssim_list.append(compute_ssim(pred_t, gt_t))
            lpips_list.append(lpips_fn.compute(pred_t, gt_t))
            mae_list.append(compute_mae(pred, gt))

    if not psnr_list:
        if verbose:
            print(f"  ⚠️  {method}/r{ratio}/{testset}: 无有效预测 (缺失={n_missing})")
        return None

    if n_missing > 0 and verbose:
        print(f"  ⚠️  {method}/r{ratio}/{testset}: {n_missing} 张缺失")

    return {
        'method':   method,
        'ratio':    ratio,
        'testset':  testset,
        'n_images': len(psnr_list),
        'PSNR':     round(float(np.mean(psnr_list)), 4),
        'SSIM':     round(float(np.mean(ssim_list)), 4),
        'LPIPS':    round(float(np.mean(lpips_list)), 4),
        'MAE':      round(float(np.mean(mae_list)), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--ratios', nargs='+', type=int, default=ALL_RATIOS)
    parser.add_argument('--testsets', nargs='+',
                        default=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'LOLv1'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    out_csv = TABLES_DIR / 'TableB_dataeff.csv'
    existing_keys = set()
    if out_csv.exists() and not args.force:
        print(f"⚠️  {out_csv} 已存在，追加新结果（用 --force 完全覆盖）")
        import csv as _csv
        with open(out_csv, newline='', encoding='utf-8') as f:
            for row in _csv.DictReader(f):
                existing_keys.add((row['method'], int(row['ratio']), row['testset']))

    lpips_fn = LPIPSMetric(device=args.device)
    all_results = []

    for method in args.methods:
        print(f"\n【{method}】")
        for ratio in sorted(args.ratios):
            for testset in args.testsets:
                key = (method, ratio, testset)
                if key in existing_keys and not args.force:
                    print(f"  [已有] r{ratio}%/{testset}，跳过")
                    continue
                r = evaluate_one(method, ratio, testset, lpips_fn)
                if r:
                    all_results.append(r)
                    print(f"  r{ratio:3d}% {testset:20s}: "
                          f"PSNR={r['PSNR']:.4f}  SSIM={r['SSIM']:.4f}  "
                          f"LPIPS={r['LPIPS']:.4f}  MAE={r['MAE']:.4f}")

    if not all_results:
        print("\n⚠️  没有新结果，请先运行推理脚本")
        return

    fieldnames = ['method', 'ratio', 'testset', 'n_images', 'PSNR', 'SSIM', 'LPIPS', 'MAE']
    mode = 'w' if (args.force or not out_csv.exists()) else 'a'
    with open(out_csv, mode, newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        if mode == 'w':
            writer.writeheader()
        writer.writerows(all_results)
    print(f"\n✓ 结果已保存: {out_csv}")

    try:
        import pandas as pd
        df = pd.read_csv(out_csv)
        for testset in args.testsets:
            sub = df[df['testset'] == testset]
            if sub.empty:
                continue
            print(f"\n=== PSNR @ {testset} ===")
            pivot = sub.pivot(index='method', columns='ratio', values='PSNR')
            print(pivot.to_string())
    except Exception as e:
        print(f"透视表打印失败: {e}")

    print("\n" + "=" * 60)
    print("✓ 实验 B 评测完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
