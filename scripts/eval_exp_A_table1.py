#!/usr/bin/env python3
"""
实验 A - Table-1 评测脚本
在所有测试集+方法上计算 PSNR/SSIM/LPIPS/MAE，输出 CSV 表格。

用法:
  python scripts/eval_exp_A_table1.py
  python scripts/eval_exp_A_table1.py --methods Zero-DCE++ SCI RUAS Retinex-Net
  python scripts/eval_exp_A_table1.py --force   # 覆盖已有结果
"""

import os, sys, argparse, csv
import numpy as np
import cv2
import torch
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import get_test_dataset_paths, NO_GT_SETS
from scripts.utils.metrics import LPIPSMetric, compute_psnr, compute_ssim, compute_mae

# ============================================================
# 配置
# ============================================================

ALL_METHODS = ['LIME', 'NPE', 'Classic-Retinex', 'Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net', 'Ours']

# 输出目录名（与 infer_exp_A_deep.py 保持一致）
TESTSET_OUTDIR = {
    'LOLv2-Rea':        'lolv2_rea',
    'LSRW':             'lsrw',
    'BrighteningTrain': 'brightening',
    'DICM':             'DICM',
    'SID_sRGB':         'SID_sRGB',
    'lol_eval15':       'lol_eval15',
    'SICE':             'sice',
}

PRED_BASE    = PROJECT_ROOT / 'results/pred'
TABLES_DIR   = PROJECT_ROOT / 'results/tables'
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 评测单个方法+测试集
# ============================================================
def evaluate_one(method: str, testset: str, lpips_fn, verbose: bool = True):
    pred_dir = PRED_BASE / method / TESTSET_OUTDIR[testset]
    if not pred_dir.exists():
        if verbose:
            print(f"  ⚠️  预测目录不存在: {pred_dir}")
        return None

    input_paths, gt_paths = get_test_dataset_paths(testset)
    has_gt = testset not in NO_GT_SETS and gt_paths[0] is not None

    psnr_list, ssim_list, lpips_list, mae_list = [], [], [], []

    for img_path, gt_path in tqdm(
            zip(input_paths, gt_paths),
            total=len(input_paths),
            desc=f"  {method}/{testset}",
            leave=False):

        img_stem = img_path.parent.name if img_path.stem.lower() == 'input' else img_path.stem
        pred_file = pred_dir / (img_stem + '.png')
        if not pred_file.exists():
            # 尝试同名不同后缀
            for ext in ['.jpg', '.jpeg']:
                alt = pred_dir / (img_path.stem + ext)
                if alt.exists():
                    pred_file = alt
                    break

        if not pred_file.exists():
            continue

        pred = cv2.imread(str(pred_file), cv2.IMREAD_COLOR)
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if has_gt and gt_path is not None:
            gt = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
            if gt is None:
                continue
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            # 尺寸对齐
            if pred.shape != gt.shape:
                pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

            pred_t = torch.from_numpy(pred.transpose(2,0,1)).unsqueeze(0)
            gt_t   = torch.from_numpy(gt.transpose(2,0,1)).unsqueeze(0)

            psnr_list.append(compute_psnr(pred_t, gt_t))
            ssim_list.append(compute_ssim(pred_t, gt_t))
            lpips_list.append(lpips_fn.compute(pred_t, gt_t))
            mae_list.append(compute_mae(pred, gt))

    if not psnr_list and has_gt:
        if verbose:
            print(f"  ⚠️  没有有效预测文件: {method}/{testset}")
        return None

    result = {
        'method': method,
        'testset': testset,
        'n_images': len(psnr_list) if has_gt else len(list(pred_dir.glob('*.png'))),
        'has_gt': has_gt,
    }
    if has_gt:
        result.update({
            'PSNR':  round(np.mean(psnr_list), 4),
            'SSIM':  round(np.mean(ssim_list), 4),
            'LPIPS': round(np.mean(lpips_list), 4),
            'MAE':   round(np.mean(mae_list), 4),
        })
    else:
        result.update({'PSNR': 'N/A', 'SSIM': 'N/A', 'LPIPS': 'N/A', 'MAE': 'N/A'})

    return result


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', default=ALL_METHODS)
    parser.add_argument('--testsets', nargs='+',
                        default=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'DICM', 'SID_sRGB', 'lol_eval15', 'SICE'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force', action='store_true', help='覆盖已有 CSV')
    args = parser.parse_args()

    out_csv = TABLES_DIR / 'Table1_main.csv'
    if out_csv.exists() and not args.force:
        print(f"⚠️  {out_csv} 已存在，用 --force 覆盖")

    lpips_fn = LPIPSMetric(device=args.device)

    all_results = []
    for method in args.methods:
        print(f"\n【{method}】")
        for testset in args.testsets:
            r = evaluate_one(method, testset, lpips_fn)
            if r:
                all_results.append(r)
                if r['has_gt']:
                    print(f"  {testset:20s}: PSNR={r['PSNR']:.4f}  SSIM={r['SSIM']:.4f}  LPIPS={r['LPIPS']:.4f}  MAE={r['MAE']:.4f}")
                else:
                    print(f"  {testset:20s}: 无GT，仅保存预测文件")

    # 写 CSV（upsert：保留旧数据，更新本次计算的方法）
    if all_results:
        fieldnames = ['method', 'testset', 'n_images', 'PSNR', 'SSIM', 'LPIPS', 'MAE']
        import pandas as _pd
        new_df = _pd.DataFrame(all_results)
        if out_csv.exists():
            old_df = _pd.read_csv(out_csv)
            # 删除旧数据中本次更新的方法，再追加新数据
            updated_methods = new_df['method'].unique().tolist()
            old_df = old_df[~old_df['method'].isin(updated_methods)]
            merged = _pd.concat([old_df, new_df], ignore_index=True)
        else:
            merged = new_df
        merged.to_csv(out_csv, index=False)
        print(f"\n✓ Table-1 已保存: {out_csv}")

        # 生成 pivot 美观表格
        try:
            import pandas as pd
            df = pd.read_csv(out_csv)
            for metric in ['PSNR', 'SSIM', 'LPIPS', 'MAE']:
                print(f"\n=== {metric} ===")
                pivot = df[df['PSNR'] != 'N/A'][['method','testset',metric]].pivot(
                    index='method', columns='testset', values=metric)
                print(pivot.to_string())
        except Exception:
            pass
    else:
        print("⚠️  没有任何结果，请先运行推理脚本")

    print("\n" + "=" * 60)
    print("✓ 评测完成")


if __name__ == '__main__':
    main()
