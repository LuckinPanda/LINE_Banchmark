#!/usr/bin/env python3
"""
实验 B：数据效率推理脚本
LOLv1 不同比例训练 → 测试集（LOLv2-Rea, LSRW, BrighteningTrain）

用法：
  python scripts/infer_exp_B.py                          # 全量推理
  python scripts/infer_exp_B.py --methods Zero-DCE++ SCI
  python scripts/infer_exp_B.py --ratios 15 30 50 100
  python scripts/infer_exp_B.py --testsets LOLv2-Rea LSRW
  python scripts/infer_exp_B.py --skip_done              # 跳过已有预测的组合
"""

import os, sys, argparse, time, math
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import get_test_dataset_paths

EPOCHS     = 150
BATCH_SIZE = 16

METHOD_DIR_A = {
    "Zero-DCE++":  "Zero-DCE++",
    "SCI":         "SCI",
    "RUAS":        "RUAS",
    "Retinex-Net": "retinexnet",
}

RATIO_SPLITS = {
    15:  'splits/lolv1_train_r15.txt',
    20:  'splits/lolv1_train_r20.txt',
    30:  'splits/lolv1_train_r30.txt',
    50:  'splits/lolv1_train_r50.txt',
    75:  'splits/lolv1_train_r75.txt',
    80:  'splits/lolv1_train_r80.txt',
}

TESTSET_OUTDIR = {
    "LOLv2-Rea":        "lolv2_rea",
    "LSRW":             "lsrw",
    "BrighteningTrain": "brightening",
    "LOLv1":            "lolv1",
}

RESULTS_BASE = PROJECT_ROOT / "results/pred/B"


def count_lines(filepath):
    with open(filepath) as f:
        return sum(1 for l in f if l.strip())


def compute_iters(n_samples):
    return math.ceil(n_samples / BATCH_SIZE) * EPOCHS


def iters_to_str(iters):
    if iters >= 1000:
        return f"{iters // 1000}k"
    return str(iters)


def get_ckpt_path(method, ratio):
    if ratio == 100:
        return (PROJECT_ROOT / "runs" / "A_cross_domain_fair" /
                METHOD_DIR_A[method] / "LOLv1" / "seed0" /
                "bs16_crop256_iters4k" / "checkpoints" / "best.pth")
    split_path = PROJECT_ROOT / RATIO_SPLITS[ratio]
    n = count_lines(split_path)
    iters = compute_iters(n)
    iters_str = iters_to_str(iters)
    method_dir = METHOD_DIR_A.get(method, method)
    return (PROJECT_ROOT / "runs" / "B_data_eff" / method_dir /
            f"LOLv1_r{ratio}" / "seed0" /
            f"bs{BATCH_SIZE}_crop256_iters{iters_str}" /
            "checkpoints" / "best.pth")


def load_model_from_ckpt(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    config = ckpt['config']
    method = config.get('method', '')

    for _mod in ['model', 'model_enhance', 'model_enhance.model']:
        sys.modules.pop(_mod, None)

    if method in ('zero-dce++', 'zerodcepp', 'Zero-DCE++'):
        from scripts.models.zerodce import ZeroDCEWrapper
        model = ZeroDCEWrapper(config)
    elif method in ('sci', 'SCI'):
        from scripts.models.sci import SCIWrapper
        model = SCIWrapper(config)
    elif method in ('ruas', 'RUAS'):
        from scripts.models.ruas import RUASWrapper
        model = RUASWrapper(config)
    elif method in ('retinexnet', 'Retinex-Net', 'retinex-net'):
        from scripts.models.retinexnet_train import RetinexNetWrapper
        model = RetinexNetWrapper(config)
    else:
        raise ValueError(f"未知方法: {method}")

    state = ckpt['model_state_dict']
    try:
        model.load_state_dict(state)
    except RuntimeError:
        model_keys = set(model.state_dict().keys())
        ckpt_keys  = set(state.keys())
        if not model_keys & ckpt_keys:
            if all(k.startswith('model.') for k in list(ckpt_keys)[:5]):
                state = {k[len('model.'):]: v for k, v in state.items()}
            else:
                state = {'model.' + k: v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        print(f"  ⚠  key remap applied for {method}")

    model.eval()
    return model


def save_image(tensor, path):
    img = tensor.clamp(0, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr)


def run_inference(method, ratio, testset, device, skip_done=True):
    ckpt_path = get_ckpt_path(method, ratio)
    if not ckpt_path.exists():
        print(f"  ⚠️  Checkpoint 不存在: {ckpt_path}")
        return False

    out_dir = RESULTS_BASE / method / f"r{ratio}" / TESTSET_OUTDIR[testset]
    out_dir.mkdir(parents=True, exist_ok=True)

    if skip_done:
        existing = list(out_dir.glob('*.png')) + list(out_dir.glob('*.jpg'))
        if existing:
            input_paths, _ = get_test_dataset_paths(testset)
            if len(existing) >= len(input_paths):
                print(f"  [跳过] {method}/r{ratio}/{testset} 已有 {len(existing)} 张")
                return True

    model = load_model_from_ckpt(str(ckpt_path))
    model = model.to(device)

    input_paths, _ = get_test_dataset_paths(testset)

    t0 = time.time()
    with torch.no_grad():
        for img_path in tqdm(input_paths,
                             desc=f"{method}/r{ratio}/{testset}", leave=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
            enhanced = model(inp)
            save_image(enhanced, out_dir / (Path(img_path).stem + '.png'))

    elapsed = time.time() - t0
    print(f"  ✓ {method}/r{ratio}/{testset}  {len(input_paths)} 张  {elapsed:.1f}s")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+',
                        default=['Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net'])
    parser.add_argument('--ratios', nargs='+', type=int,
                        default=[15, 20, 30, 50, 75, 80, 100])
    parser.add_argument('--testsets', nargs='+',
                        default=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'LOLv1'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip_done', action='store_true', default=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Methods: {args.methods}")
    print(f"Ratios: {args.ratios}")
    print(f"TestSets: {args.testsets}\n")

    for method in args.methods:
        for ratio in sorted(args.ratios):
            for testset in args.testsets:
                run_inference(method, ratio, testset, device, args.skip_done)
        print()

    print("=" * 60)
    print("✓ 实验 B 推理完成")
    print(f"结果目录: results/pred/B/")
    print("=" * 60)


if __name__ == '__main__':
    main()
