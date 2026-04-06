#!/usr/bin/env python3
"""
实验 A 深度模型推理脚本
Train on LOLv1 → Test on 5 cross-domain datasets

用法：
  python scripts/infer_exp_A_deep.py           # 跑所有模型+所有测试集
  python scripts/infer_exp_A_deep.py --methods Retinex-Net  # 只跑某个模型
  python scripts/infer_exp_A_deep.py --testsets LOLv2-Rea LSRW  # 只跑某些测试集
"""

import os, sys, argparse, time
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import get_test_dataset_paths


# ============================================================
# 配置
# ============================================================
CKPT_TEMPLATE = (
    "runs/A_cross_domain_fair/{method_dir}/LOLv1/seed0/"
    "bs16_crop256_iters4k/checkpoints/best.pth"
)

# method名到目录名的映射（method_dir 可能和 method 名不同）
METHOD_DIR = {
    "Zero-DCE++": "Zero-DCE++",
    "SCI":        "SCI",
    "RUAS":       "RUAS",
    "Retinex-Net": "retinexnet",
}

# 测试集到输出子目录名的映射（与已有 pred 目录保持一致）
TESTSET_OUTDIR = {
    "LOLv2-Rea":        "lolv2_rea",
    "LSRW":             "lsrw",
    "BrighteningTrain": "brightening",
    "DICM":             "DICM",
    "SID_sRGB":         "SID_sRGB",
    "lol_eval15":       "lol_eval15",
    "SICE":             "sice",
}

RESULTS_BASE = PROJECT_ROOT / "results/pred"


# ============================================================
# 工具函数
# ============================================================
def load_model_from_ckpt(ckpt_path: str):
    """从 checkpoint 恢复模型（利用 checkpoint 内置 config）"""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    config = ckpt['config']
    method = config.get('method', '')

    # 清除可能污染的模块缓存（避免跨模型 import 冲突）
    import sys as _sys
    for _mod in ['model', 'model_enhance', 'model_enhance.model']:
        _sys.modules.pop(_mod, None)

    # 动态创建模型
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

    # 加载权重，如有 key 前缀不匹配则自动重映射
    state = ckpt['model_state_dict']
    try:
        model.load_state_dict(state)
    except RuntimeError:
        # 尝试重映射：checkpoint有'model.'前缀但wrapper没有，或反之
        model_keys = set(model.state_dict().keys())
        ckpt_keys  = set(state.keys())
        if not model_keys & ckpt_keys:
            # 全不匹配，尝试去掉 checkpoint 的 'model.' 前缀
            if all(k.startswith('model.') for k in list(ckpt_keys)[:5]):
                state = {k[len('model.'):]: v for k, v in state.items()}
            else:
                state = {'model.' + k: v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        print(f"  ⚠  key remap applied for {method}")

    model.eval()
    return model, method


def save_image(tensor: torch.Tensor, path: Path):
    """保存增强后的图像"""
    img = tensor.clamp(0, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
    img = (img * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr)


def run_inference(method_name: str, testset: str, device: torch.device):
    ckpt_path = PROJECT_ROOT / CKPT_TEMPLATE.format(
        method_dir=METHOD_DIR[method_name]
    )
    if not ckpt_path.exists():
        print(f"  ⚠️  Checkpoint 不存在，跳过: {ckpt_path}")
        return False

    out_dir = RESULTS_BASE / method_name / TESTSET_OUTDIR[testset]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    model, _ = load_model_from_ckpt(str(ckpt_path))
    model = model.to(device)

    # 获取测试集路径
    input_paths, _ = get_test_dataset_paths(testset)

    t0 = time.time()
    with torch.no_grad():
        for img_path in tqdm(input_paths, desc=f"{method_name}/{testset}", leave=False):
            # 读取图像
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  ⚠️  无法读取: {img_path}")
                continue
            # 对超大分辨率图像缩放，避免OOM（限制长边≤1600px）
            h, w = img.shape[:2]
            max_side = 1600
            if max(h, w) > max_side:
                scale = max_side / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)

            enhanced = model(inp)
            out_stem = img_path.parent.name if img_path.stem.lower() == 'input' else img_path.stem
            save_image(enhanced, out_dir / (out_stem + '.png'))

    elapsed = time.time() - t0
    print(f"  ✓ {method_name}/{testset}  {len(input_paths)} 张  {elapsed:.1f}s")
    return True


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+',
                        default=['Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net'])
    parser.add_argument('--testsets', nargs='+',
                        default=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'DICM', 'SID_sRGB', 'SICE'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Methods: {args.methods}")
    print(f"TestSets: {args.testsets}")
    print()

    for method in args.methods:
        for testset in args.testsets:
            run_inference(method, testset, device)
        print()

    print("=" * 60)
    print("✓ 实验 A 深度模型推理完成")
    print(f"结果目录: results/pred/")
    print("=" * 60)


if __name__ == '__main__':
    main()
