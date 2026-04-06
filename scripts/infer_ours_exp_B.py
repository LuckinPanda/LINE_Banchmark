#!/usr/bin/env python3
"""
实验 B：Ours (RetinexAdaReNet) 推理脚本
从各比例训练的 checkpoint 推理，保存到 results/pred/B/Ours/r{ratio}/{testset}/

用法：
  python scripts/infer_ours_exp_B.py               # 全量推理
  python scripts/infer_ours_exp_B.py --ratios 15 30 100
  python scripts/infer_ours_exp_B.py --testsets LOLv2-Rea LSRW
  python scripts/infer_ours_exp_B.py --skip_done
"""

import sys, argparse, time
from pathlib import Path
from tqdm import tqdm
import numpy as np
import cv2
import torch

BENCHMARK_ROOT = Path(__file__).parent.parent
OURS_ROOT      = BENCHMARK_ROOT.parent / "retinex_adarenet"
sys.path.insert(0, str(BENCHMARK_ROOT))
sys.path.insert(0, str(OURS_ROOT))

from scripts.utils.dataset import get_test_dataset_paths
from src.models.adarenet import AdaReNet
from src.models.illumination import IlluminationNet
from src.models.retinex import RetinexAdaReNet

# ──────────────────────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────────────────────

# 固定常数（与训练/原始推理一致）
CONSTANTS = dict(omega=15.0, tau=0.1, eps=1e-6,
                 illum_adjust_mode="gamma", pref_max=5.0)
MODEL_CFG  = dict(illumination_channels=32, adarenet_channels=32)

TESTSET_OUTDIR = {
    "LOLv2-Rea":        "lolv2_rea",
    "LSRW":             "lsrw",
    "BrighteningTrain": "brightening",
    "LOLv1":            "lolv1",
}

RESULTS_BASE = BENCHMARK_ROOT / "results/pred/B/Ours"


def get_ckpt_paths(ratio: int):
    if ratio == 100:
        # 原始最佳 checkpoint（Exp A zero-shot）
        ckpt_dir = OURS_ROOT / "checkpoints"
        return (ckpt_dir / "illum_ckpt.pth",
                ckpt_dir / "denoise_ckpt.pth")
    ckpt_dir = OURS_ROOT / "checkpoints" / f"B_data_eff_r{ratio}"
    return (ckpt_dir / "illum_ckpt.pth",
            ckpt_dir / "denoise_ckpt.pth")


def load_model(illum_ckpt: Path, denoise_ckpt: Path, device: torch.device):
    illum    = IlluminationNet(base_channels=MODEL_CFG["illumination_channels"])
    adarenet = AdaReNet(base_channels=MODEL_CFG["adarenet_channels"])
    model    = RetinexAdaReNet(
        illum, adarenet,
        omega=CONSTANTS["omega"], tau=CONSTANTS["tau"], eps=CONSTANTS["eps"],
        illum_adjust_mode=CONSTANTS["illum_adjust_mode"],
        pref_max=CONSTANTS["pref_max"],
    ).to(device)
    model.illumination.load_state_dict(
        torch.load(illum_ckpt, map_location=device))
    model.adarenet.load_state_dict(
        torch.load(denoise_ckpt, map_location=device))
    model.eval()
    return model


def infer_one(ratio: int, testset: str, device: torch.device, skip_done: bool):
    illum_p, denoise_p = get_ckpt_paths(ratio)
    if not illum_p.exists() or not denoise_p.exists():
        print(f"  ⚠️  Checkpoint 不存在，跳过 r{ratio}%: "
              f"{illum_p.name} / {denoise_p.name}")
        return False

    out_dir = RESULTS_BASE / f"r{ratio}" / TESTSET_OUTDIR[testset]
    out_dir.mkdir(parents=True, exist_ok=True)

    if skip_done:
        existing = list(out_dir.glob("*.png")) + list(out_dir.glob("*.jpg"))
        if existing:
            input_paths, _ = get_test_dataset_paths(testset)
            if len(existing) >= len(input_paths):
                print(f"  [跳过] Ours/r{ratio}/{testset} 已有 {len(existing)} 张")
                return True

    model = load_model(illum_p, denoise_p, device)
    input_paths, _ = get_test_dataset_paths(testset)

    t0 = time.time()
    with torch.no_grad():
        for img_path in tqdm(input_paths,
                             desc=f"Ours/r{ratio}/{testset}", leave=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)

            out   = model(inp)
            i_hat = out["I_hat"][0]  # [3, H, W]

            # 与原始推理保持一致：gray-world color correction (strength=0.3)
            ch_mean     = i_hat.mean(dim=(1, 2), keepdim=True)
            global_mean = ch_mean.mean(dim=0, keepdim=True)
            gain        = global_mean / (ch_mean + 1e-8)
            i_hat       = (i_hat * (0.7 + 0.3 * gain)).clamp(0, 1)

            out_img = (i_hat.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / (Path(img_path).stem + ".png")), out_bgr)

    elapsed = time.time() - t0
    print(f"  ✓ Ours/r{ratio}/{testset}  {len(input_paths)} 张  {elapsed:.1f}s")
    return True


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", type=int,
                        default=[15, 20, 30, 50, 75, 80, 100])
    parser.add_argument("--testsets", nargs="+",
                        default=["LOLv2-Rea", "LSRW", "BrighteningTrain", "LOLv1"])
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_done", action="store_true", default=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Ratios: {sorted(args.ratios)}")
    print(f"TestSets: {args.testsets}\n")

    for ratio in sorted(args.ratios):
        for testset in args.testsets:
            infer_one(ratio, testset, device, args.skip_done)
        print()

    print("=" * 60)
    print("✓ Ours Exp B 推理完成")
    print(f"结果目录: results/pred/B/Ours/")
    print("=" * 60)


if __name__ == "__main__":
    main()
