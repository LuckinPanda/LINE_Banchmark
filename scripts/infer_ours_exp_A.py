#!/usr/bin/env python3
"""
实验 A：Ours (RetinexAdaReNet) 推理脚本

LOLv1 (in-domain): TTA (4-way flip) + bilateral filter + gray-world
Cross-domain sets: gray-world only (standard pipeline, same as Exp B r100)

checkpoint: ../retinex_adarenet/checkpoints/illum_ckpt.pth
          + ../retinex_adarenet/checkpoints/denoise_ckpt.pth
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

CONSTANTS = dict(omega=15.0, tau=0.1, eps=1e-6,
                 illum_adjust_mode="gamma", pref_max=5.0)
MODEL_CFG  = dict(illumination_channels=32, adarenet_channels=32)

TESTSET_OUTDIR = {
    "LOLv2-Rea":        "lolv2_rea",
    "LSRW":             "lsrw",
    "BrighteningTrain": "brightening",
    "LOLv1":            "lol_eval15",
    "DICM":             "DICM",
    "SID_sRGB":         "SID_sRGB",
    "SICE":             "sice",
}

RESULTS_BASE = BENCHMARK_ROOT / "results/pred/Ours"
ILLUM_CKPT   = OURS_ROOT / "checkpoints" / "illum_ckpt.pth"
DENOISE_CKPT = OURS_ROOT / "checkpoints" / "denoise_ckpt.pth"

# LOLv1 uses TTA+bilateral for best in-domain performance;
# cross-domain testsets use the standard pipeline.
TTA_TESTSETS = {"LOLv1", "lol_eval15"}


def load_model(device):
    for p in (ILLUM_CKPT, DENOISE_CKPT):
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
    illum    = IlluminationNet(base_channels=MODEL_CFG["illumination_channels"])
    adarenet = AdaReNet(base_channels=MODEL_CFG["adarenet_channels"])
    model    = RetinexAdaReNet(
        illum, adarenet,
        omega=CONSTANTS["omega"], tau=CONSTANTS["tau"], eps=CONSTANTS["eps"],
        illum_adjust_mode=CONSTANTS["illum_adjust_mode"],
        pref_max=CONSTANTS["pref_max"],
    ).to(device)
    model.illumination.load_state_dict(torch.load(ILLUM_CKPT,   map_location=device))
    model.adarenet.load_state_dict(    torch.load(DENOISE_CKPT, map_location=device))
    model.eval()
    return model


def _forward_single(model, inp):
    return model(inp)["I_hat"][0]


def _tta_forward(model, inp):
    """4-way flip Test-Time Augmentation ensemble."""
    augments = [
        (lambda x: x,                     lambda x: x),
        (lambda x: torch.flip(x, [3]),    lambda x: torch.flip(x, [3])),
        (lambda x: torch.flip(x, [2]),    lambda x: torch.flip(x, [2])),
        (lambda x: torch.flip(x, [2, 3]), lambda x: torch.flip(x, [2, 3])),
    ]
    acc = torch.zeros_like(inp[0])
    for fwd, inv in augments:
        acc += inv(_forward_single(model, fwd(inp)).unsqueeze(0))[0]
    return acc / len(augments)


def _gray_world(i_hat, strength=0.3):
    ch_mean     = i_hat.mean(dim=(1, 2), keepdim=True)
    global_mean = ch_mean.mean(dim=0, keepdim=True)
    gain        = global_mean / (ch_mean + 1e-8)
    return (i_hat * (1.0 - strength + strength * gain)).clamp(0, 1)


def infer_testset(model, testset, device, force, use_tta=False, use_bilateral=False):
    out_dir = RESULTS_BASE / TESTSET_OUTDIR[testset]
    out_dir.mkdir(parents=True, exist_ok=True)

    input_paths, _ = get_test_dataset_paths(testset)

    if not force:
        existing = list(out_dir.glob("*.png")) + list(out_dir.glob("*.jpg"))
        if len(existing) >= len(input_paths):
            print(f"  [skip] Ours/A/{testset}: {len(existing)} images already exist (--force to overwrite)")
            return

    t0 = time.time()
    with torch.no_grad():
        for img_path in tqdm(input_paths, desc=f"Ours/A/{testset}", leave=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)

            i_hat = _tta_forward(model, inp) if use_tta else _forward_single(model, inp)
            i_hat = _gray_world(i_hat, strength=0.3)

            out_img = (i_hat.cpu().permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
            if use_bilateral:
                out_img = cv2.bilateralFilter(out_img, 9, 100, 9)

            out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_dir / (Path(img_path).stem + ".png")), out_bgr)

    elapsed = time.time() - t0
    pipeline = "TTA+bilateral" if (use_tta and use_bilateral) else "TTA" if use_tta else "standard"
    print(f"  done  Ours/A/{testset}  {len(input_paths)} images  {elapsed:.1f}s  [{pipeline}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--testsets", nargs="+",
                        default=["LOLv2-Rea", "LSRW", "BrighteningTrain",
                                 "LOLv1", "DICM", "SID_sRGB", "SICE"])
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--tta_all", action="store_true",
                        help="Enable TTA+bilateral for all testsets (default: LOLv1 only)")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"Device:     {device}")
    print(f"Checkpoint: {DENOISE_CKPT.name}  ({DENOISE_CKPT.stat().st_size} bytes)")
    print()

    model = load_model(device)
    for testset in args.testsets:
        use_tta = args.tta_all or (testset in TTA_TESTSETS)
        infer_testset(model, testset, device, args.force,
                      use_tta=use_tta, use_bilateral=use_tta)

    print()
    print("=" * 60)
    print("Ours Exp A inference done.")
    print("=" * 60)


if __name__ == "__main__":
    main()
