#!/usr/bin/env python3
"""
Final Best Model - Inference + Evaluation
TTA + bilateral for all 5 datasets; updates master_main_results.csv
"""
import sys, os, argparse, json, csv, time
import numpy as np
import cv2
import torch
from pathlib import Path
from tqdm import tqdm

BENCHMARK_ROOT = Path("/home/yannayanna/projects/llie_benchmark")
OURS_ROOT      = Path("/home/yannayanna/projects/retinex_adarenet")
WEIGHTS_DIR    = OURS_ROOT / "outputs/final_best_model/weights"

sys.path.insert(0, str(BENCHMARK_ROOT))
sys.path.insert(0, str(OURS_ROOT))

from src.models.adarenet import AdaReNet
from src.models.illumination import IlluminationNet
from src.models.retinex import RetinexAdaReNet
from scripts.utils.metrics import compute_psnr, compute_ssim, LPIPSMetric, compute_mae

ILLUM_CKPT         = WEIGHTS_DIR / "illum_best.pth"
DENOISE_LOLV1_CKPT = WEIGHTS_DIR / "denoise_lolv1_best.pth"
DENOISE_CROSS_CKPT = WEIGHTS_DIR / "denoise_lolv2_lsrw_best.pth"

DATASETS = [
    {"name":"LOLv1-eval15",    "split":"splits/lol_eval15.txt",      "out":"results/pred/Ours_final/lol_eval15",  "denoise":"lolv1"},
    {"name":"LOLv2-Rea",       "split":"splits/lolv2_rea_test.txt",  "out":"results/pred/Ours_final/lolv2_rea",   "denoise":"cross"},
    {"name":"LSRW",            "split":"splits/lsrw_test.txt",       "out":"results/pred/Ours_final/lsrw",        "denoise":"cross"},
    {"name":"BrighteningTrain","split":"splits/bright_test.txt",     "out":"results/pred/Ours_final/brightening", "denoise":"cross"},
    {"name":"SICE",            "split":"splits/sice_test.txt",       "out":"results/pred/Ours_final/sice",        "denoise":"cross"},
]

CSV_NAME_MAP = {
    "LOLv1-eval15":"LOLv1-eval15","LOLv2-Rea":"LOLv2-Rea",
    "LSRW":"LSRW","BrighteningTrain":"BrighteningTrain","SICE":"SICE",
}


def build_model(device):
    illum    = IlluminationNet(base_channels=32)
    adarenet = AdaReNet(base_channels=32)
    model    = RetinexAdaReNet(illum, adarenet, omega=15.0, tau=0.1, eps=1e-6,
                               illum_adjust_mode="gamma", pref_max=5.0).to(device)
    model.illumination.load_state_dict(
        torch.load(ILLUM_CKPT, map_location=device, weights_only=False))
    return model


def load_denoise(model, ckpt, device):
    model.adarenet.load_state_dict(
        torch.load(ckpt, map_location=device, weights_only=False))
    model.eval()


def tta_forward(model, inp):
    flips = [[], [3], [2], [2,3]]
    acc = torch.zeros_like(inp[0])
    for fd in flips:
        x = torch.flip(inp, fd) if fd else inp
        out = model(x)["I_hat"][0]
        if fd:
            out = torch.flip(out, [d-1 for d in fd])
        acc += out
    return acc / len(flips)


def infer_img(model, path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        s = 1600 / max(h, w)
        img = cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = torch.from_numpy(rgb.transpose(2,0,1)).unsqueeze(0).to(next(model.parameters()).device)
    with torch.no_grad():
        out = tta_forward(model, inp)
    out_np = (out.cpu().permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
    out_np = cv2.bilateralFilter(out_np, 9, 100, 9)
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


def pred_stem(p):
    return p.parent.name if p.stem.lower()=='input' else p.stem


def read_split(split_file):
    pairs = []
    with open(BENCHMARK_ROOT / split_file) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if '|' in line:
                l, g = line.split('|',1)
                pairs.append((BENCHMARK_ROOT/l.strip(), BENCHMARK_ROOT/g.strip()))
            else:
                pairs.append((BENCHMARK_ROOT/line.strip(), None))
    return pairs


def run_inference(model, ds, force):
    out_dir = BENCHMARK_ROOT / ds["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = read_split(ds["split"])
    print(f"\n[{ds['name']}] {len(pairs)} images")
    skipped, t0 = 0, time.time()
    for low, _ in tqdm(pairs, desc=ds["name"], leave=False):
        stem = pred_stem(low)
        op = out_dir / f"{stem}.png"
        if op.exists() and not force:
            skipped += 1; continue
        result = infer_img(model, low)
        if result is not None:
            cv2.imwrite(str(op), result)
    print(f"  {len(pairs)-skipped} processed, {skipped} skipped, {time.time()-t0:.0f}s")


def evaluate_dataset(ds, lpips_model, device):
    out_dir = BENCHMARK_ROOT / ds["out"]
    pairs   = read_split(ds["split"])
    P,S,L,M = [],[],[],[]
    for low, gt in tqdm(pairs, desc=f"Eval/{ds['name']}", leave=False):
        if gt is None: continue
        stem = pred_stem(low)
        pred_p = out_dir / f"{stem}.png"
        if not pred_p.exists():
            print(f"  WARN: missing {pred_p.name}"); continue
        pb = cv2.imread(str(pred_p)); gb = cv2.imread(str(gt))
        if pb is None or gb is None: continue
        if pb.shape[:2] != gb.shape[:2]:
            pb = cv2.resize(pb, (gb.shape[1],gb.shape[0]), interpolation=cv2.INTER_LINEAR)
        pr = cv2.cvtColor(pb, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        gr = cv2.cvtColor(gb, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        pt = torch.from_numpy(pr.transpose(2,0,1)).unsqueeze(0).to(device)
        gt_t = torch.from_numpy(gr.transpose(2,0,1)).unsqueeze(0).to(device)
        P.append(compute_psnr(pt, gt_t))
        S.append(compute_ssim(pt, gt_t))
        L.append(lpips_model.compute(pt, gt_t))
        M.append(compute_mae(pr, gr))
    if not P:
        print(f"  ERROR: no predictions for {ds['name']}"); return None
    return {"n":len(P),"psnr":round(float(np.mean(P)),4),"ssim":round(float(np.mean(S)),4),
            "lpips":round(float(np.mean(L)),4),"mae":round(float(np.mean(M)),4)}


def update_csv(results):
    csv_path = BENCHMARK_ROOT/"experiments_master_export/master_main_results.csv"
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    changed = 0
    for row in rows:
        if row["method"]!="Ours": continue
        ds = row["dataset"]
        if ds not in results: continue
        m = results[ds]
        row["#images"]=str(m["n"]); row["PSNR"]=str(m["psnr"]); row["SSIM"]=str(m["ssim"])
        row["LPIPS"]=str(m["lpips"]); row["MAE"]=str(m["mae"])
        row["note"]="final_best TTA+bilateral"; changed+=1
    with open(csv_path,'w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"  Updated {changed} Ours rows in master_main_results.csv")


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--force",         action="store_true")
    pa.add_argument("--no_infer",      action="store_true")
    pa.add_argument("--no_update_csv", action="store_true")
    args = pa.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device:  {device}")
    print(f"Weights: {WEIGHTS_DIR}")

    if not args.no_infer:
        print("\n=== Stage 1: Inference ===")
        model = build_model(device)
        load_denoise(model, DENOISE_LOLV1_CKPT, device)
        run_inference(model, next(d for d in DATASETS if d["name"]=="LOLv1-eval15"), args.force)
        torch.cuda.empty_cache()
        load_denoise(model, DENOISE_CROSS_CKPT, device)
        for ds in DATASETS:
            if ds["name"]=="LOLv1-eval15": continue
            torch.cuda.empty_cache()
            run_inference(model, ds, args.force)

    print("\n=== Stage 2: Evaluation ===")
    lpips_model = LPIPSMetric(device=str(device))
    results = {}
    for ds in DATASETS:
        m = evaluate_dataset(ds, lpips_model, device)
        if m: results[ds["name"]] = m

    print()
    print(f"{'Dataset':<22} {'N':>4}  {'PSNR':>8}  {'SSIM':>8}  {'LPIPS':>8}  {'MAE':>8}")
    print("-"*72)
    for ds in DATASETS:
        nm = ds["name"]
        if nm in results:
            m = results[nm]
            print(f"{nm:<22} {m['n']:>4}  {m['psnr']:>8.4f}  {m['ssim']:>8.4f}  {m['lpips']:>8.4f}  {m['mae']:>8.4f}")

    out_dir = BENCHMARK_ROOT/"results/metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir/"final_best_metrics.json","w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_dir}/final_best_metrics.json")

    if not args.no_update_csv:
        print("\n=== Stage 3: Update CSV ===")
        update_csv(results)

    print("\nDone.")

if __name__=="__main__":
    main()
