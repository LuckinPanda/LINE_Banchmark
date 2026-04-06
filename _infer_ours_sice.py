import sys, torch, cv2, time
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path('/home/yannayanna/projects/llie_benchmark')
OURS_ROOT    = Path('/home/yannayanna/projects/retinex_adarenet')

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(OURS_ROOT))

from scripts.utils.dataset import get_test_dataset_paths
from src.models.adarenet import AdaReNet
from src.models.illumination import IlluminationNet
from src.models.retinex import RetinexAdaReNet

ILLUM_CKPT   = OURS_ROOT / 'checkpoints/illum_ckpt.pth'
DENOISE_CKPT = OURS_ROOT / 'checkpoints/denoise_pre_ckpt.pth'
print(f"illum: {ILLUM_CKPT.exists()}, denoise: {DENOISE_CKPT.exists()}")

OUT_DIR = PROJECT_ROOT / 'results/pred/Ours/sice'
OUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device('cuda')

illum    = IlluminationNet(base_channels=32)
adarenet = AdaReNet(base_channels=32)
model    = RetinexAdaReNet(
    illum, adarenet,
    omega=15.0, tau=0.1, eps=1e-6,
    illum_adjust_mode="gamma",
    pref_max=5.0,
).to(device)
model.illumination.load_state_dict(torch.load(ILLUM_CKPT, map_location=device, weights_only=False))
model.adarenet.load_state_dict(torch.load(DENOISE_CKPT, map_location=device, weights_only=False))
model.eval()
print("Model loaded OK")

input_paths, _ = get_test_dataset_paths('SICE')
print(f"SICE: {len(input_paths)} images")

t0, skipped = time.time(), 0
with torch.no_grad():
    for i, img_path in enumerate(tqdm(input_paths, desc="Ours/SICE")):
        sample_name = Path(img_path).parent.name  # e.g. sample_001
        out_path = OUT_DIR / (sample_name + '.png')
        if out_path.exists():
            skipped += 1
            continue
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  WARN: cannot read {img_path}")
            continue
        h, w = img.shape[:2]
        if max(h, w) > 1600:
            s = 1600 / max(h, w)
            img = cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = torch.from_numpy(img_rgb.transpose(2,0,1)).unsqueeze(0).to(device)
        out = model(inp)
        i_hat = out["I_hat"][0]  # [3, H, W]
        # Gray-world color correction (same as infer_ours_exp_B.py)
        ch_mean    = i_hat.mean(dim=(1,2), keepdim=True)
        global_mean = ch_mean.mean(dim=0, keepdim=True)
        gain        = global_mean / (ch_mean + 1e-8)
        i_hat       = (i_hat * (0.7 + 0.3 * gain)).clamp(0, 1)
        out_img = (i_hat.cpu().permute(1,2,0).numpy() * 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), out_bgr)
        if (i+1) % 10 == 0:
            print(f"  {i+1}/{len(input_paths)} done")

print(f"Done! new={len(input_paths)-skipped} skipped={skipped} time={time.time()-t0:.1f}s")
