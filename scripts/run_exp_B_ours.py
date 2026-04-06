#!/usr/bin/env python3
"""
实验 B：Ours (RetinexAdaReNet) 数据效率训练
对 LOLv1 各比例子集依次训练两个阶段：
  Stage-L  (IlluminationNet)  → illum_ckpt.pth
  Stage-R-pre (AdaReNet)      → denoise_pre_ckpt.pth

checkpoint 保存到：
  retinex_adarenet/checkpoints/B_data_eff_r{ratio}/illum_ckpt.pth
  retinex_adarenet/checkpoints/B_data_eff_r{ratio}/denoise_pre_ckpt.pth

用法：
  python scripts/run_exp_B_ours.py               # 全量运行
  python scripts/run_exp_B_ours.py --ratios 15 30
  python scripts/run_exp_B_ours.py --dry_run
"""

import argparse
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import yaml

BENCHMARK_ROOT = Path(__file__).parent.parent
OURS_ROOT      = BENCHMARK_ROOT.parent / "retinex_adarenet"

# 基础 config（相对于 OURS_ROOT）
BASE_CFG_L     = OURS_ROOT / "configs" / "stage_L.yaml"
BASE_CFG_R_PRE = OURS_ROOT / "configs" / "stage_R_pre.yaml"

RATIO_SPLITS = {
    15:  'splits/lolv1_train_r15.txt',
    20:  'splits/lolv1_train_r20.txt',
    30:  'splits/lolv1_train_r30.txt',
    50:  'splits/lolv1_train_r50.txt',
    75:  'splits/lolv1_train_r75.txt',
    80:  'splits/lolv1_train_r80.txt',
    # 100% 使用 Ours 原始训练（zero-shot）的 checkpoint，不重复
}


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def abs_file_list(ratio: int) -> Path:
    """从 benchmark split 文件生成含绝对路径的临时文件列表"""
    split_rel = RATIO_SPLITS[ratio]
    split_path = BENCHMARK_ROOT / split_rel
    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix=f'_r{ratio}.txt', delete=False,
        prefix='ours_split_', dir='/tmp'
    )
    with open(split_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('|')
            low_abs  = str(BENCHMARK_ROOT / parts[0])
            high_abs = str(BENCHMARK_ROOT / parts[1]) if len(parts) > 1 else ''
            tmp.write(f"{low_abs}|{high_abs}\n" if high_abs else f"{low_abs}\n")
    tmp.close()
    return Path(tmp.name)


def make_cfg(base_cfg_path: Path, overrides: dict) -> Path:
    """合并 base config + overrides，写入临时 YAML 文件"""
    with open(base_cfg_path) as f:
        cfg = yaml.safe_load(f)

    # 递归更新
    def deep_update(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                deep_update(d[k], v)
            else:
                d[k] = v

    deep_update(cfg, overrides)

    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.yaml', delete=False,
        prefix='ours_cfg_', dir='/tmp'
    )
    yaml.dump(cfg, tmp)
    tmp.close()
    return Path(tmp.name)


def check_done(ratio: int, stage: str) -> bool:
    """检查该 ratio 的 checkpoint 是否已存在"""
    ckpt_dir = OURS_ROOT / "checkpoints" / f"B_data_eff_r{ratio}"
    if stage == 'L':
        return (ckpt_dir / "illum_ckpt.pth").exists()
    else:
        return (ckpt_dir / "denoise_pre_ckpt.pth").exists()


def run_stage(script: str, cfg_path: Path, dry: bool, log_path: Path) -> bool:
    cmd = [sys.executable, script, '--config', str(cfg_path)]
    print(f"  cmd: {' '.join(cmd)}")
    if dry:
        print("  [DRY RUN]")
        return True
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w') as lf:
        proc = subprocess.run(
            cmd, cwd=str(OURS_ROOT),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        lf.write(proc.stdout)
        for line in proc.stdout.splitlines()[-20:]:
            print(line)
    return proc.returncode == 0


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ratios', nargs='+', type=int,
                        default=sorted(RATIO_SPLITS.keys()))
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--skip_done', action='store_true', default=True)
    args = parser.parse_args()

    ratios = sorted(r for r in args.ratios if r in RATIO_SPLITS)

    print(f"\n实验 B：Ours 数据效率训练")
    print(f"比例: {ratios}   (Stage-L epochs=30, Stage-R-pre epochs=100)")
    print(f"Checkpoint 基目录: {OURS_ROOT}/checkpoints/B_data_eff_r{{ratio}}/\n")

    failed = []
    for ratio in ratios:
        print(f"\n{'='*60}")
        print(f"  ratio={ratio}%")
        ckpt_dir = OURS_ROOT / "checkpoints" / f"B_data_eff_r{ratio}"

        # ── abs file list ──
        fl = abs_file_list(ratio)
        n_samples = sum(1 for l in open(fl) if l.strip())
        print(f"  样本数: {n_samples}  file_list: {fl}")

        # ── Stage-L ──
        if args.skip_done and check_done(ratio, 'L'):
            print(f"  [跳过] Stage-L r{ratio}% 已有 illum_ckpt.pth")
        else:
            print(f"\n  --- Stage-L r{ratio}% ---")
            cfg_l = make_cfg(BASE_CFG_L, {
                'data': {'file_list': str(fl), 'mode': 'source_paired'},
                'train': {
                    'save_dir': str(ckpt_dir),
                    'save_name': 'illum_ckpt.pth',
                },
            })
            log_l = BENCHMARK_ROOT / f"logs/B_Ours_lolv1_r{ratio}_stageL.log"
            ok = run_stage('train_stage_L.py', cfg_l, args.dry_run, log_l)
            Path(fl).unlink(missing_ok=True) if ok else None
            if not ok:
                print(f"  ✗ Stage-L r{ratio}% 失败")
                failed.append(f"Ours_r{ratio}_L")
                continue

        # ── Stage-R-pre ──
        if args.skip_done and check_done(ratio, 'R-pre'):
            print(f"  [跳过] Stage-R-pre r{ratio}% 已有 denoise_pre_ckpt.pth")
        else:
            print(f"\n  --- Stage-R-pre r{ratio}% ---")
            # 重新生成 file_list（low only）
            fl_low = abs_file_list(ratio)
            illum_ckpt = str(ckpt_dir / "illum_ckpt.pth")
            cfg_r = make_cfg(BASE_CFG_R_PRE, {
                'data': {'file_list': str(fl_low), 'mode': 'source_low_only'},
                'train': {
                    'save_dir': str(ckpt_dir),
                    'save_name': 'denoise_pre_ckpt.pth',
                },
                'ckpt': {'illum_ckpt_path': illum_ckpt},
            })
            log_r = BENCHMARK_ROOT / f"logs/B_Ours_lolv1_r{ratio}_stageR.log"
            ok = run_stage('train_stage_R_pre.py', cfg_r, args.dry_run, log_r)
            if not ok:
                print(f"  ✗ Stage-R-pre r{ratio}% 失败")
                failed.append(f"Ours_r{ratio}_R")
                continue

        print(f"  ✓ r{ratio}% 完成")

    print(f"\n{'='*60}")
    print(f"✓ 实验 B Ours 训练完成")
    if failed:
        print(f"  失败: {failed}")
    print(f"  Checkpoint: {OURS_ROOT}/checkpoints/B_data_eff_r{{ratio}}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
