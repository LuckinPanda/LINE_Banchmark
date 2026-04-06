#!/usr/bin/env python3
"""
实验 B：数据效率研究 (LOLv1 训练集不同比例)
- 方法：Zero-DCE++, SCI, RUAS, Retinex-Net
- 比例：15%, 20%, 30%, 50%, 75%, 80% (100% 复用 A 实验结果)
- 固定 150 epochs（动态计算 total_iters）

用法:
  python scripts/run_exp_B_lolv1.py            # 全量运行
  python scripts/run_exp_B_lolv1.py --methods 'Zero-DCE++' SCI
  python scripts/run_exp_B_lolv1.py --ratios 15 30 50
  python scripts/run_exp_B_lolv1.py --dry_run  # 只打印计划
"""

import subprocess, sys, argparse, math
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
EPOCHS = 150
BATCH_SIZE = 16

METHODS = {
    'Zero-DCE++':  'configs/baselines/zerodcepp_lolv1_fair.yaml',
    'SCI':         'configs/baselines/sci_lolv1_fair.yaml',
    'RUAS':        'configs/baselines/ruas_lolv1_fair.yaml',
    'Retinex-Net': 'configs/baselines/retinexnet_lolv1_fair.yaml',
}

# 方法标签 → 实际 checkpoint 目录名（由 config 的 method 字段决定）
METHOD_CKPT_DIR = {
    'Zero-DCE++':  'Zero-DCE++',
    'SCI':         'SCI',
    'RUAS':        'RUAS',
    'Retinex-Net': 'retinexnet',
}

RATIO_SPLITS = {
    15: 'splits/lolv1_train_r15.txt',
    20: 'splits/lolv1_train_r20.txt',
    30: 'splits/lolv1_train_r30.txt',
    50: 'splits/lolv1_train_r50.txt',
    75: 'splits/lolv1_train_r75.txt',
    80: 'splits/lolv1_train_r80.txt',
}


def count_lines(filepath):
    with open(filepath) as f:
        return sum(1 for l in f if l.strip())


def compute_iters(n_samples, batch_size, epochs):
    return math.ceil(n_samples / batch_size) * epochs


def iters_str(iters):
    if iters >= 1000:
        return f"{iters // 1000}k"
    return str(iters)


def ckpt_path(method, ratio):
    split_path = PROJECT_ROOT / RATIO_SPLITS[ratio]
    n = count_lines(split_path)
    it = compute_iters(n, BATCH_SIZE, EPOCHS)
    return (PROJECT_ROOT / "runs" / "B_data_eff" / METHOD_CKPT_DIR.get(method, method) /
            f"LOLv1_r{ratio}" / "seed0" /
            f"bs{BATCH_SIZE}_crop256_iters{iters_str(it)}" / "checkpoints" / "best.pth")


def run_training(method, ratio, dry_run=False):
    split_path = PROJECT_ROOT / RATIO_SPLITS[ratio]
    n = count_lines(split_path)
    iters = compute_iters(n, BATCH_SIZE, EPOCHS)
    config = PROJECT_ROOT / METHODS[method]
    save_interval = max(100, iters // 8)

    override = (
        f"exp_group=B_data_eff,"
        f"train_set=LOLv1_r{ratio},"
        f"train_list={RATIO_SPLITS[ratio]},"
        f"train.total_iters={iters},"
        f"train.save_interval={save_interval},"
        f"train.val_interval={save_interval}"
    )
    cmd = [sys.executable, "scripts/train.py",
           "--config", str(config), "--override", override]

    print(f"\n{'='*60}")
    print(f"  {method:12s}  r{ratio}%  n={n}  iters={iters}")
    if dry_run:
        print(f"  CMD: {' '.join(cmd)}")
        print("  [DRY RUN] 跳过")
        return True

    log_file = PROJECT_ROOT / "logs" / f"B_{method.replace('+','p').replace('-','_')}_lolv1_r{ratio}.log"
    print(f"  日志: {log_file}")

    with open(log_file, 'w') as lf:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lf.write(proc.stdout)
        for line in proc.stdout.splitlines()[-15:]:
            print(line)

    if proc.returncode != 0:
        print(f"  ✗ 失败 (code={proc.returncode})")
        return False
    print(f"  ✓ 完成")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', default=list(METHODS.keys()))
    parser.add_argument('--ratios', nargs='+', type=int, default=list(RATIO_SPLITS.keys()))
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--no_skip', action='store_true', help='不跳过已完成的')
    args = parser.parse_args()

    methods = [m for m in args.methods if m in METHODS]
    ratios = sorted([r for r in args.ratios if r in RATIO_SPLITS])

    print(f"\n实验 B：LOLv1 数据效率训练")
    print(f"方法: {methods}  比例: {ratios}  (固定 {EPOCHS} epochs)")
    print()
    for method in methods:
        for ratio in ratios:
            n = count_lines(PROJECT_ROOT / RATIO_SPLITS[ratio])
            iters = compute_iters(n, BATCH_SIZE, EPOCHS)
            done = ckpt_path(method, ratio).exists()
            tag = "✓" if done else " "
            print(f"  [{tag}] {method:12s} r{ratio:3d}%  n={n:3d}  iters={iters:5d}")

    if args.dry_run:
        return

    failed = []
    for method in methods:
        for ratio in ratios:
            if not args.no_skip and ckpt_path(method, ratio).exists():
                print(f"\n  [跳过] {method} r{ratio}% 已有 checkpoint")
                continue
            if not run_training(method, ratio):
                failed.append(f"{method}_r{ratio}")

    print(f"\n{'='*60}")
    if failed:
        print(f"✗ 失败: {failed}")
    else:
        print(f"✓ 全部完成  →  runs/B_data_eff/")


if __name__ == '__main__':
    main()
