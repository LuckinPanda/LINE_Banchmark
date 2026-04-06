#!/usr/bin/env python3
"""
实验 B：绘图脚本
PSNR/SSIM vs 训练数据比例折线图

用法：
  python scripts/plot_exp_B_curves.py
  python scripts/plot_exp_B_curves.py --metric PSNR SSIM
  python scripts/plot_exp_B_curves.py --testsets LOLv2-Rea
"""

import sys, argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TABLES_DIR = PROJECT_ROOT / 'results/tables'
PLOTS_DIR  = PROJECT_ROOT / 'results/plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

METHOD_STYLES = {
    'Zero-DCE++':  {'color': '#E377C2', 'marker': 'o', 'linestyle': '-'},
    'SCI':         {'color': '#FF7F0E', 'marker': 's', 'linestyle': '--'},
    'RUAS':        {'color': '#2CA02C', 'marker': '^', 'linestyle': '-.'},
    'Retinex-Net': {'color': '#1F77B4', 'marker': 'D', 'linestyle': ':'},
    'Ours':        {'color': '#D62728', 'marker': '*', 'linestyle': '-'},
}


def plot_curves(df, testset, metric, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠️  未安装 matplotlib，跳过绘图")
        return

    sub = df[(df['testset'] == testset) & (df[metric].notna())]
    if sub.empty:
        print(f"  ⚠️  无 {testset}/{metric} 数据，跳过")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for method, style in METHOD_STYLES.items():
        mdf = sub[sub['method'] == method].sort_values('ratio')
        if mdf.empty:
            continue
        ax.plot(mdf['ratio'], mdf[metric],
                label=method,
                color=style['color'],
                marker=style['marker'],
                linestyle=style['linestyle'],
                linewidth=2,
                markersize=7)

    ax.set_xlabel('Training Data Ratio (%)', fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f'Exp B: {metric} vs Training Data Ratio — {testset}', fontsize=13)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xticks([15, 20, 30, 50, 75, 80, 100])

    out_path = out_dir / f'FigureB_{metric}_{testset.replace("-", "_").replace(" ", "_")}.png'
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  ✓ 保存: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default=str(TABLES_DIR / 'TableB_dataeff.csv'))
    parser.add_argument('--metrics', nargs='+', default=['PSNR', 'SSIM'])
    parser.add_argument('--testsets', nargs='+',
                        default=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'LOLv1'])
    parser.add_argument('--out_dir', default=str(PLOTS_DIR))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"⚠️  找不到 CSV: {csv_path}")
        print("请先运行: python scripts/eval_exp_B_table.py")
        sys.exit(1)

    try:
        import pandas as pd
    except ImportError:
        print("⚠️  未安装 pandas")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df['ratio'] = pd.to_numeric(df['ratio'], errors='coerce')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for testset in args.testsets:
        for metric in args.metrics:
            plot_curves(df, testset, metric, out_dir)

    print(f"\n✓ 绘图完成，输出到: {out_dir}")


if __name__ == '__main__':
    main()
