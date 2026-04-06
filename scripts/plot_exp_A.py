#!/usr/bin/env python3
"""
实验 A - 对比可视化脚本
读取 results/tables/Table1_main.csv，生成以下图表：
  1. Figure1_PSNR_bar.png   — 各测试集 PSNR 分组柱状图
  2. Figure1_SSIM_bar.png   — 各测试集 SSIM 分组柱状图
  3. Figure1_LPIPS_bar.png  — 各测试集 LPIPS 分组柱状图
  4. Figure1_radar.png      — 综合能力雷达图（各测试集归一化）
  5. Figure1_heatmap.png    — 方法×测试集 热力图

用法：
  python scripts/plot_exp_A.py
  python scripts/plot_exp_A.py --metric PSNR SSIM
  python scripts/plot_exp_A.py --testsets SICE lol_eval15
"""

import sys, argparse
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TABLES_DIR = PROJECT_ROOT / 'results' / 'tables'
PLOTS_DIR  = PROJECT_ROOT / 'results' / 'plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ---- 方法配置 ----
METHOD_COLORS = {
    'LIME':            '#BCBD22',
    'NPE':             '#17BECF',
    'Classic-Retinex': '#9467BD',
    'Zero-DCE++':      '#E377C2',
    'SCI':             '#FF7F0E',
    'RUAS':            '#2CA02C',
    'Retinex-Net':     '#1F77B4',
    'Ours':            '#D62728',
}

METHOD_ORDER = ['LIME', 'NPE', 'Classic-Retinex', 'Zero-DCE++',
                'SCI', 'RUAS', 'Retinex-Net', 'Ours']

TESTSET_LABELS = {
    'lol_eval15':       'LOLv1',
    'LOLv2-Rea':        'LOLv2-Rea',
    'LSRW':             'LSRW',
    'BrighteningTrain': 'Brightening',
    'SICE':             'SICE',
    'DICM':             'DICM',
    'SID_sRGB':         'SID',
}


def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    # 尝试使用中文字体（若无则用英文）
    zh_fonts = [f.name for f in fm.fontManager.ttflist
                if any(k in f.name for k in ['Noto', 'CJK', 'WenQuanYi', 'SimHei', 'Arial Unicode'])]
    if zh_fonts:
        plt.rcParams['font.family'] = zh_fonts[0]
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150
    return plt


def plot_grouped_bar(df, metric, testsets, out_dir, higher_is_better=True):
    """分组柱状图：x轴测试集，组内各方法"""
    plt = setup_mpl()
    import matplotlib.pyplot as mpl_plt

    methods = [m for m in METHOD_ORDER if m in df['method'].values]
    labels  = [TESTSET_LABELS.get(t, t) for t in testsets]

    n_groups = len(testsets)
    n_bars   = len(methods)
    width    = 0.8 / n_bars
    x        = np.arange(n_groups)

    fig, ax = mpl_plt.subplots(figsize=(max(8, n_groups * 2.5), 5.5))

    for i, method in enumerate(methods):
        vals = []
        for ts in testsets:
            row = df[(df['method'] == method) & (df['testset'] == ts)]
            vals.append(float(row[metric].values[0]) if not row.empty and row[metric].notna().any() else np.nan)

        offset = (i - n_bars / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width * 0.9,
                      label=method,
                      color=METHOD_COLORS.get(method, '#888888'),
                      alpha=0.87,
                      edgecolor='white', linewidth=0.5)

        # Ours 加粗边框
        if method == 'Ours':
            for bar in bars:
                bar.set_edgecolor('#333333')
                bar.set_linewidth(1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel(metric, fontsize=12)
    direction = '↑ 越高越好' if higher_is_better else '↓ 越低越好'
    ax.set_title(f'Exp A — {metric} on each testset  ({direction})', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9, ncol=2, framealpha=0.8)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)

    # 标注 Ours 数值
    for i, method in enumerate(methods):
        if method == 'Ours':
            for j, ts in enumerate(testsets):
                row = df[(df['method'] == method) & (df['testset'] == ts)]
                if not row.empty and row[metric].notna().any():
                    v = float(row[metric].values[0])
                    offset = (i - n_bars / 2 + 0.5) * width
                    ax.text(x[j] + offset, v + ax.get_ylim()[1] * 0.01,
                            f'{v:.2f}', ha='center', va='bottom',
                            fontsize=7, fontweight='bold', color='#D62728')

    fig.tight_layout()
    out_path = out_dir / f'Figure1_{metric}_bar.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    mpl_plt.close(fig)
    print(f'  ✓ {out_path}')


def plot_radar(df, testsets, out_dir):
    """雷达图：每条线一种方法，每个轴一个测试集（PSNR归一化）"""
    plt = setup_mpl()
    import matplotlib.pyplot as mpl_plt

    methods = [m for m in METHOD_ORDER if m in df['method'].values]
    # 用 PSNR 的 min/max 归一化到 [0,1]
    labels = [TESTSET_LABELS.get(t, t) for t in testsets]
    N = len(testsets)

    # 计算每个测试集 PSNR 的 min/max 归一化
    norm_data = {}
    for m in methods:
        vals = []
        for ts in testsets:
            row = df[(df['method'] == m) & (df['testset'] == ts)]
            v = float(row['PSNR'].values[0]) if not row.empty and row['PSNR'].notna().any() else np.nan
            vals.append(v)
        norm_data[m] = vals

    # 各测试集的归一化范围
    all_vals_per_ts = [[norm_data[m][i] for m in methods] for i in range(N)]
    mins = [np.nanmin(v) for v in all_vals_per_ts]
    maxs = [np.nanmax(v) for v in all_vals_per_ts]

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = mpl_plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for method in methods:
        vals = norm_data[method]
        norm_vals = [(v - mn) / (mx - mn + 1e-8) if not np.isnan(v) else 0
                     for v, mn, mx in zip(vals, mins, maxs)]
        norm_vals += norm_vals[:1]
        lw = 2.5 if method == 'Ours' else 1.5
        ls = '-' if method == 'Ours' else '--'
        ax.plot(angles, norm_vals, lw=lw, linestyle=ls,
                color=METHOD_COLORS.get(method, '#888'), label=method)
        if method == 'Ours':
            ax.fill(angles, norm_vals,
                    color=METHOD_COLORS['Ours'], alpha=0.12)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['25%', '50%', '75%', '100%'], fontsize=7)
    ax.set_title('Exp A — PSNR 综合能力雷达图\n（各测试集归一化）', fontsize=12, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax.grid(True, alpha=0.4)

    out_path = out_dir / 'Figure1_radar.png'
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    mpl_plt.close(fig)
    print(f'  ✓ {out_path}')


def plot_heatmap(df, testsets, metric, out_dir):
    """热力图：行=方法，列=测试集"""
    plt = setup_mpl()
    import matplotlib.pyplot as mpl_plt
    import matplotlib.colors as mcolors

    methods = [m for m in METHOD_ORDER if m in df['method'].values]
    labels  = [TESTSET_LABELS.get(t, t) for t in testsets]

    data = np.full((len(methods), len(testsets)), np.nan)
    for i, method in enumerate(methods):
        for j, ts in enumerate(testsets):
            row = df[(df['method'] == method) & (df['testset'] == ts)]
            if not row.empty and row[metric].notna().any():
                data[i, j] = float(row[metric].values[0])

    fig, ax = mpl_plt.subplots(figsize=(max(6, len(testsets) * 1.4), max(4, len(methods) * 0.7)))

    cmap = 'RdYlGn' if metric != 'LPIPS' else 'RdYlGn_r'
    im = ax.imshow(data, cmap=cmap, aspect='auto',
                   vmin=np.nanmin(data) * 0.95, vmax=np.nanmax(data) * 1.02)

    ax.set_xticks(range(len(testsets)))
    ax.set_xticklabels(labels, fontsize=10, rotation=30, ha='right')
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=10)

    # 标注数值
    for i in range(len(methods)):
        for j in range(len(testsets)):
            v = data[i, j]
            if not np.isnan(v):
                text_color = 'white' if (v < np.nanpercentile(data[~np.isnan(data)], 25) or
                                         v > np.nanpercentile(data[~np.isnan(data)], 75)) else 'black'
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        fontsize=8.5, color=text_color, fontweight='bold' if methods[i] == 'Ours' else 'normal')

    direction = '↑' if metric != 'LPIPS' else '↓'
    ax.set_title(f'Exp A — {metric} {direction}  Heatmap', fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.04)

    # Ours 行加边框
    ours_idx = methods.index('Ours') if 'Ours' in methods else -1
    if ours_idx >= 0:
        for j in range(len(testsets)):
            ax.add_patch(mpl_plt.Rectangle((j - 0.5, ours_idx - 0.5), 1, 1,
                                            fill=False, edgecolor='#333', lw=2))

    fig.tight_layout()
    out_path = out_dir / f'Figure1_{metric}_heatmap.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    mpl_plt.close(fig)
    print(f'  ✓ {out_path}')


def main():
    parser = argparse.ArgumentParser(description='实验A对比绘图')
    parser.add_argument('--csv', default=str(TABLES_DIR / 'Table1_main.csv'))
    parser.add_argument('--metrics', nargs='+', default=['PSNR', 'SSIM', 'LPIPS'])
    parser.add_argument('--testsets', nargs='+', default=None,
                        help='默认使用CSV中所有有GT的测试集')
    parser.add_argument('--out_dir', default=str(PLOTS_DIR))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f'⚠️  找不到: {csv_path}')
        print('请先运行: python scripts/eval_exp_A_table1.py')
        sys.exit(1)

    df = pd.read_csv(csv_path)
    # 过滤掉无GT测试集（PSNR为空或N/A）
    df = df[df['PSNR'].notna() & (df['PSNR'].astype(str) != 'N/A')]
    df['PSNR']  = pd.to_numeric(df['PSNR'],  errors='coerce')
    df['SSIM']  = pd.to_numeric(df['SSIM'],  errors='coerce')
    df['LPIPS'] = pd.to_numeric(df['LPIPS'], errors='coerce')
    df['MAE']   = pd.to_numeric(df['MAE'],   errors='coerce')
    df = df.dropna(subset=['PSNR'])

    # 测试集顺序
    preferred = ['lol_eval15', 'LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'SICE']
    if args.testsets:
        testsets = args.testsets
    else:
        available = df['testset'].unique().tolist()
        testsets = [t for t in preferred if t in available] + \
                   [t for t in available if t not in preferred]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'\n测试集: {testsets}')
    print(f'方法数: {df["method"].nunique()}'
          f'  ({", ".join(m for m in METHOD_ORDER if m in df["method"].values)})')
    print(f'\n生成图表到: {out_dir}\n')

    metric_higher = {'PSNR': True, 'SSIM': True, 'LPIPS': False, 'MAE': False}
    for metric in args.metrics:
        higher = metric_higher.get(metric, True)
        plot_grouped_bar(df, metric, testsets, out_dir, higher)
        plot_heatmap(df, testsets, metric, out_dir)

    plot_radar(df, testsets, out_dir)

    print('\n✓ 实验A对比绘图完成')
    print(f'  输出目录: {out_dir}')


if __name__ == '__main__':
    main()
