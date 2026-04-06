#!/usr/bin/env python3
"""
实验 C：跨数据集泛化可视化
生成文件：
  results/plots/FigureC_generalization_PSNR.png
  results/plots/FigureC_generalization_SSIM.png
  results/plots/FigureC_generalization_LPIPS.png
  results/plots/FigureC_drop_PSNR.png
  results/plots/FigureC_drop_SSIM.png
  results/tables/FigureC_drop_table.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent.parent
TABLES_DIR = PROJECT_ROOT / 'results' / 'tables'
PLOTS_DIR  = PROJECT_ROOT / 'results' / 'plots'
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

METHOD_STYLE = {
    'LIME':            dict(color='#4878CF', hatch='/', label='LIME (Trad.)'),
    'NPE':             dict(color='#6ACC65', hatch='\\\\', label='NPE (Trad.)'),
    'Classic-Retinex': dict(color='#D65F5F', hatch='x',  label='Classic-Retinex (Trad.)'),
    'Zero-DCE++':      dict(color='#B47CC7', hatch='',   label='Zero-DCE++ (RF)'),
    'SCI':             dict(color='#C4AD66', hatch='',   label='SCI (RF)'),
    'RUAS':            dict(color='#77BEDB', hatch='',   label='RUAS (RF)'),
    'Retinex-Net':     dict(color='#F28E2B', hatch='',   label='Retinex-Net (Sup.)'),
    'Ours':            dict(color='#E15759', hatch='',   label='Ours'),
}

TESTSET_ORDER = ['lol_eval15', 'LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'SICE']
TESTSET_LABELS = {
    'lol_eval15':       'LOLv1-eval15\n(in-domain)',
    'LOLv2-Rea':        'LOLv2-Rea',
    'LSRW':             'LSRW',
    'BrighteningTrain': 'BrighteningTrain',
    'SICE':             'SICE',
}
METHOD_ORDER   = ['LIME','NPE','Classic-Retinex','Zero-DCE++','SCI','RUAS','Retinex-Net','Ours']
INDOMAIN_SET   = 'lol_eval15'


def load_data():
    df = pd.read_csv(TABLES_DIR / 'Table1_main.csv')
    df.columns = df.columns.str.strip()
    rename = {}
    for c in df.columns:
        if c.lower() == 'method':   rename[c] = 'Method'
        elif c.lower() in ('testset','test_set'): rename[c] = 'TestSet'
    df.rename(columns=rename, inplace=True)
    for col in ['PSNR','SSIM','LPIPS','MAE']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def plot_generalization(df, metric, save_path):
    datasets = [d for d in TESTSET_ORDER if d in df['TestSet'].unique()]
    methods  = [m for m in METHOD_ORDER  if m in df['Method'].unique()]
    n_ds, n_m = len(datasets), len(methods)
    width = 0.82 / n_m
    x = np.arange(n_ds)

    fig, ax = plt.subplots(figsize=(max(10, n_ds*2.2), 5.5))
    for i, method in enumerate(methods):
        vals = []
        for ds in datasets:
            row = df[(df['Method']==method)&(df['TestSet']==ds)]
            vals.append(row[metric].values[0] if len(row) else np.nan)
        s = METHOD_STYLE.get(method, dict(color='gray',hatch='',label=method))
        offset = (i - n_m/2 + 0.5)*width
        bars = ax.bar(x+offset, vals, width*0.90,
                      label=s['label'], color=s['color'],
                      hatch=s['hatch'], edgecolor='white', linewidth=0.4,
                      alpha=0.88 if method!='Ours' else 1.0, zorder=3)
        if method == 'Ours':
            for b in bars: b.set_edgecolor('#333'); b.set_linewidth(1.5)

    ax.set_xticks(x)
    ax.set_xticklabels([TESTSET_LABELS.get(d,d) for d in datasets], fontsize=9)
    ax.set_ylabel(metric + (' (dB) ↑' if metric=='PSNR' else ' ↑' if metric!='LPIPS' else ' ↓'), fontsize=11)
    ax.set_title(f'Exp. C — Cross-dataset Generalization ({metric})', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=7.5, ncol=2, framealpha=0.85)
    ax.set_axisbelow(True); ax.yaxis.grid(True, linestyle='--', alpha=0.45)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    if INDOMAIN_SET in datasets:
        sep = datasets.index(INDOMAIN_SET) + 0.5
        ax.axvline(sep, color='gray', linestyle=':', lw=1.2, alpha=0.7)
        ymax = ax.get_ylim()[1]
        ax.text(sep+0.06, ymax*0.97, 'cross-domain →', fontsize=7, va='top', color='gray')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {save_path}')


def plot_drop(df, metric, save_path):
    cross = [d for d in TESTSET_ORDER if d!=INDOMAIN_SET and d in df['TestSet'].unique()]
    methods = [m for m in METHOD_ORDER if m in df['Method'].unique()]

    rows = []
    for method in methods:
        ref_r = df[(df['Method']==method)&(df['TestSet']==INDOMAIN_SET)]
        ref_v = ref_r[metric].values[0] if len(ref_r) else np.nan
        for ds in cross:
            r = df[(df['Method']==method)&(df['TestSet']==ds)]
            v = r[metric].values[0] if len(r) else np.nan
            delta = v - ref_v if not (np.isnan(v) or np.isnan(ref_v)) else np.nan
            rows.append({'Method':method,'TestSet':ds,'Delta':delta})
    drop_df = pd.DataFrame(rows)

    n_cs = len(cross)
    fig, axes = plt.subplots(1, n_cs, figsize=(n_cs*3.4, 5.2), sharey=True)
    if n_cs == 1: axes = [axes]

    for ax, ds in zip(axes, cross):
        sub = drop_df[drop_df['TestSet']==ds]
        deltas = [sub[sub['Method']==m]['Delta'].values[0]
                  if len(sub[sub['Method']==m]) else np.nan for m in methods]
        colors  = [METHOD_STYLE.get(m,dict(color='gray'))['color']  for m in methods]
        hatches = [METHOD_STYLE.get(m,dict(hatch=''))['hatch']       for m in methods]

        y = np.arange(len(methods))
        bars = ax.barh(y, deltas, color=colors, edgecolor='white', lw=0.4,
                       alpha=0.85, zorder=3)
        for bar, h, m in zip(bars, hatches, methods):
            bar.set_hatch(h)
            if m == 'Ours': bar.set_edgecolor('#333'); bar.set_linewidth(1.5)

        ax.set_yticks(y); ax.set_yticklabels(methods, fontsize=9)
        ax.axvline(0, color='black', lw=0.9)
        ax.set_xlabel(f'Δ{metric}', fontsize=10)
        ax.set_title(TESTSET_LABELS.get(ds,ds), fontsize=9, fontweight='bold')
        ax.set_axisbelow(True); ax.xaxis.grid(True, linestyle='--', alpha=0.45)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    direction = '(LPIPS: + = worse)' if metric=='LPIPS' else '(+= cross-domain better than in-domain)'
    fig.suptitle(f'Exp. C — Δ{metric} relative to in-domain (lol_eval15) {direction}',
                 fontsize=10, fontweight='bold')
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {save_path}')
    return drop_df


def main():
    print('='*60)
    print('Experiment C: Cross-dataset Generalization')
    print('='*60)
    df = load_data()
    print(f'Loaded {len(df)} rows | Methods: {sorted(df["Method"].unique())}')
    print(f'TestSets: {sorted(df["TestSet"].unique())}')

    print('\n[C.1] Generalization bar charts ...')
    for metric in ['PSNR','SSIM','LPIPS']:
        plot_generalization(df, metric, PLOTS_DIR/f'FigureC_generalization_{metric}.png')

    print('\n[C.2] Relative drop charts ...')
    all_drop = []
    for metric in ['PSNR','SSIM']:
        drop_df = plot_drop(df, metric, PLOTS_DIR/f'FigureC_drop_{metric}.png')
        drop_df['Metric'] = metric
        all_drop.append(drop_df)

    drop_table = pd.concat(all_drop, ignore_index=True)
    drop_csv = TABLES_DIR / 'FigureC_drop_table.csv'
    drop_table.to_csv(drop_csv, index=False)
    print(f'\n  Drop table: {drop_csv}')
    print('\nDone.')


if __name__ == '__main__':
    main()
