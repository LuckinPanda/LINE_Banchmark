#!/usr/bin/env python3
"""
曲线绘图脚本 - 用于生成数据效率/Few-shot/RL步数等曲线图

Usage:
    # 数据效率曲线
    python scripts/plot_curves.py --type data_eff --csv results/tables/Table_B_dataeff_lolv2.csv --out results/plots/B_curve_lolv2.png
    
    # Few-shot 曲线
    python scripts/plot_curves.py --type fewshot --csv results/tables/Table3_fewshot.csv --out results/plots/D_curve_vsK.png
    
    # RL 步数曲线
    python scripts/plot_curves.py --type rl_steps --csv results/tables/Table_E_rl_steps.csv --out results/plots/E_steps_curve.png
"""

import os
import sys
import csv
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

# 设置 matplotlib 后端
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# 颜色方案
COLORS = {
    'Ours': '#E41A1C',       # 红色
    'Zero-DCE++': '#377EB8', # 蓝色
    'SCI': '#4DAF4A',        # 绿色
    'ReLLIE': '#984EA3',     # 紫色
    'LIME': '#FF7F00',       # 橙色
    'NPE': '#A65628',        # 棕色
}

MARKERS = {
    'Ours': 'o',
    'Zero-DCE++': 's',
    'SCI': '^',
    'ReLLIE': 'D',
    'LIME': 'v',
    'NPE': 'x',
}

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['figure.dpi'] = 150


def load_csv(csv_path: str) -> list:
    """加载 CSV 文件"""
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        return list(reader)


def plot_data_efficiency(csv_path: str, out_path: str, metric: str = 'PSNR'):
    """绘制数据效率曲线"""
    data = load_csv(csv_path)
    
    # 按方法分组
    methods_data = defaultdict(lambda: {'ratios': [], 'values': []})
    
    for row in data:
        method = row.get('Method', '')
        ratio = float(row.get('Ratio', row.get('ratio', 100)))
        value = float(row.get(metric, 0))
        
        methods_data[method]['ratios'].append(ratio)
        methods_data[method]['values'].append(value)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for method, vals in methods_data.items():
        # 排序
        sorted_pairs = sorted(zip(vals['ratios'], vals['values']))
        ratios, values = zip(*sorted_pairs)
        
        color = COLORS.get(method, '#333333')
        marker = MARKERS.get(method, 'o')
        
        ax.plot(ratios, values, '-', color=color, marker=marker, 
                markersize=8, linewidth=2, label=method)
    
    ax.set_xlabel('Training Data Ratio (%)')
    ax.set_ylabel(metric)
    ax.set_title(f'Data Efficiency: {metric} vs Training Ratio')
    ax.set_xscale('log')
    ax.set_xticks([1, 5, 10, 25, 50, 100])
    ax.set_xticklabels(['1%', '5%', '10%', '25%', '50%', '100%'])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_fewshot(csv_path: str, out_path: str, metric: str = 'PSNR'):
    """绘制 Few-shot 曲线"""
    data = load_csv(csv_path)
    
    # 按方法分组
    methods_data = defaultdict(lambda: {'K': [], 'values': []})
    
    for row in data:
        method = row.get('Method', '')
        K = int(row.get('K', 0))
        value = float(row.get(metric, 0))
        
        methods_data[method]['K'].append(K)
        methods_data[method]['values'].append(value)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for method, vals in methods_data.items():
        sorted_pairs = sorted(zip(vals['K'], vals['values']))
        Ks, values = zip(*sorted_pairs)
        
        color = COLORS.get(method, '#333333')
        marker = MARKERS.get(method, 'o')
        
        ax.plot(Ks, values, '-', color=color, marker=marker,
                markersize=8, linewidth=2, label=method)
    
    ax.set_xlabel('Number of Adaptation Samples (K)')
    ax.set_ylabel(metric)
    ax.set_title(f'Few-shot Adaptation: {metric} vs K')
    ax.set_xscale('log')
    ax.set_xticks([1, 5, 10, 50])
    ax.set_xticklabels(['1', '5', '10', '50'])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_rl_steps(csv_path: str, out_path: str, metric: str = 'PSNR'):
    """绘制 RL 步数曲线"""
    data = load_csv(csv_path)
    
    steps = []
    values = []
    
    for row in data:
        step = int(row.get('Steps', row.get('steps', 1)))
        value = float(row.get(metric, 0))
        steps.append(step)
        values.append(value)
    
    # 排序
    sorted_pairs = sorted(zip(steps, values))
    steps, values = zip(*sorted_pairs)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(steps, values, '-o', color=COLORS['Ours'], 
            markersize=10, linewidth=2)
    
    ax.set_xlabel('Number of RL Steps')
    ax.set_ylabel(metric)
    ax.set_title(f'Effect of RL Steps on {metric}')
    ax.set_xticks(steps)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_zeroshot_drop(csv_path: str, out_path: str):
    """绘制 Zero-shot 性能下降柱状图"""
    data = load_csv(csv_path)
    
    # 计算相对于 in-domain 的下降
    # 这需要更复杂的数据处理，这里简化处理
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    methods = list(COLORS.keys())
    x = np.arange(len(methods))
    width = 0.35
    
    # 示例数据（实际应从 CSV 读取）
    in_domain = [25.0, 22.5, 21.0, 20.5, 19.0, 18.5]
    zero_shot = [22.0, 19.5, 18.0, 17.5, 19.0, 18.5]  # 传统方法不变
    
    bars1 = ax.bar(x - width/2, in_domain, width, label='In-domain', color='steelblue')
    bars2 = ax.bar(x + width/2, zero_shot, width, label='Zero-shot', color='coral')
    
    ax.set_ylabel('PSNR')
    ax.set_title('In-domain vs Zero-shot Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def plot_multi_metric(csv_path: str, out_path: str):
    """绘制多指标曲线（PSNR/SSIM/LPIPS）"""
    data = load_csv(csv_path)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics = ['PSNR', 'SSIM', 'LPIPS']
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        methods_data = defaultdict(lambda: {'x': [], 'values': []})
        
        for row in data:
            method = row.get('Method', '')
            x = float(row.get('Ratio', row.get('K', row.get('Steps', 0))))
            value = float(row.get(metric, 0))
            
            methods_data[method]['x'].append(x)
            methods_data[method]['values'].append(value)
        
        for method, vals in methods_data.items():
            sorted_pairs = sorted(zip(vals['x'], vals['values']))
            xs, values = zip(*sorted_pairs)
            
            color = COLORS.get(method, '#333333')
            marker = MARKERS.get(method, 'o')
            
            ax.plot(xs, values, '-', color=color, marker=marker,
                    markersize=6, linewidth=1.5, label=method)
        
        ax.set_xlabel('X')
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.grid(True, alpha=0.3)
        
        if i == 0:
            ax.legend(loc='best', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Plot curves for experiments')
    parser.add_argument('--type', type=str, required=True,
                       choices=['data_eff', 'fewshot', 'rl_steps', 'zeroshot_drop', 'multi'],
                       help='Type of plot')
    parser.add_argument('--csv', type=str, required=True,
                       help='Path to CSV data file')
    parser.add_argument('--out', type=str, required=True,
                       help='Output image path')
    parser.add_argument('--metric', type=str, default='PSNR',
                       help='Metric to plot')
    args = parser.parse_args()
    
    # 确保输出目录存在
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    
    if args.type == 'data_eff':
        plot_data_efficiency(args.csv, args.out, args.metric)
    elif args.type == 'fewshot':
        plot_fewshot(args.csv, args.out, args.metric)
    elif args.type == 'rl_steps':
        plot_rl_steps(args.csv, args.out, args.metric)
    elif args.type == 'zeroshot_drop':
        plot_zeroshot_drop(args.csv, args.out)
    elif args.type == 'multi':
        plot_multi_metric(args.csv, args.out)


if __name__ == '__main__':
    main()
