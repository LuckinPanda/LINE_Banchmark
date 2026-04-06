#!/usr/bin/env python3
"""
实验A (同域测试) 统计表格和绘图生成脚本

生成文件命名规范:
- Table_A_indomain_lolv2_summary.csv     : 实验A汇总表格
- Fig_A_indomain_PSNR_comparison.png     : PSNR对比柱状图
- Fig_A_indomain_SSIM_comparison.png     : SSIM对比柱状图  
- Fig_A_indomain_LPIPS_comparison.png    : LPIPS对比柱状图
- Fig_A_indomain_all_metrics.png         : 综合指标对比图
- Fig_A_indomain_radar.png               : 雷达图
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 项目路径
PROJECT_ROOT = Path('/home/yannayanna/projects/llie_benchmark')
TABLES_DIR = PROJECT_ROOT / 'runs/A_in_domain/results/tables'
PLOTS_DIR = PROJECT_ROOT / 'runs/A_in_domain/results/plots'

# 确保目录存在
TABLES_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 读取和整理数据
# ============================================================
print("=" * 60)
print("Experiment A: In-domain Evaluation on LOLv2-Rea")
print("=" * 60)

# 读取原始数据
df = pd.read_csv(TABLES_DIR / 'exp_A_lolv2_rea.csv')

# 清理数据
df['PSNR'] = pd.to_numeric(df['PSNR'], errors='coerce')
df['SSIM'] = pd.to_numeric(df['SSIM'], errors='coerce')
df['LPIPS'] = pd.to_numeric(df['LPIPS'], errors='coerce')

# 按方法类型分类
def get_method_type(method):
    deep_learning = ['Ours', 'Zero-DCE++', 'SCI', 'RUAS', 'Retinex-Net']
    traditional = ['LIME', 'NPE', 'Classic-Retinex']
    if method in deep_learning:
        return 'Deep Learning'
    elif method in traditional:
        return 'Traditional'
    return 'Unknown'

df['Type'] = df['Method'].apply(get_method_type)

# 按PSNR排序
df_sorted = df.sort_values('PSNR', ascending=False).reset_index(drop=True)
df_sorted['Rank'] = range(1, len(df_sorted) + 1)

# ============================================================
# 2. 生成汇总表格
# ============================================================
print("\n>>> Generating summary table...")

# 创建汇总表格
summary_df = df_sorted[['Rank', 'Method', 'Type', 'PSNR', 'SSIM', 'LPIPS']].copy()
summary_df.columns = ['Rank', 'Method', 'Type', 'PSNR↑', 'SSIM↑', 'LPIPS↓']

# 保存CSV
summary_path = TABLES_DIR / 'Table_A_indomain_lolv2_summary.csv'
summary_df.to_csv(summary_path, index=False)
print(f"   Saved: {summary_path}")

# 打印表格
print("\n" + "=" * 70)
print("Table A: In-domain Evaluation Results on LOLv2-Rea (100 test images)")
print("=" * 70)
print(summary_df.to_string(index=False))

# ============================================================
# 3. 生成柱状图
# ============================================================
print("\n>>> Generating bar charts...")

# 定义颜色方案
colors_by_type = {
    'Ours': '#2ecc71',           # 绿色 - 我们的方法
    'Retinex-Net': '#3498db',    # 蓝色 - 深度学习Retinex
    'Zero-DCE++': '#9b59b6',     # 紫色
    'SCI': '#e74c3c',            # 红色
    'RUAS': '#f39c12',           # 橙色
    'LIME': '#1abc9c',           # 青色 - 传统
    'NPE': '#34495e',            # 深灰
    'Classic-Retinex': '#95a5a6' # 浅灰
}

methods = df_sorted['Method'].tolist()
colors = [colors_by_type.get(m, '#7f8c8d') for m in methods]

# ----- 3.1 PSNR对比图 -----
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(methods, df_sorted['PSNR'], color=colors, edgecolor='black', linewidth=0.5)

# 添加数值标签
for bar, val in zip(bars, df_sorted['PSNR']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
            f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('PSNR (dB)', fontsize=12, fontweight='bold')
ax.set_xlabel('Method', fontsize=12)
ax.set_title('Experiment A: PSNR Comparison on LOLv2-Rea (Higher is Better)', 
             fontsize=14, fontweight='bold')
ax.set_ylim(0, max(df_sorted['PSNR']) * 1.15)
ax.axhline(y=df_sorted[df_sorted['Method']=='Ours']['PSNR'].values[0], 
           color='green', linestyle='--', alpha=0.7, label='Ours')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
psnr_path = PLOTS_DIR / 'Fig_A_indomain_PSNR_comparison.png'
plt.savefig(psnr_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: {psnr_path}")

# ----- 3.2 SSIM对比图 -----
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(methods, df_sorted['SSIM'], color=colors, edgecolor='black', linewidth=0.5)

for bar, val in zip(bars, df_sorted['SSIM']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('SSIM', fontsize=12, fontweight='bold')
ax.set_xlabel('Method', fontsize=12)
ax.set_title('Experiment A: SSIM Comparison on LOLv2-Rea (Higher is Better)', 
             fontsize=14, fontweight='bold')
ax.set_ylim(0, min(max(df_sorted['SSIM']) * 1.2, 1.0))
ax.axhline(y=df_sorted[df_sorted['Method']=='Ours']['SSIM'].values[0], 
           color='green', linestyle='--', alpha=0.7, label='Ours')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
ssim_path = PLOTS_DIR / 'Fig_A_indomain_SSIM_comparison.png'
plt.savefig(ssim_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: {ssim_path}")

# ----- 3.3 LPIPS对比图 (越低越好，所以反转) -----
df_lpips_sorted = df.sort_values('LPIPS', ascending=True).reset_index(drop=True)
methods_lpips = df_lpips_sorted['Method'].tolist()
colors_lpips = [colors_by_type.get(m, '#7f8c8d') for m in methods_lpips]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(methods_lpips, df_lpips_sorted['LPIPS'], color=colors_lpips, 
              edgecolor='black', linewidth=0.5)

for bar, val in zip(bars, df_lpips_sorted['LPIPS']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_ylabel('LPIPS', fontsize=12, fontweight='bold')
ax.set_xlabel('Method', fontsize=12)
ax.set_title('Experiment A: LPIPS Comparison on LOLv2-Rea (Lower is Better)', 
             fontsize=14, fontweight='bold')
ax.set_ylim(0, max(df_lpips_sorted['LPIPS']) * 1.15)
ax.axhline(y=df_lpips_sorted[df_lpips_sorted['Method']=='Ours']['LPIPS'].values[0], 
           color='green', linestyle='--', alpha=0.7, label='Ours')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
lpips_path = PLOTS_DIR / 'Fig_A_indomain_LPIPS_comparison.png'
plt.savefig(lpips_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: {lpips_path}")

# ============================================================
# 4. 综合对比图 (3个子图)
# ============================================================
print("\n>>> Generating combined metrics figure...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# PSNR
ax = axes[0]
bars = ax.bar(methods, df_sorted['PSNR'], color=colors, edgecolor='black', linewidth=0.5)
ax.set_ylabel('PSNR (dB)', fontsize=11, fontweight='bold')
ax.set_title('PSNR ↑', fontsize=12, fontweight='bold')
ax.set_ylim(0, max(df_sorted['PSNR']) * 1.15)
for bar, val in zip(bars, df_sorted['PSNR']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
            f'{val:.1f}', ha='center', va='bottom', fontsize=9)
ax.tick_params(axis='x', rotation=45)

# SSIM
ax = axes[1]
bars = ax.bar(methods, df_sorted['SSIM'], color=colors, edgecolor='black', linewidth=0.5)
ax.set_ylabel('SSIM', fontsize=11, fontweight='bold')
ax.set_title('SSIM ↑', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.0)
for bar, val in zip(bars, df_sorted['SSIM']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=9)
ax.tick_params(axis='x', rotation=45)

# LPIPS
ax = axes[2]
bars = ax.bar(methods, df_sorted['LPIPS'], color=colors, edgecolor='black', linewidth=0.5)
ax.set_ylabel('LPIPS', fontsize=11, fontweight='bold')
ax.set_title('LPIPS ↓', fontsize=12, fontweight='bold')
ax.set_ylim(0, max(df_sorted['LPIPS']) * 1.15)
for bar, val in zip(bars, df_sorted['LPIPS']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=9)
ax.tick_params(axis='x', rotation=45)

fig.suptitle('Experiment A: In-domain Evaluation on LOLv2-Rea', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
all_path = PLOTS_DIR / 'Fig_A_indomain_all_metrics.png'
plt.savefig(all_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: {all_path}")

# ============================================================
# 5. 雷达图
# ============================================================
print("\n>>> Generating radar chart...")

# 归一化指标用于雷达图
def normalize(data, reverse=False):
    min_val = data.min()
    max_val = data.max()
    if max_val == min_val:
        return np.ones_like(data) * 0.5
    if reverse:
        return (max_val - data) / (max_val - min_val)
    return (data - min_val) / (max_val - min_val)

# 准备数据
methods_radar = df_sorted['Method'].tolist()
psnr_norm = normalize(df_sorted['PSNR'].values)
ssim_norm = normalize(df_sorted['SSIM'].values)
lpips_norm = normalize(df_sorted['LPIPS'].values, reverse=True)  # LPIPS越低越好

# 雷达图
categories = ['PSNR', 'SSIM', 'LPIPS']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]  # 闭合

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

for i, method in enumerate(methods_radar):
    values = [psnr_norm[i], ssim_norm[i], lpips_norm[i]]
    values += values[:1]
    
    color = colors_by_type.get(method, '#7f8c8d')
    linewidth = 3 if method == 'Ours' else 1.5
    alpha = 1.0 if method == 'Ours' else 0.6
    
    ax.plot(angles, values, 'o-', linewidth=linewidth, label=method, color=color, alpha=alpha)
    if method == 'Ours':
        ax.fill(angles, values, alpha=0.2, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
ax.set_title('Experiment A: Normalized Performance Radar Chart\n(Higher area = Better)', 
             fontsize=13, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

radar_path = PLOTS_DIR / 'Fig_A_indomain_radar.png'
plt.savefig(radar_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: {radar_path}")

# ============================================================
# 6. 方法类型对比统计
# ============================================================
print("\n>>> Generating method type comparison...")

# 按类型统计平均值
type_stats = df.groupby('Type').agg({
    'PSNR': 'mean',
    'SSIM': 'mean', 
    'LPIPS': 'mean'
}).round(4)

type_stats_path = TABLES_DIR / 'Table_A_indomain_type_comparison.csv'
type_stats.to_csv(type_stats_path)
print(f"   Saved: {type_stats_path}")

print("\nMethod Type Comparison (Average):")
print(type_stats)

# ============================================================
# 7. 打印最终汇总
# ============================================================
print("\n" + "=" * 60)
print("GENERATED FILES SUMMARY")
print("=" * 60)
print("\n[Tables]")
print(f"  1. {summary_path.name}")
print(f"     - In-domain evaluation summary with ranking")
print(f"  2. {type_stats_path.name}")
print(f"     - Comparison by method type (DL vs Traditional)")

print("\n[Figures]")
print(f"  1. {psnr_path.name}")
print(f"     - Bar chart: PSNR comparison")
print(f"  2. {ssim_path.name}")
print(f"     - Bar chart: SSIM comparison")
print(f"  3. {lpips_path.name}")
print(f"     - Bar chart: LPIPS comparison")
print(f"  4. {all_path.name}")
print(f"     - Combined: All metrics in one figure")
print(f"  5. {radar_path.name}")
print(f"     - Radar chart: Normalized performance")

print("\n" + "=" * 60)
print("EXPERIMENT A ANALYSIS COMPLETE")
print("=" * 60)
