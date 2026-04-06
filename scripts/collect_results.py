#!/usr/bin/env python3
"""
结果汇总脚本 - 自动合并各实验 CSV 为论文最终表格

Usage:
    python scripts/collect_results.py --exp_dir results/tables/ --out results/tables/
"""

import os
import sys
import csv
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any

import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """加载 CSV 文件"""
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def merge_in_domain(tables_dir: str, output_path: str):
    """合并 Table 1: In-domain 结果"""
    # 查找所有 A_*.csv 文件
    csv_files = list(Path(tables_dir).glob('A_*.csv'))
    
    all_data = []
    for csv_file in csv_files:
        df = load_csv(str(csv_file))
        if not df.empty:
            all_data.append(df)
    
    if all_data:
        merged = pd.concat(all_data, ignore_index=True)
        
        # 排序：按 Dataset, Method 排序
        if 'Dataset' in merged.columns and 'Method' in merged.columns:
            merged = merged.sort_values(['Dataset', 'Method'])
        
        # 去重
        merged = merged.drop_duplicates()
        
        merged.to_csv(output_path, index=False)
        print(f"Merged Table 1 (In-domain): {output_path}")
        return merged
    
    return pd.DataFrame()


def merge_zero_shot(tables_dir: str, output_path: str):
    """合并 Table 2: Zero-shot 矩阵"""
    csv_files = list(Path(tables_dir).glob('C_*.csv'))
    
    all_data = []
    for csv_file in csv_files:
        df = load_csv(str(csv_file))
        if not df.empty:
            all_data.append(df)
    
    if all_data:
        merged = pd.concat(all_data, ignore_index=True)
        
        # 排序
        sort_cols = [c for c in ['SourceTrain', 'TargetTest', 'Method'] if c in merged.columns]
        if sort_cols:
            merged = merged.sort_values(sort_cols)
        
        merged = merged.drop_duplicates()
        merged.to_csv(output_path, index=False)
        print(f"Merged Table 2 (Zero-shot): {output_path}")
        return merged
    
    return pd.DataFrame()


def merge_few_shot(tables_dir: str, output_path: str):
    """合并 Table 3: Few-shot 结果"""
    csv_files = list(Path(tables_dir).glob('D_*.csv'))
    
    all_data = []
    for csv_file in csv_files:
        df = load_csv(str(csv_file))
        if not df.empty:
            all_data.append(df)
    
    if all_data:
        merged = pd.concat(all_data, ignore_index=True)
        
        # 排序
        sort_cols = [c for c in ['SourceTrain', 'K', 'Method'] if c in merged.columns]
        if sort_cols:
            merged = merged.sort_values(sort_cols)
        
        merged = merged.drop_duplicates()
        merged.to_csv(output_path, index=False)
        print(f"Merged Table 3 (Few-shot): {output_path}")
        return merged
    
    return pd.DataFrame()


def merge_ablation(tables_dir: str, output_path: str):
    """合并 Table 4: Ablation 结果"""
    csv_files = list(Path(tables_dir).glob('F_*.csv'))
    
    all_data = []
    for csv_file in csv_files:
        df = load_csv(str(csv_file))
        if not df.empty:
            all_data.append(df)
    
    if all_data:
        merged = pd.concat(all_data, ignore_index=True)
        
        # 排序
        sort_cols = [c for c in ['TrainSet', 'Variant'] if c in merged.columns]
        if sort_cols:
            merged = merged.sort_values(sort_cols)
        
        merged = merged.drop_duplicates()
        merged.to_csv(output_path, index=False)
        print(f"Merged Table 4 (Ablation): {output_path}")
        return merged
    
    return pd.DataFrame()


def format_latex_table(df: pd.DataFrame, caption: str = '', label: str = '') -> str:
    """将 DataFrame 格式化为 LaTeX 表格"""
    if df.empty:
        return ""
    
    # 获取列名
    cols = list(df.columns)
    n_cols = len(cols)
    
    # 生成 LaTeX
    latex = []
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    if caption:
        latex.append(f"\\caption{{{caption}}}")
    if label:
        latex.append(f"\\label{{{label}}}")
    
    # 列格式
    col_format = '|' + 'c|' * n_cols
    latex.append(f"\\begin{{tabular}}{{{col_format}}}")
    latex.append("\\hline")
    
    # 表头
    header = ' & '.join([f"\\textbf{{{c}}}" for c in cols])
    latex.append(f"{header} \\\\")
    latex.append("\\hline")
    
    # 数据行
    for _, row in df.iterrows():
        values = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                values.append(f"{v:.4f}")
            else:
                values.append(str(v))
        latex.append(' & '.join(values) + ' \\\\')
    
    latex.append("\\hline")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    
    return '\n'.join(latex)


def create_summary_report(tables_dir: str, output_path: str):
    """生成汇总报告"""
    report = []
    report.append("=" * 60)
    report.append("LLIE Benchmark Results Summary")
    report.append("=" * 60)
    report.append("")
    
    # 统计各表格
    for pattern, name in [
        ('A_*.csv', 'In-domain (Table 1)'),
        ('B_*.csv', 'Data Efficiency (Table B)'),
        ('C_*.csv', 'Zero-shot (Table 2)'),
        ('D_*.csv', 'Few-shot (Table 3)'),
        ('E_*.csv', 'RL Steps (Table E)'),
        ('F_*.csv', 'Ablation (Table 4)'),
    ]:
        files = list(Path(tables_dir).glob(pattern))
        report.append(f"{name}:")
        report.append(f"  Files found: {len(files)}")
        
        if files:
            total_rows = 0
            for f in files:
                df = load_csv(str(f))
                total_rows += len(df)
                report.append(f"    - {f.name}: {len(df)} rows")
            report.append(f"  Total rows: {total_rows}")
        report.append("")
    
    # 写入报告
    with open(output_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"Summary report: {output_path}")
    return '\n'.join(report)


def main():
    parser = argparse.ArgumentParser(description='Collect and merge experiment results')
    parser.add_argument('--exp_dir', type=str, default='results/tables/',
                       help='Directory containing experiment CSV files')
    parser.add_argument('--out', type=str, default='results/tables/',
                       help='Output directory for merged tables')
    parser.add_argument('--latex', action='store_true',
                       help='Also generate LaTeX tables')
    args = parser.parse_args()
    
    exp_dir = Path(args.exp_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 合并各表格
    print("\nMerging experiment results...")
    print("=" * 60)
    
    table1 = merge_in_domain(str(exp_dir), str(out_dir / 'Table1_in_domain_final.csv'))
    table2 = merge_zero_shot(str(exp_dir), str(out_dir / 'Table2_zero_shot_final.csv'))
    table3 = merge_few_shot(str(exp_dir), str(out_dir / 'Table3_fewshot_final.csv'))
    table4 = merge_ablation(str(exp_dir), str(out_dir / 'Table4_ablation_final.csv'))
    
    # 生成汇总报告
    create_summary_report(str(exp_dir), str(out_dir / 'summary_report.txt'))
    
    # 生成 LaTeX
    if args.latex:
        latex_dir = out_dir / 'latex'
        latex_dir.mkdir(exist_ok=True)
        
        tables = [
            (table1, 'In-domain Performance Comparison', 'tab:indomain'),
            (table2, 'Zero-shot Generalization Results', 'tab:zeroshot'),
            (table3, 'Few-shot Adaptation Results', 'tab:fewshot'),
            (table4, 'Ablation Study Results', 'tab:ablation'),
        ]
        
        for df, caption, label in tables:
            if not df.empty:
                latex = format_latex_table(df, caption, label)
                filename = label.replace('tab:', '') + '.tex'
                with open(latex_dir / filename, 'w') as f:
                    f.write(latex)
        
        print(f"\nLaTeX tables saved to {latex_dir}")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
