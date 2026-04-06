#!/usr/bin/env python3
"""
可视化拼图脚本 - 生成论文级别的定性对比图

列顺序固定为: Low | GT | Ours | ReLLIE | SCI | Zero-DCE++ | LIME | NPE

Usage:
    python scripts/make_qual_grid.py \
        --dataset LOLv2-Rea \
        --img_list results/qualitative/LOLv2_selected8.txt \
        --cols Low,GT,Ours,ReLLIE,SCI,ZeroDCEpp,LIME,NPE \
        --pred_roots path_map.json \
        --out results/qualitative/A_LOLv2_grid.png
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional

import cv2
import numpy as np

# 默认列顺序
DEFAULT_COLS = ['Low', 'GT', 'Ours', 'ReLLIE', 'SCI', 'Zero-DCE++', 'LIME', 'NPE']


def load_image(path: str, size: tuple = None) -> np.ndarray:
    """加载并调整图像大小"""
    if not os.path.exists(path):
        return None
    
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    
    if size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    
    return img


def add_text_label(img: np.ndarray, text: str, position: str = 'top',
                   font_scale: float = 0.8, thickness: int = 2,
                   bg_color: tuple = (0, 0, 0), text_color: tuple = (255, 255, 255)) -> np.ndarray:
    """在图像上添加文字标签"""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # 计算文字大小
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # 添加背景
    if position == 'top':
        y = text_h + 10
        x = (w - text_w) // 2
        cv2.rectangle(img, (0, 0), (w, text_h + 15), bg_color, -1)
    else:  # bottom
        y = h - 10
        x = (w - text_w) // 2
        cv2.rectangle(img, (0, h - text_h - 15), (w, h), bg_color, -1)
    
    # 添加文字
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness)
    
    return img


def create_grid(images: List[List[np.ndarray]], 
                labels_row: List[str] = None,
                labels_col: List[str] = None,
                cell_size: tuple = (256, 256),
                gap: int = 2,
                label_font_scale: float = 0.6) -> np.ndarray:
    """创建图像网格"""
    n_rows = len(images)
    n_cols = max(len(row) for row in images) if images else 0
    
    cell_h, cell_w = cell_size
    
    # 计算总尺寸
    total_h = n_rows * cell_h + (n_rows - 1) * gap
    total_w = n_cols * cell_w + (n_cols - 1) * gap
    
    # 如果有列标签，增加顶部空间
    if labels_col:
        total_h += 30
    
    # 创建画布（白色背景）
    canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255
    
    # 起始 y 位置
    start_y = 30 if labels_col else 0
    
    # 放置图像
    for i, row in enumerate(images):
        for j, img in enumerate(row):
            y = start_y + i * (cell_h + gap)
            x = j * (cell_w + gap)
            
            if img is not None:
                # 调整大小
                img_resized = cv2.resize(img, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
                canvas[y:y+cell_h, x:x+cell_w] = img_resized
            else:
                # 空白/缺失图像
                cv2.rectangle(canvas, (x, y), (x+cell_w, y+cell_h), (200, 200, 200), -1)
                cv2.putText(canvas, 'N/A', (x + cell_w//2 - 20, y + cell_h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
    
    # 添加列标签
    if labels_col:
        font = cv2.FONT_HERSHEY_SIMPLEX
        for j, label in enumerate(labels_col):
            x = j * (cell_w + gap) + cell_w // 2
            (text_w, _), _ = cv2.getTextSize(label, font, label_font_scale, 1)
            cv2.putText(canvas, label, (x - text_w // 2, 20), 
                       font, label_font_scale, (0, 0, 0), 1)
    
    return canvas


def select_images(list_file: str, n_random: int = 4, seed: int = 0) -> List[str]:
    """从列表中选择图像"""
    np.random.seed(seed)
    
    images = []
    with open(list_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if '|' in line:
                low, _ = line.split('|', 1)
                images.append(low.strip())
            else:
                images.append(line)
    
    # 随机选择
    if len(images) > n_random:
        selected = list(np.random.choice(images, n_random, replace=False))
    else:
        selected = images
    
    return selected


def make_qualitative_grid(args):
    """生成定性对比图"""
    # 加载预测路径映射
    pred_roots = {}
    if args.pred_roots:
        if args.pred_roots.endswith('.json'):
            with open(args.pred_roots, 'r') as f:
                pred_roots = json.load(f)
        else:
            # 解析 key=value,key2=value2 格式
            for pair in args.pred_roots.split(','):
                if '=' in pair:
                    k, v = pair.split('=', 1)
                    pred_roots[k.strip()] = v.strip()
    
    # 确定列
    cols = args.cols.split(',') if args.cols else DEFAULT_COLS
    
    # 确定要展示的图像
    if args.img_list and os.path.exists(args.img_list):
        selected_images = []
        with open(args.img_list, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    selected_images.append(line)
    else:
        # 从 test list 中选择
        selected_images = select_images(args.test_list, args.n_images, args.seed)
    
    print(f"Selected {len(selected_images)} images")
    
    # 构建网格
    grid_images = []
    
    for img_path in selected_images:
        row = []
        name = Path(img_path).stem
        
        for col in cols:
            col_lower = col.lower().replace('-', '').replace('+', 'p').replace(' ', '')
            
            if col_lower == 'low':
                # 低光输入
                img = load_image(img_path)
            elif col_lower == 'gt':
                # GT（从 test list 获取）
                gt_path = pred_roots.get('GT', None)
                if gt_path:
                    img = load_image(os.path.join(gt_path, f"{name}.png"))
                else:
                    img = None
            else:
                # 方法预测
                pred_dir = pred_roots.get(col, pred_roots.get(col_lower, None))
                if pred_dir:
                    # 尝试多种文件名
                    candidates = [
                        os.path.join(pred_dir, f"{name}.png"),
                        os.path.join(pred_dir, f"{name}.jpg"),
                        os.path.join(pred_dir, Path(img_path).name),
                    ]
                    img = None
                    for cand in candidates:
                        if os.path.exists(cand):
                            img = load_image(cand)
                            break
                else:
                    img = None
            
            row.append(img)
        
        grid_images.append(row)
    
    # 创建网格
    cell_size = (args.cell_size, args.cell_size)
    grid = create_grid(grid_images, labels_col=cols, cell_size=cell_size, gap=args.gap)
    
    # 保存
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved: {out_path}")
    
    # 如果需要，也保存高分辨率版本
    if args.hires:
        hires_path = out_path.with_stem(out_path.stem + '_hires')
        cell_size_hires = (args.cell_size * 2, args.cell_size * 2)
        grid_hires = create_grid(grid_images, labels_col=cols, cell_size=cell_size_hires, gap=args.gap)
        cv2.imwrite(str(hires_path), grid_hires)
        print(f"Saved hi-res: {hires_path}")


def generate_selected_list(test_list: str, out_path: str, n_random: int = 4, 
                           n_manual: int = 4, seed: int = 0):
    """生成选图列表文件"""
    np.random.seed(seed)
    
    # 加载所有图像
    images = []
    with open(test_list, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if '|' in line:
                low, _ = line.split('|', 1)
                images.append(low.strip())
            else:
                images.append(line)
    
    # 随机选择
    random_selected = list(np.random.choice(images, min(n_random, len(images)), replace=False))
    
    # 写入文件
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_path, 'w') as f:
        f.write("# Random selected (seed=0)\n")
        for img in random_selected:
            f.write(f"{img}\n")
        
        f.write(f"\n# Manual selected (add {n_manual} images below)\n")
        f.write("# <add paths here>\n")
    
    print(f"Generated: {out_path}")
    print(f"Please manually add {n_manual} challenging images to the file.")


def main():
    parser = argparse.ArgumentParser(description='Generate qualitative comparison grids')
    parser.add_argument('--dataset', type=str, default='',
                       help='Dataset name')
    parser.add_argument('--img_list', type=str, default=None,
                       help='Path to selected image list')
    parser.add_argument('--test_list', type=str, default=None,
                       help='Path to test list (for random selection)')
    parser.add_argument('--cols', type=str, default=None,
                       help='Comma-separated column names')
    parser.add_argument('--pred_roots', type=str, default=None,
                       help='JSON file or key=value pairs mapping methods to prediction dirs')
    parser.add_argument('--out', type=str, required=True,
                       help='Output image path')
    parser.add_argument('--cell_size', type=int, default=256,
                       help='Cell size in pixels')
    parser.add_argument('--gap', type=int, default=2,
                       help='Gap between cells')
    parser.add_argument('--n_images', type=int, default=8,
                       help='Number of images to show')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed for image selection')
    parser.add_argument('--hires', action='store_true',
                       help='Also save high-resolution version')
    parser.add_argument('--generate_list', action='store_true',
                       help='Generate selected image list file')
    args = parser.parse_args()
    
    if args.generate_list:
        if not args.test_list:
            print("Error: --test_list required when using --generate_list")
            return
        generate_selected_list(args.test_list, args.out, n_random=4, n_manual=4, seed=args.seed)
    else:
        make_qualitative_grid(args)


if __name__ == '__main__':
    main()
