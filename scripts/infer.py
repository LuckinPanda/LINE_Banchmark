#!/usr/bin/env python3
"""
深度学习模型推理脚本
支持所有深度学习方法的多测试集推理
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import numpy as np

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import get_test_dataset
from scripts.utils.model_loader import load_model


def save_image(image: torch.Tensor, path: Path):
    """保存图像"""
    image = image.clamp(0, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
    image = (image * 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def inference(checkpoint_path: str, testset: str, output_dir: str):
    """执行推理"""
    # 加载模型
    model, model_name = load_model(checkpoint_path)
    model = model.cuda()
    model.eval()
    
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 加载测试集
    dataset = get_test_dataset(testset)
    
    print(f"模型：{model_name}")
    print(f"测试集：{testset} ({len(dataset)} 张图像)")
    print(f"输出：{output_dir}")
    print("")
    
    # 推理
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc="推理中"):
            input_img, gt_img, img_name = dataset[idx]
            
            # 推理
            input_img = input_img.unsqueeze(0).cuda()
            enhanced = model(input_img)
            
            # 保存结果
            save_image(enhanced, output_path / f"{img_name}.png")
    
    print(f"✓ 推理完成，保存 {len(dataset)} 张图像")


def main():
    parser = argparse.ArgumentParser(description='Inference script')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--testset', type=str, required=True,
                       choices=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'DICM', 'SID_sRGB'],
                       help='Test dataset')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    
    args = parser.parse_args()
    
    inference(args.checkpoint, args.testset, args.output)


if __name__ == '__main__':
    main()
