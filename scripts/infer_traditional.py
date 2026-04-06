#!/usr/bin/env python3
"""
传统方法推理脚本
支持 LIME、NPE、Classic-Retinex
"""

import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import get_test_dataset_paths


def apply_lime(image: np.ndarray) -> np.ndarray:
    """LIME 算法"""
    # 简化版 LIME 实现
    # 实际使用时应集成真实 LIME 代码
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0].astype(np.float32) / 255.0
    
    # Gamma 校正增强
    gamma = 0.8
    enhanced_l = np.power(l_channel, 1.0/gamma)
    
    lab[:, :, 0] = (enhanced_l * 255).clip(0, 255).astype(np.uint8)
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced


def apply_npe(image: np.ndarray) -> np.ndarray:
    """NPE (Naturalness Preserved Enhancement) 算法"""
    # 简化版 NPE 实现
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0].astype(np.float32) / 255.0
    
    # 直方图均衡化
    enhanced_l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l_channel.astype(np.uint8))
    
    lab[:, :, 0] = enhanced_l
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced


def apply_classic_retinex(image: np.ndarray) -> np.ndarray:
    """Classic Retinex 算法"""
    # 简化版 Retinex 实现
    # 实际应使用 SSR/MSR 等经典 Retinex 变体
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0].astype(np.float32) / 255.0
    
    # 单尺度 Retinex
    sigma = 50
    blur = cv2.GaussianBlur(l_channel, (0,0), sigma)
    enhanced_l = np.log1p(l_channel) - np.log1p(blur)
    enhanced_l = (enhanced_l - enhanced_l.min()) / (enhanced_l.max() - enhanced_l.min())
    
    lab[:, :, 0] = (enhanced_l * 255).clip(0, 255).astype(np.uint8)
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    
    return enhanced


def inference_traditional(methods: list, testsets: list, output_dir: str):
    """执行传统方法推理"""
    output_path = Path(output_dir)
    
    method_funcs = {
        'LIME': apply_lime,
        'NPE': apply_npe,
        'Classic-Retinex': apply_classic_retinex
    }
    
    for method in methods:
        print(f"========================================")
        print(f"推理：{method}")
        print(f"========================================")
        
        func = method_funcs[method]
        
        for testset in testsets:
            print(f"----------------------------------------")
            print(f"测试集：{testset}")
            print(f"----------------------------------------")
            
            # 获取测试集路径
            img_paths, gt_paths = get_test_dataset_paths(testset)
            
            method_output = output_path / method / testset
            method_output.mkdir(parents=True, exist_ok=True)
            
            for idx in tqdm(range(len(img_paths)), desc="推理中"):
                img_path = img_paths[idx]
                img_name = img_path.parent.name if img_path.stem.lower() == 'input' else img_path.stem
                
                # 读取图像
                image = cv2.imread(str(img_path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # 增强
                enhanced = func(image)
                
                # 保存
                save_path = method_output / f"{img_name}.png"
                cv2.imwrite(str(save_path), cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
            
            print(f"✓ {method} - {testset} 完成")
            print("")
        
        print(f"✓ {method} 推理完成")
        print("")
    
    print("========================================")
    print("✓ 传统方法推理全部完成！")
    print("========================================")


def main():
    parser = argparse.ArgumentParser(description='Traditional methods inference')
    parser.add_argument('--methods', type=str, nargs='+',
                       default=['LIME', 'NPE', 'Classic-Retinex'],
                       help='Methods to run')
    parser.add_argument('--testsets', type=str, nargs='+',
                       default=['LOLv2-Rea', 'LSRW', 'BrighteningTrain', 'DICM', 'SID_sRGB'],
                       help='Test datasets')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    
    args = parser.parse_args()
    
    inference_traditional(args.methods, args.testsets, args.output)


if __name__ == '__main__':
    main()
