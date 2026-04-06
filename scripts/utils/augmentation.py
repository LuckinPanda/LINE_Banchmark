#!/usr/bin/env python3
"""
数据增强工具
"""

import numpy as np
import cv2
from typing import Tuple, Dict, Any, List


def get_train_transforms(config: Dict[str, Any]):
    """根据配置获取训练增强"""
    aug_cfg = config.get('train', {}).get('augment', {})
    
    transforms = []
    
    if aug_cfg.get('hflip', True):
        transforms.append(RandomHFlip())
    
    if aug_cfg.get('vflip', True):
        transforms.append(RandomVFlip())
    
    if aug_cfg.get('rot90', True):
        transforms.append(RandomRot90())
    
    if aug_cfg.get('color_jitter', False):
        transforms.append(ColorJitter())
    
    return Compose(transforms)


class Compose:
    """组合多个变换"""
    
    def __init__(self, transforms: List):
        self.transforms = transforms
    
    def __call__(self, low: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        for t in self.transforms:
            low, gt = t(low, gt)
        return low, gt


class RandomHFlip:
    """随机水平翻转"""
    
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, low: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.random() < self.p:
            low = np.flip(low, axis=1).copy()
            gt = np.flip(gt, axis=1).copy()
        return low, gt


class RandomVFlip:
    """随机垂直翻转"""
    
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, low: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.random() < self.p:
            low = np.flip(low, axis=0).copy()
            gt = np.flip(gt, axis=0).copy()
        return low, gt


class RandomRot90:
    """随机90度旋转"""
    
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, low: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if np.random.random() < self.p:
            k = np.random.randint(1, 4)
            low = np.rot90(low, k).copy()
            gt = np.rot90(gt, k).copy()
        return low, gt


class ColorJitter:
    """颜色抖动（仅用于特定实验）"""
    
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, 
                 saturation: float = 0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
    
    def __call__(self, low: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # 对低光图像做轻微颜色抖动
        # 注意：这里只对 low 做增强，gt 保持不变
        
        # 亮度
        if self.brightness > 0:
            factor = 1 + np.random.uniform(-self.brightness, self.brightness)
            low = np.clip(low * factor, 0, 1)
        
        # 对比度
        if self.contrast > 0:
            factor = 1 + np.random.uniform(-self.contrast, self.contrast)
            mean = low.mean()
            low = np.clip((low - mean) * factor + mean, 0, 1)
        
        return low, gt


class RandomCrop:
    """随机裁剪"""
    
    def __init__(self, size: int):
        self.size = size
    
    def __call__(self, low: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = low.shape[:2]
        
        if h < self.size or w < self.size:
            scale = max(self.size / h, self.size / w)
            new_h, new_w = int(h * scale) + 1, int(w * scale) + 1
            low = cv2.resize(low, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            gt = cv2.resize(gt, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            h, w = new_h, new_w
        
        top = np.random.randint(0, h - self.size + 1)
        left = np.random.randint(0, w - self.size + 1)
        
        low = low[top:top+self.size, left:left+self.size]
        gt = gt[top:top+self.size, left:left+self.size]
        
        return low, gt
