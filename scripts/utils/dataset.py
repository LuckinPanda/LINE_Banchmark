#!/usr/bin/env python3
"""
统一数据集类 - 支持 low|gt 格式的文件列表
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional, Callable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PairedImageDataset(Dataset):
    """配对图像数据集"""
    
    def __init__(self, 
                 list_file: str,
                 crop_size: Optional[int] = 256,
                 transforms: Optional[Callable] = None,
                 return_path: bool = False):
        """
        Args:
            list_file: 文件列表路径，每行格式 low_path|gt_path
            crop_size: 随机裁剪大小，None 表示不裁剪
            transforms: 额外的数据增强
            return_path: 是否返回文件路径
        """
        self.list_file = list_file
        self.crop_size = crop_size
        self.transforms = transforms
        self.return_path = return_path
        
        self.pairs = self._load_pairs()
    
    def _load_pairs(self) -> List[Tuple[str, str]]:
        """加载文件列表"""
        pairs = []
        with open(self.list_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or '|' not in line:
                    continue
                low_path, gt_path = line.split('|', 1)
                pairs.append((low_path.strip(), gt_path.strip()))
        return pairs
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def _load_image(self, path: str) -> np.ndarray:
        """加载并预处理图像"""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return img
    
    def _random_crop(self, imgs: List[np.ndarray], size: int) -> List[np.ndarray]:
        """随机裁剪多张图像（保持一致位置）"""
        h, w = imgs[0].shape[:2]
        if h < size or w < size:
            # 如果图像太小，先 resize
            scale = max(size / h, size / w)
            new_h, new_w = int(h * scale) + 1, int(w * scale) + 1
            imgs = [cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR) for img in imgs]
            h, w = new_h, new_w
        
        top = np.random.randint(0, h - size + 1)
        left = np.random.randint(0, w - size + 1)
        
        return [img[top:top+size, left:left+size] for img in imgs]
    
    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """转换为 CHW 格式 tensor"""
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img.copy())
    
    def __getitem__(self, idx: int) -> dict:
        low_path, gt_path = self.pairs[idx]
        
        # 加载图像
        low_img = self._load_image(low_path)
        gt_img = self._load_image(gt_path)
        
        # 随机裁剪
        if self.crop_size:
            low_img, gt_img = self._random_crop([low_img, gt_img], self.crop_size)
        
        # 数据增强
        if self.transforms:
            low_img, gt_img = self.transforms(low_img, gt_img)
        
        # 转换为 tensor
        low_tensor = self._to_tensor(low_img)
        gt_tensor = self._to_tensor(gt_img)
        
        result = {
            'low': low_tensor,
            'gt': gt_tensor,
        }
        
        if self.return_path:
            result['low_path'] = low_path
            result['gt_path'] = gt_path
        
        return result


class SingleImageDataset(Dataset):
    """单图像数据集（用于推理）"""
    
    def __init__(self, 
                 list_file: str = None,
                 image_dir: str = None,
                 gt_dir: str = None):
        """
        Args:
            list_file: 文件列表路径
            image_dir: 图像目录
            gt_dir: GT 目录（可选）
        """
        self.images = []
        self.gts = []
        
        if list_file:
            self._load_from_list(list_file)
        elif image_dir:
            self._load_from_dir(image_dir, gt_dir)
    
    def _load_from_list(self, list_file: str):
        """从列表文件加载"""
        with open(list_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if '|' in line:
                    low, gt = line.split('|', 1)
                    self.images.append(low.strip())
                    self.gts.append(gt.strip())
                else:
                    self.images.append(line)
                    self.gts.append(None)
    
    def _load_from_dir(self, image_dir: str, gt_dir: str = None):
        """从目录加载"""
        valid_ext = ['.png', '.jpg', '.jpeg', '.bmp']
        image_dir = Path(image_dir)
        
        for img_path in sorted(image_dir.iterdir()):
            if img_path.suffix.lower() in valid_ext:
                self.images.append(str(img_path))
                if gt_dir:
                    gt_path = Path(gt_dir) / img_path.name
                    self.gts.append(str(gt_path) if gt_path.exists() else None)
                else:
                    self.gts.append(None)
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> dict:
        img_path = self.images[idx]
        gt_path = self.gts[idx]
        
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        
        result = {
            'image': torch.from_numpy(img.copy()),
            'path': img_path,
            'name': Path(img_path).stem
        }
        
        if gt_path and os.path.exists(gt_path):
            gt = cv2.imread(gt_path, cv2.IMREAD_COLOR)
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
            gt = gt.astype(np.float32) / 255.0
            gt = np.transpose(gt, (2, 0, 1))
            result['gt'] = torch.from_numpy(gt.copy())
            result['gt_path'] = gt_path
        
        return result


# ============================================================
# 便捷函数：测试集路径映射
# ============================================================

# 项目根目录
_PROJECT_ROOT = Path(__file__).parent.parent.parent

# 测试集 split 文件映射
TESTSET_SPLITS = {
    'LOLv2-Rea':        'splits/lolv2_rea_test.txt',
    'LSRW':             'splits/lsrw_test.txt',
    'BrighteningTrain': 'splits/bright_test.txt',
    'DICM':             'splits/dicm_test.txt',
    'SID_sRGB':         'splits/sid_test.txt',
    'LOLv1':            'splits/lolv1_test.txt',
    'lol_eval15':       'splits/lol_eval15.txt',
    'SICE':             'splits/sice_test.txt',
}

# 哪些测试集没有 GT
NO_GT_SETS = {'DICM', 'SID_sRGB'}


def get_test_dataset_paths(testset: str):
    """
    返回 (input_paths, gt_paths) 列表。
    若无 GT，gt_paths 全为 None。
    路径已转为绝对路径。
    """
    split_file = _PROJECT_ROOT / TESTSET_SPLITS[testset]
    input_paths, gt_paths = [], []

    with open(split_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if '|' in line:
                low, gt = line.split('|', 1)
                low, gt = low.strip(), gt.strip()
                # 相对路径转绝对路径
                if not Path(low).is_absolute():
                    low = str(_PROJECT_ROOT / low)
                if not Path(gt).is_absolute():
                    gt = str(_PROJECT_ROOT / gt)
                input_paths.append(Path(low))
                gt_paths.append(Path(gt))
            else:
                p = line
                if not Path(p).is_absolute():
                    p = str(_PROJECT_ROOT / p)
                input_paths.append(Path(p))
                gt_paths.append(None)

    return input_paths, gt_paths


def get_test_dataset(testset: str) -> SingleImageDataset:
    """返回指定测试集的 SingleImageDataset（用于推理）。"""
    split_file = str(_PROJECT_ROOT / TESTSET_SPLITS[testset])
    return SingleImageDataset(list_file=split_file)
