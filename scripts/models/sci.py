#!/usr/bin/env python3
"""
SCI (Self-Calibrated Illumination) Model Wrapper for Unified Training
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加 SCI 路径
SCI_PATH = Path(__file__).parent.parent.parent.parent / "SCI/CVPR"
if SCI_PATH.exists():
    sys.path.insert(0, str(SCI_PATH))


class SCIWrapper(nn.Module):
    """
    SCI: Self-Calibrated Illumination wrapper for unified training framework
    """
    
    def __init__(self, config: dict = None):
        super().__init__()
        
        config = config or {}
        model_cfg = config.get('model', {})
        
        try:
            # 确保正确的路径优先
            import sys
            sci_path = str(SCI_PATH)
            # 移除可能冲突的路径
            for p in list(sys.path):
                if 'Zero-DCE' in p:
                    sys.path.remove(p)
            if sci_path in sys.path:
                sys.path.remove(sci_path)
            sys.path.insert(0, sci_path)
            
            # 导入 SCI 模型
            import importlib
            model_module = importlib.import_module('model')
            self.model = model_module.Network()
            self._use_original = True
            print("Loaded original SCI model")
        except (ImportError, AttributeError) as e:
            print(f"Warning: Could not import SCI model: {e}")
            print("Using simplified SCI implementation")
            self._use_original = False
            self._build_simplified_model(config)
    
    def _build_simplified_model(self, config: dict):
        """构建简化版 SCI 模型"""
        model_cfg = config.get('model', {})
        stages = model_cfg.get('stages', 3)
        channels = model_cfg.get('channels', 32)
        
        # 增强网络
        self.enhance = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
        # 校准网络
        self.calibrate = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
        self.stages = stages
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        if self._use_original:
            # 原版 SCI 模型返回 (ilist, rlist, inlist, attlist)
            ilist, rlist, inlist, attlist = self.model(x)
            # rlist 是反射率（增强后的图像），使用最后一个
            if rlist:
                enhanced = rlist[-1]
            else:
                enhanced = x
        else:
            # 简化版：迭代增强
            enhanced = x
            for _ in range(self.stages):
                # 估计光照增量
                delta = self.enhance(enhanced)
                enhanced = enhanced + delta
                enhanced = torch.clamp(enhanced, 0.0, 1.0)
                
                # 校准
                calib = self.calibrate(enhanced)
                enhanced = enhanced - calib * 0.1
                enhanced = torch.clamp(enhanced, 0.0, 1.0)
        
        return torch.clamp(enhanced, 0.0, 1.0)
    
    def forward_train(self, x: torch.Tensor, gt: torch.Tensor):
        """训练时的前向传播"""
        enhanced = self.forward(x)
        
        # L1 重建损失
        loss_recon = F.l1_loss(enhanced, gt)
        
        return loss_recon, enhanced


# 别名
SCI = SCIWrapper
