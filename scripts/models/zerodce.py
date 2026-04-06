#!/usr/bin/env python3
"""
Zero-DCE++ Model Wrapper for Unified Training
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加 Zero-DCE 路径
ZERODCE_PATH = Path(__file__).parent.parent.parent.parent / "Zero-DCE/Zero-DCE_code"
if ZERODCE_PATH.exists():
    sys.path.insert(0, str(ZERODCE_PATH))


class ZeroDCEWrapper(nn.Module):
    """
    Zero-DCE++ wrapper for unified training framework
    """
    
    def __init__(self, config: dict = None):
        super().__init__()
        
        config = config or {}
        model_cfg = config.get('model', {})
        
        try:
            # 确保正确的路径优先
            import sys
            zerodce_path = str(ZERODCE_PATH)
            if zerodce_path in sys.path:
                sys.path.remove(zerodce_path)
            sys.path.insert(0, zerodce_path)
            
            # 导入 Zero-DCE 模型
            import importlib
            model_module = importlib.import_module('model')
            self.model = model_module.enhance_net_nopool()
            self._use_original = True
            print("Loaded original Zero-DCE model")
        except (ImportError, AttributeError) as e:
            print(f"Warning: Could not import Zero-DCE model: {e}")
            print("Using simplified Zero-DCE implementation")
            self._use_original = False
            self._build_simplified_model(config)
        
        self.num_iters = model_cfg.get('num_iters', 8)
    
    def _build_simplified_model(self, config: dict):
        """构建简化版 Zero-DCE 模型"""
        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
    
    def _simplified_forward(self, x):
        """简化版前向传播"""
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        
        # 拆分为 8 个曲线参数
        r_list = torch.split(x_r, 3, dim=1)
        
        # 迭代应用曲线
        enhanced = x
        for r in r_list:
            enhanced = enhanced + r * (torch.pow(enhanced, 2) - enhanced)
        
        return enhanced
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        if self._use_original:
            # 原版 Zero-DCE 返回 (enhance_image_1, enhance_image, r)
            result = self.model(x)
            if isinstance(result, tuple):
                # 取最终增强结果（第二个）
                enhanced = result[1]
            else:
                enhanced = result
        else:
            enhanced = self._simplified_forward(x)
        
        return torch.clamp(enhanced, 0.0, 1.0)
    
    def forward_train(self, x: torch.Tensor, gt: torch.Tensor):
        """训练时的前向传播"""
        enhanced = self.forward(x)
        
        # L1 重建损失
        loss_recon = F.l1_loss(enhanced, gt)
        
        # 可选：添加 Zero-DCE 原版损失
        # 包括空间一致性、曝光控制、颜色一致性、光照平滑
        
        return loss_recon, enhanced


# 别名
ZeroDCEPP = ZeroDCEWrapper
