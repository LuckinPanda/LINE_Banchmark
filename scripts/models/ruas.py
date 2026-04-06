#!/usr/bin/env python3
"""
RUAS Model Wrapper for Unified Training
Wrapper around RUAS (https://github.com/vis-opt-group/RUAS) for unified benchmark
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

# 添加 RUAS 路径
RUAS_PATH = Path(__file__).parent.parent.parent.parent / "RUAS"
if RUAS_PATH.exists():
    sys.path.insert(0, str(RUAS_PATH))


class RUASWrapper(nn.Module):
    """
    RUAS: Retinex-inspired Unrolling with Architecture Search
    
    原版 RUAS 使用无监督损失函数，这里提供监督训练的 wrapper
    """
    
    def __init__(self, config: dict = None):
        super().__init__()
        
        config = config or {}
        
        # 尝试导入原版 RUAS 模型
        try:
            from model_enhance.model import Network as RUASNetwork
            self.model = RUASNetwork()
            self._use_original = True
            print("Loaded original RUAS model")
        except ImportError as e:
            print(f"Warning: Could not import RUAS model: {e}")
            print("Using simplified RUAS implementation")
            self._use_original = False
            self._build_simplified_model(config)
    
    def _build_simplified_model(self, config: dict):
        """构建简化版 RUAS 模型"""
        model_cfg = config.get('model', {})
        channel = model_cfg.get('channel', 32)
        iem_nums = model_cfg.get('iem_nums', 3)
        
        # 简化的 Retinex-based 增强网络
        self.enhance_net = nn.Sequential(
            nn.Conv2d(3, channel, 3, padding=1),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Conv2d(channel, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
        # 去噪网络
        self.denoise_net = nn.Sequential(
            nn.Conv2d(3, channel, 3, padding=1),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.LeakyReLU(0.05, inplace=True),
            nn.Conv2d(channel, 3, 3, padding=1),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 低光照输入图像 [B, 3, H, W]，范围 [0, 1]
            
        Returns:
            增强后的图像 [B, 3, H, W]
        """
        if self._use_original:
            u_list, t_list, noise_label = self.model(x)
            # RUAS 输出列表，取最后一个结果
            enhanced = u_list[-1]
        else:
            # 简化版：估计光照图后做除法
            illumination = self.enhance_net(x)
            illumination = torch.clamp(illumination, 0.0001, 1.0)
            reflectance = x / illumination
            # 去噪
            noise = self.denoise_net(reflectance)
            enhanced = reflectance - noise
        
        return torch.clamp(enhanced, 0.0, 1.0)
    
    def forward_train(self, x: torch.Tensor, gt: torch.Tensor):
        """
        训练时的前向传播
        
        Args:
            x: 低光照输入图像
            gt: Ground truth 正常光照图像
            
        Returns:
            loss: 训练损失
            output: 增强后的图像
        """
        if self._use_original:
            u_list, t_list, noise_label = self.model(x)
            enhanced = u_list[-1]
            
            # 计算监督损失 + 原版 RUAS 的辅助损失
            loss_recon = nn.L1Loss()(enhanced, gt)
            
            # 光照平滑损失
            loss_illum_smooth = 0.0
            for t in t_list:
                loss_illum_smooth += self._tv_loss(t)
            loss_illum_smooth /= len(t_list)
            
            # 总损失
            loss = loss_recon + 0.1 * loss_illum_smooth
        else:
            illumination = self.enhance_net(x)
            illumination = torch.clamp(illumination, 0.0001, 1.0)
            reflectance = x / illumination
            noise = self.denoise_net(reflectance)
            enhanced = torch.clamp(reflectance - noise, 0.0, 1.0)
            
            # 监督损失 + 光照平滑
            loss_recon = nn.L1Loss()(enhanced, gt)
            loss_illum_smooth = self._tv_loss(illumination)
        
            loss = loss_recon + 0.1 * loss_illum_smooth
        
        return loss, enhanced
    
    def _tv_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Total Variation Loss for smoothness"""
        batch_size = x.size(0)
        h_tv = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
        w_tv = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
        return (h_tv + w_tv) / 2


# 为了兼容，也提供 ReLLIE 别名（使用 RUAS 作为 RL-based baseline 替代）
class ReLLIE(RUASWrapper):
    """ReLLIE alias - using RUAS as RL-based baseline substitute"""
    pass
