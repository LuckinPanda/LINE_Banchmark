#!/usr/bin/env python3
"""
Ours (RetinexAdaReNet) Model Wrapper for Unified Training
Uses pretrained IlluminationNet (frozen) + trainable AdaReNet
"""

import sys
from pathlib import Path
import importlib.util
import torch
import torch.nn as nn

# 绝对路径
RETINEX_PATH = Path("/home/yannayanna/projects/retinex_adarenet")

def _load_module(name, file_path):
    """从文件路径加载模块，避免命名冲突"""
    spec = importlib.util.spec_from_file_location(name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OursWrapper(nn.Module):
    """
    Wrapper for RetinexAdaReNet that:
    1. Uses pretrained IlluminationNet (frozen)
    2. Trains only AdaReNet
    3. Provides simple forward(low_img) -> enhanced interface
    """
    
    def __init__(self, config: dict = None):
        super().__init__()
        config = config or {}
        
        # Load models using direct file import to avoid namespace conflicts
        try:
            adarenet_mod = _load_module("adarenet", RETINEX_PATH / "src/models/adarenet.py")
            illum_mod = _load_module("illumination", RETINEX_PATH / "src/models/illumination.py")
            
            AdaReNet = adarenet_mod.AdaReNet
            IlluminationNet = illum_mod.IlluminationNet
            
            # Model config
            model_cfg = config.get('model', {})
            base_channels = model_cfg.get('base_channels', 32)
            
            # Retinex constants (matching infer.py defaults)
            self.omega = model_cfg.get('omega', 15.0)
            self.tau = model_cfg.get('tau', 0.1)
            self.eps = model_cfg.get('eps', 1e-6)
            self.pref_max = model_cfg.get('pref_max', 5.0)
            
            # Create illumination net
            self.illumination = IlluminationNet()
            
            # Load pretrained illumination weights (frozen)
            illum_ckpt = RETINEX_PATH / "checkpoints" / "illum_ckpt.pth"
            if illum_ckpt.exists():
                self.illumination.load_state_dict(torch.load(illum_ckpt, map_location='cpu', weights_only=True))
                print(f"Loaded pretrained IlluminationNet from {illum_ckpt}")
            else:
                print("Warning: No pretrained IlluminationNet found, using random init")
            
            # Freeze illumination net
            for param in self.illumination.parameters():
                param.requires_grad = False
            self.illumination.eval()
            
            # Create trainable AdaReNet
            self.adarenet = AdaReNet(base_channels=base_channels)
            print(f"Created AdaReNet (base_channels={base_channels}, params={sum(p.numel() for p in self.adarenet.parameters())})")
            
            self._use_retinex = True
            
        except ImportError as e:
            print(f"Warning: Could not import Retinex models: {e}")
            print("Using simplified fallback")
            self._use_retinex = False
            self._build_fallback(config)
    
    def _build_fallback(self, config: dict):
        """Fallback simple UNet-like model"""
        ch = 32
        self.encoder = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch*2, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(ch*2, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 3, 3, padding=1),
        )
    
    def compute_illumination(self, x: torch.Tensor):
        """Compute illumination map"""
        with torch.no_grad():
            l_t = self.illumination(x)  # [B, 1, H, W]
        # Gamma correction: L_e = L_T^(1/omega)
        l_e = torch.clamp(l_t.pow(1.0 / self.omega), 0.0, 1.0)
        return l_t, l_e
    
    def compute_pref(self, x: torch.Tensor, l_t: torch.Tensor):
        """Compute pre-enhanced reflectance"""
        l_tilde = torch.clamp(l_t, min=self.tau)
        p_ref = x / (l_tilde + self.eps)
        p_ref = torch.clamp(p_ref, 0.0, self.pref_max)
        return p_ref
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: low_img -> enhanced_img
        
        Args:
            x: [B, 3, H, W] low-light input
        Returns:
            [B, 3, H, W] enhanced output
        """
        if not self._use_retinex:
            feat = self.encoder(x)
            return torch.sigmoid(self.decoder(feat) + x)
        
        # Retinex decomposition
        l_t, l_e = self.compute_illumination(x)
        p_ref = self.compute_pref(x, l_t)
        
        # AdaReNet denoising
        adain = torch.cat([p_ref, l_e], dim=1)  # [B, 4, H, W]
        delta = self.adarenet(adain)
        
        # Reconstruct
        r_e = torch.clamp(p_ref - delta, 0.0)
        i_hat = torch.clamp(r_e * l_e, 0.0, 1.0)
        
        return i_hat
    
    def forward_train(self, low_img: torch.Tensor, gt_img: torch.Tensor):
        """
        Training forward with custom loss computation
        Returns loss and output for logging
        """
        output = self.forward(low_img)
        
        # L1 loss
        loss = nn.L1Loss()(output, gt_img)
        
        return loss, output
    
    def train(self, mode: bool = True):
        """Override train to keep illumination in eval mode"""
        super().train(mode)
        if self._use_retinex:
            self.illumination.eval()
        return self
