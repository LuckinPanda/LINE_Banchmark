#!/usr/bin/env python3
"""
RetinexNet Training Wrapper for LLIE Benchmark

Original paper: Deep Retinex Decomposition for Low-Light Enhancement
Official: https://github.com/aasharma90/RetinexNet_PyTorch

Adapted for LLIE Benchmark to support:
- Unified data loading from splits/
- Compatible with common training protocol
- Support for different data ratios (Task B)
"""

import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, Any, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'RetinexNet_PyTorch'))


class DecomNet(nn.Module):
    """Decomposition Network: RGB -> R(reflectance) + L(illumination)"""
    def __init__(self, channel=64, kernel_size=3):
        super(DecomNet, self).__init__()
        self.net1_conv0 = nn.Conv2d(4, channel, kernel_size * 3,
                                    padding=4, padding_mode='replicate')
        self.net1_convs = nn.Sequential(
            nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate'),
            nn.ReLU(),
            nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate'),
            nn.ReLU(),
            nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate'),
            nn.ReLU(),
            nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate'),
            nn.ReLU(),
            nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate'),
            nn.ReLU()
        )
        self.net1_recon = nn.Conv2d(channel, 4, kernel_size, padding=1, padding_mode='replicate')

    def forward(self, input_im):
        input_max = torch.max(input_im, dim=1, keepdim=True)[0]
        input_img = torch.cat((input_max, input_im), dim=1)
        feats0 = self.net1_conv0(input_img)
        featss = self.net1_convs(feats0)
        outs = self.net1_recon(featss)
        R = torch.sigmoid(outs[:, 0:3, :, :])
        L = torch.sigmoid(outs[:, 3:4, :, :])
        return R, L


class RelightNet(nn.Module):
    """Relight Network: R + L -> L_adjusted"""
    def __init__(self, channel=64, kernel_size=3):
        super(RelightNet, self).__init__()
        self.relu = nn.ReLU()
        self.net2_conv0_1 = nn.Conv2d(4, channel, kernel_size,
                                      padding=1, padding_mode='replicate')
        self.net2_conv1_1 = nn.Conv2d(channel, channel, kernel_size, stride=2,
                                      padding=1, padding_mode='replicate')
        self.net2_conv1_2 = nn.Conv2d(channel, channel, kernel_size, stride=2,
                                      padding=1, padding_mode='replicate')
        self.net2_conv1_3 = nn.Conv2d(channel, channel, kernel_size, stride=2,
                                      padding=1, padding_mode='replicate')
        self.net2_deconv1_1 = nn.Conv2d(channel*2, channel, kernel_size,
                                        padding=1, padding_mode='replicate')
        self.net2_deconv1_2 = nn.Conv2d(channel*2, channel, kernel_size,
                                        padding=1, padding_mode='replicate')
        self.net2_deconv1_3 = nn.Conv2d(channel*2, channel, kernel_size,
                                        padding=1, padding_mode='replicate')
        self.net2_fusion = nn.Conv2d(channel*3, channel, kernel_size=1,
                                     padding=1, padding_mode='replicate')
        self.net2_output = nn.Conv2d(channel, 1, kernel_size=3, padding=0)

    def forward(self, input_L, input_R):
        input_img = torch.cat((input_R, input_L), dim=1)
        out0 = self.net2_conv0_1(input_img)
        out1 = self.relu(self.net2_conv1_1(out0))
        out2 = self.relu(self.net2_conv1_2(out1))
        out3 = self.relu(self.net2_conv1_3(out2))

        out3_up = F.interpolate(out3, size=(out2.size()[2], out2.size()[3]))
        deconv1 = self.relu(self.net2_deconv1_1(torch.cat((out3_up, out2), dim=1)))
        deconv1_up = F.interpolate(deconv1, size=(out1.size()[2], out1.size()[3]))
        deconv2 = self.relu(self.net2_deconv1_2(torch.cat((deconv1_up, out1), dim=1)))
        deconv2_up = F.interpolate(deconv2, size=(out0.size()[2], out0.size()[3]))
        deconv3 = self.relu(self.net2_deconv1_3(torch.cat((deconv2_up, out0), dim=1)))

        deconv1_rs = F.interpolate(deconv1, size=(input_R.size()[2], input_R.size()[3]))
        deconv2_rs = F.interpolate(deconv2, size=(input_R.size()[2], input_R.size()[3]))
        feats_all = torch.cat((deconv1_rs, deconv2_rs, deconv3), dim=1)
        feats_fus = self.net2_fusion(feats_all)
        output = self.net2_output(feats_fus)
        return output


class RetinexNetWrapper(nn.Module):
    """RetinexNet wrapper for LLIE Benchmark training"""
    def __init__(self, config: Dict[str, Any]):
        super(RetinexNetWrapper, self).__init__()
        self.config = config
        self.train_cfg = config.get('train', {})
        
        # Initialize networks
        self.DecomNet = DecomNet()
        self.RelightNet = RelightNet()
        
        # Loss weights (from original paper)
        self.decom_loss_weight = 1.0
        self.relight_loss_weight = 1.0
        
        # Track training phase
        self.current_phase = 'decom'  # Will be set during training

    def forward(self, low_img: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for inference/evaluation
        
        Args:
            low_img: [B, 3, H, W] low-light image
            
        Returns:
            enhanced: [B, 3, H, W] enhanced image
        """
        # Phase 1: Decompose
        R, L = self.DecomNet(low_img)
        
        # Phase 2: Relight
        L_adjusted = self.RelightNet(L, R)
        L_adjusted = torch.sigmoid(L_adjusted)
        
        # Reconstruct
        enhanced = R * L_adjusted
        
        return enhanced

    def decompose(self, low_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get decomposition: reflectance and illumination"""
        R, L = self.DecomNet(low_img)
        return R, L

    def compute_decom_loss(self, low_img: torch.Tensor, high_img: torch.Tensor,
                          R_low: torch.Tensor, L_low: torch.Tensor,
                          R_high: torch.Tensor, L_high: torch.Tensor) -> torch.Tensor:
        """
        Decomposition phase loss
        
        Loss includes:
        - Reconstruction: ||R*L - I||
        - Smoothness: variation of L
        - Consistency: R_low ≈ R_high (reflectance consistency)
        """
        # Reconstruction loss
        recon_low = R_low * L_low
        recon_high = R_high * L_high
        
        loss_recon_low = torch.mean(torch.abs(recon_low - low_img))
        loss_recon_high = torch.mean(torch.abs(recon_high - high_img))
        loss_recon = loss_recon_low + loss_recon_high
        
        # Illumination smoothness loss
        L_low_pool = torch.nn.functional.avg_pool2d(L_low, kernel_size=4, stride=4)
        loss_smooth_low = torch.mean(torch.abs(torch.nn.functional.max_pool2d(
            torch.nn.functional.max_pool2d(L_low, kernel_size=4, stride=4) - 
            torch.nn.functional.avg_pool2d(L_low, kernel_size=4, stride=4),
            kernel_size=4, stride=4)))
        loss_smooth = loss_smooth_low
        
        # Reflectance consistency loss (key constraint)
        loss_consistent = torch.mean(torch.abs(R_low - R_high))
        
        loss = loss_recon + 0.5 * loss_smooth + 0.5 * loss_consistent
        return loss

    def compute_relight_loss(self, low_img: torch.Tensor, high_img: torch.Tensor,
                            R_low: torch.Tensor, L_low: torch.Tensor,
                            L_adjusted: torch.Tensor) -> torch.Tensor:
        """
        Relight phase loss
        
        Goal: L_adjusted * R_low → high_img quality
        """
        # Relight result
        relit = R_low * torch.sigmoid(L_adjusted)
        
        # Reconstruction loss
        loss_recon = torch.mean(torch.abs(relit - high_img))
        
        # Illumination smoothness
        L_adjusted_sigmoid = torch.sigmoid(L_adjusted)
        loss_smooth = torch.mean(torch.abs(torch.nn.functional.max_pool2d(
            L_adjusted_sigmoid, kernel_size=4, stride=4) - 
            torch.nn.functional.avg_pool2d(L_adjusted_sigmoid, kernel_size=4, stride=4)))
        
        loss = loss_recon + 0.5 * loss_smooth
        return loss

    def forward_train_decom(self, low_img: torch.Tensor, high_img: torch.Tensor) -> torch.Tensor:
        """Training step for decomposition phase"""
        R_low, L_low = self.DecomNet(low_img)
        R_high, L_high = self.DecomNet(high_img)
        
        loss = self.compute_decom_loss(low_img, high_img, R_low, L_low, R_high, L_high)
        return loss, None

    def forward_train_relight(self, low_img: torch.Tensor, high_img: torch.Tensor) -> torch.Tensor:
        """Training step for relight phase"""
        # Freeze DecomNet, train RelightNet
        with torch.no_grad():
            R_low, L_low = self.DecomNet(low_img)
        
        L_adjusted = self.RelightNet(L_low, R_low)
        
        loss = self.compute_relight_loss(low_img, high_img, R_low, L_low, L_adjusted)
        return loss, None

    def get_decom_parameters(self):
        """Get DecomNet parameters for optimization"""
        return self.DecomNet.parameters()

    def get_relight_parameters(self):
        """Get RelightNet parameters for optimization"""
        return self.RelightNet.parameters()
