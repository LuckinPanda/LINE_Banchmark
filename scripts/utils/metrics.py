#!/usr/bin/env python3
"""
评测指标计算工具
支持 PSNR, SSIM, LPIPS, NIQE
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Union, Optional

# 尝试导入可选依赖
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    from skimage.metrics import structural_similarity as sk_ssim
    from skimage.metrics import peak_signal_noise_ratio as sk_psnr
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False


def to_numpy(tensor: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """转换为 numpy 数组"""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor


def compute_psnr(pred: torch.Tensor, gt: torch.Tensor, 
                 max_val: float = 1.0) -> float:
    """计算 PSNR"""
    mse = F.mse_loss(pred, gt)
    if mse == 0:
        return float('inf')
    psnr = 10 * torch.log10(max_val ** 2 / mse)
    return psnr.item()


def compute_ssim(pred: torch.Tensor, gt: torch.Tensor,
                 window_size: int = 11, reduction: str = 'mean') -> float:
    """计算 SSIM (PyTorch 实现)"""
    pred = pred.float()
    gt = gt.float()
    
    # 如果有 skimage，使用它（更准确）
    if SKIMAGE_AVAILABLE and pred.dim() == 4 and pred.shape[0] == 1:
        pred_np = to_numpy(pred.squeeze(0).permute(1, 2, 0))
        gt_np = to_numpy(gt.squeeze(0).permute(1, 2, 0))
        return sk_ssim(pred_np, gt_np, multichannel=True, data_range=1.0, channel_axis=2)
    
    # PyTorch 实现
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    # 创建高斯窗口
    def gaussian_window(size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        return g.view(1, -1) * g.view(-1, 1)
    
    window = gaussian_window(window_size, 1.5).unsqueeze(0).unsqueeze(0)
    window = window.expand(pred.shape[1], 1, window_size, window_size)
    window = window.to(pred.device, dtype=pred.dtype)
    
    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=pred.shape[1])
    mu2 = F.conv2d(gt, window, padding=window_size // 2, groups=pred.shape[1])
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12 = mu1 * mu2
    
    sigma1_sq = F.conv2d(pred ** 2, window, padding=window_size // 2, groups=pred.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(gt ** 2, window, padding=window_size // 2, groups=pred.shape[1]) - mu2_sq
    sigma12 = F.conv2d(pred * gt, window, padding=window_size // 2, groups=pred.shape[1]) - mu12
    
    ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    if reduction == 'mean':
        return ssim_map.mean().item()
    elif reduction == 'none':
        return ssim_map
    else:
        return ssim_map.mean().item()


class LPIPSMetric:
    """LPIPS 感知距离计算器"""
    
    def __init__(self, net: str = 'alex', device: str = 'cuda'):
        self.device = device
        if LPIPS_AVAILABLE:
            self.model = lpips.LPIPS(net=net).to(device)
            self.model.eval()
        else:
            self.model = None
    
    def compute(self, pred: torch.Tensor, gt: torch.Tensor) -> float:
        """计算 LPIPS"""
        if self.model is None:
            return 0.0
        
        # LPIPS 需要 [-1, 1] 范围
        pred = pred * 2 - 1
        gt = gt * 2 - 1
        
        with torch.no_grad():
            lpips_val = self.model(pred.to(self.device), gt.to(self.device))
        
        return lpips_val.mean().item()


def compute_niqe(img: Union[torch.Tensor, np.ndarray]) -> float:
    """
    计算 NIQE（无参考图像质量）
    需要 pyiqa 库或自定义实现
    """
    try:
        import pyiqa
        niqe_metric = pyiqa.create_metric('niqe')
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
        return niqe_metric(img).item()
    except ImportError:
        return 0.0


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor, 
                   lpips_model: Optional[LPIPSMetric] = None,
                   compute_niqe_flag: bool = False) -> Dict[str, float]:
    """
    计算所有指标
    
    Args:
        pred: 预测图像 [B, C, H, W] 或 [C, H, W]
        gt: GT 图像，同上
        lpips_model: LPIPS 计算器实例
        compute_niqe_flag: 是否计算 NIQE
    
    Returns:
        包含 psnr, ssim, lpips, niqe 的字典
    """
    # 确保是 4D tensor
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
    if gt.dim() == 3:
        gt = gt.unsqueeze(0)
    
    # 确保在 [0, 1] 范围
    pred = torch.clamp(pred, 0, 1)
    gt = torch.clamp(gt, 0, 1)
    
    metrics = {}
    
    # PSNR
    metrics['psnr'] = compute_psnr(pred, gt)
    
    # SSIM
    metrics['ssim'] = compute_ssim(pred, gt)
    
    # LPIPS
    if lpips_model is not None:
        metrics['lpips'] = lpips_model.compute(pred, gt)
    else:
        metrics['lpips'] = 0.0
    
    # NIQE
    if compute_niqe_flag:
        metrics['niqe'] = compute_niqe(pred)
    else:
        metrics['niqe'] = 0.0
    
    return metrics


class MetricsAccumulator:
    """指标累积器"""
    
    def __init__(self, use_lpips: bool = True, use_niqe: bool = False, device: str = 'cuda'):
        self.lpips_model = LPIPSMetric(device=device) if use_lpips else None
        self.use_niqe = use_niqe
        
        self.reset()
    
    def reset(self):
        """重置累积器"""
        self.psnr_list = []
        self.ssim_list = []
        self.lpips_list = []
        self.niqe_list = []
    
    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        """更新指标"""
        metrics = compute_metrics(pred, gt, self.lpips_model, self.use_niqe)
        self.psnr_list.append(metrics['psnr'])
        self.ssim_list.append(metrics['ssim'])
        self.lpips_list.append(metrics['lpips'])
        self.niqe_list.append(metrics['niqe'])
    
    def compute(self) -> Dict[str, float]:
        """计算平均指标"""
        return {
            'psnr': np.mean(self.psnr_list) if self.psnr_list else 0.0,
            'ssim': np.mean(self.ssim_list) if self.ssim_list else 0.0,
            'lpips': np.mean(self.lpips_list) if self.lpips_list else 0.0,
            'niqe': np.mean(self.niqe_list) if self.niqe_list else 0.0,
        }
    
    def __len__(self):
        return len(self.psnr_list)


def compute_lpips(pred, gt, device: str = 'cpu') -> float:
    """独立 LPIPS 计算（接受 numpy HWC 或 tensor）"""
    model = LPIPSMetric(device=device)
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0).float()
    if isinstance(gt, np.ndarray):
        gt = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0).float()
    return model.compute(pred, gt)


def compute_mae(pred, gt) -> float:
    """计算 MAE（接受 numpy HWC float32 或 tensor）"""
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.cpu().numpy()
    return float(np.mean(np.abs(pred.astype(np.float32) - gt.astype(np.float32))))
