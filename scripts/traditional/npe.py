#!/usr/bin/env python3
"""
NPE: Naturalness Preserved Enhancement Algorithm
Traditional method - no training required

Reference: Shuhang Wang, Jin Zheng, Hai-Miao Hu, Bo Li. 
"Naturalness Preserved Enhancement Algorithm for Non-Uniform Illumination Images"
TIP 2013
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter


def npe_enhance(img: np.ndarray, sigma_list: list = [15, 80, 250],
                bright_threshold: float = 0.5) -> np.ndarray:
    """
    NPE (Naturalness Preserved Enhancement) algorithm.
    
    Uses multi-scale Retinex with naturalness preservation.
    
    Args:
        img: Input RGB image [H, W, 3] in range [0, 1]
        sigma_list: List of Gaussian sigma values for multi-scale
        bright_threshold: Threshold for bright region detection
    
    Returns:
        Enhanced RGB image [H, W, 3] in range [0, 1]
    """
    # Convert to log domain
    img_log = np.log1p(img * 255) / np.log(256)
    
    # Multi-scale Retinex
    retinex = np.zeros_like(img_log)
    for sigma in sigma_list:
        gauss = gaussian_filter(img_log, sigma=[sigma, sigma, 0])
        retinex += img_log - gauss
    retinex /= len(sigma_list)
    
    # Normalize retinex output
    for c in range(3):
        channel = retinex[:, :, c]
        min_val, max_val = channel.min(), channel.max()
        if max_val - min_val > 1e-6:
            retinex[:, :, c] = (channel - min_val) / (max_val - min_val)
    
    # Naturalness preservation
    # Blend with original in bright regions to avoid over-enhancement
    luminance = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    bright_mask = luminance > bright_threshold
    bright_mask = bright_mask[:, :, np.newaxis]
    
    # Adaptive blending
    blend_weight = np.clip(luminance / bright_threshold, 0, 1)[:, :, np.newaxis]
    enhanced = retinex * (1 - blend_weight * 0.5) + img * blend_weight * 0.5
    
    enhanced = np.clip(enhanced, 0, 1)
    return enhanced.astype(np.float32)


def npe_enhance_simple(img: np.ndarray, sigma: float = 100, 
                       gain: float = 1.5) -> np.ndarray:
    """
    Simplified NPE for faster processing.
    
    Uses single-scale Retinex with adaptive gain.
    """
    # Illumination estimation via Gaussian blur
    illumination = gaussian_filter(img, sigma=[sigma, sigma, 0])
    illumination = np.clip(illumination, 0.01, 1.0)
    
    # Reflectance
    reflectance = img / illumination
    
    # Adjust illumination
    mean_illum = illumination.mean()
    target_illum = 0.5  # Target mean illumination
    adjustment = target_illum / (mean_illum + 1e-6)
    adjustment = np.clip(adjustment, 1.0, gain)
    
    illum_enhanced = illumination * adjustment
    illum_enhanced = np.clip(illum_enhanced, 0, 1)
    
    # Reconstruct
    enhanced = reflectance * illum_enhanced
    enhanced = np.clip(enhanced, 0, 1)
    
    return enhanced.astype(np.float32)


def msrcr(img: np.ndarray, sigma_list: list = [15, 80, 250],
          color_gain: float = 5.0) -> np.ndarray:
    """
    Multi-Scale Retinex with Color Restoration (MSRCR).
    
    Another popular traditional method similar to NPE.
    """
    # Multi-scale Retinex in log domain
    img_safe = np.clip(img, 1e-6, 1.0)
    img_log = np.log(img_safe)
    
    retinex = np.zeros_like(img_log)
    for sigma in sigma_list:
        blur = gaussian_filter(img_safe, sigma=[sigma, sigma, 0])
        blur = np.clip(blur, 1e-6, 1.0)
        retinex += img_log - np.log(blur)
    retinex /= len(sigma_list)
    
    # Color restoration factor
    img_sum = img_safe.sum(axis=2, keepdims=True) + 1e-6
    color_factor = np.log(color_gain * img_safe / img_sum + 1)
    retinex = retinex * color_factor
    
    # Normalize to [0, 1]
    for c in range(3):
        channel = retinex[:, :, c]
        p_low, p_high = np.percentile(channel, [1, 99])
        if p_high - p_low > 1e-6:
            retinex[:, :, c] = np.clip((channel - p_low) / (p_high - p_low), 0, 1)
    
    return retinex.astype(np.float32)


def process_image(input_path: str, output_path: str, 
                  method: str = 'npe_simple'):
    """Process a single image with NPE."""
    # Read image
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    
    # Enhance
    if method == 'npe':
        enhanced = npe_enhance(img)
    elif method == 'npe_simple':
        enhanced = npe_enhance_simple(img)
    elif method == 'msrcr':
        enhanced = msrcr(img)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Save
    enhanced = (enhanced * 255).astype(np.uint8)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, enhanced)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from tqdm import tqdm
    
    parser = argparse.ArgumentParser(description='NPE enhancement')
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--method', type=str, default='npe_simple',
                       choices=['npe', 'npe_simple', 'msrcr'])
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    img_exts = ['.png', '.jpg', '.jpeg', '.bmp']
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in img_exts]
    
    print(f"Processing {len(images)} images with NPE ({args.method})...")
    for img_path in tqdm(images):
        output_path = output_dir / f"{img_path.stem}.png"
        try:
            process_image(str(img_path), str(output_path), method=args.method)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"Results saved to {output_dir}")
