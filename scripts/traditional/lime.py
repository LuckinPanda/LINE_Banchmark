#!/usr/bin/env python3
"""
LIME: Low-light Image Enhancement via Illumination Map Estimation
Traditional method - no training required

Reference: Xiaojie Guo, Yu Li, Haibin Ling. "LIME: Low-light Image Enhancement 
via Illumination Map Estimation" TIP 2017
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve


def lime_enhance(img: np.ndarray, gamma: float = 0.7, 
                 lambda_: float = 0.15, sigma: float = 2.0) -> np.ndarray:
    """
    LIME enhancement algorithm.
    
    Args:
        img: Input RGB image [H, W, 3] in range [0, 1]
        gamma: Gamma correction parameter (lower = brighter)
        lambda_: Weight for the smoothness term
        sigma: Standard deviation for Gaussian weight
    
    Returns:
        Enhanced RGB image [H, W, 3] in range [0, 1]
    """
    # Step 1: Initial illumination estimation (max of RGB)
    L_init = np.max(img, axis=2)
    
    # Step 2: Refine illumination map using weighted least squares
    L_refined = refine_illumination(L_init, lambda_, sigma)
    
    # Step 3: Gamma correction on illumination
    L_gamma = np.power(L_refined, gamma)
    
    # Step 4: Recover enhanced image
    L_gamma = np.clip(L_gamma, 0.01, 1.0)  # Avoid division by zero
    enhanced = img / L_gamma[:, :, np.newaxis]
    enhanced = np.clip(enhanced, 0, 1)
    
    return enhanced.astype(np.float32)


def refine_illumination(L: np.ndarray, lambda_: float = 0.15, 
                        sigma: float = 2.0) -> np.ndarray:
    """
    Refine illumination map using structure-aware smoothing.
    
    Uses a simplified weighted least squares approach for efficiency.
    """
    h, w = L.shape
    
    # Use Gaussian smoothing as approximation for simplicity
    # (Full WLS solver is computationally expensive)
    L_smooth = gaussian_filter(L, sigma=sigma)
    
    # Combine original and smoothed based on gradient
    grad_x = np.abs(np.diff(L, axis=1, append=L[:, -1:]))
    grad_y = np.abs(np.diff(L, axis=0, append=L[-1:, :]))
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # Edge-aware blending weight
    weight = np.exp(-lambda_ * grad_mag / (grad_mag.mean() + 1e-6))
    
    L_refined = weight * L + (1 - weight) * L_smooth
    L_refined = np.clip(L_refined, 0.01, 1.0)
    
    return L_refined.astype(np.float32)


def lime_enhance_fast(img: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """
    Fast LIME approximation for batch processing.
    
    Uses simplified illumination estimation without WLS refinement.
    """
    # Initial illumination (max RGB)
    L_init = np.max(img, axis=2)
    
    # Simple Gaussian smoothing
    L_smooth = gaussian_filter(L_init, sigma=3.0)
    L_smooth = np.clip(L_smooth, 0.01, 1.0)
    
    # Gamma correction
    L_gamma = np.power(L_smooth, gamma)
    L_gamma = np.clip(L_gamma, 0.01, 1.0)
    
    # Recover enhanced image
    enhanced = img / L_gamma[:, :, np.newaxis]
    enhanced = np.clip(enhanced, 0, 1)
    
    return enhanced.astype(np.float32)


def process_image(input_path: str, output_path: str, 
                  gamma: float = 0.7, use_fast: bool = True):
    """Process a single image with LIME."""
    # Read image
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    
    # Enhance
    if use_fast:
        enhanced = lime_enhance_fast(img, gamma)
    else:
        enhanced = lime_enhance(img, gamma)
    
    # Save
    enhanced = (enhanced * 255).astype(np.uint8)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, enhanced)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from tqdm import tqdm
    
    parser = argparse.ArgumentParser(description='LIME enhancement')
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--gamma', type=float, default=0.7)
    parser.add_argument('--fast', action='store_true', default=True)
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    img_exts = ['.png', '.jpg', '.jpeg', '.bmp']
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in img_exts]
    
    print(f"Processing {len(images)} images with LIME...")
    for img_path in tqdm(images):
        output_path = output_dir / f"{img_path.stem}.png"
        try:
            process_image(str(img_path), str(output_path), 
                         gamma=args.gamma, use_fast=args.fast)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"Results saved to {output_dir}")
