#!/usr/bin/env python3
"""
Classic Retinex Enhancement Methods for Low-Light Image Enhancement
Traditional method - no training required

Includes:
- SSR (Single-Scale Retinex)
- MSR (Multi-Scale Retinex)
- MSRCR (Multi-Scale Retinex with Color Restoration)
- Retinex_LLE (Retinex for Low-Light Enhancement - recommended)

Reference: 
- E. Land, "The Retinex Theory of Color Vision", Scientific American, 1977
- D. Jobson et al., "A Multiscale Retinex for Bridging the Gap Between 
  Color Images and the Human Observation of Scenes", TIP 1997
"""

import numpy as np
import cv2


def estimate_illumination(img: np.ndarray, sigma: float = 80) -> np.ndarray:
    """Estimate illumination using Gaussian blur."""
    illum = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.maximum(illum, 1.0)


def single_scale_retinex(img: np.ndarray, sigma: float = 80) -> np.ndarray:
    """
    Single-Scale Retinex (SSR) - returns log-domain reflectance
    
    R(x,y) = log(I(x,y)) - log(G(x,y) * I(x,y))
    """
    img_safe = np.maximum(img, 1.0)
    blur = estimate_illumination(img_safe, sigma)
    retinex = np.log10(img_safe) - np.log10(blur)
    return retinex


def multi_scale_retinex(img: np.ndarray, 
                        sigma_list: list = [15, 80, 200]) -> np.ndarray:
    """
    Multi-Scale Retinex (MSR) - returns log-domain reflectance
    """
    retinex = np.zeros_like(img, dtype=np.float64)
    for sigma in sigma_list:
        retinex += single_scale_retinex(img, sigma)
    return retinex / len(sigma_list)


def simplest_color_balance(img: np.ndarray, 
                           low_clip: float = 0.01, 
                           high_clip: float = 0.99) -> np.ndarray:
    """Simplest Color Balance - linear stretch with percentile clipping."""
    result = np.zeros_like(img)
    for c in range(img.shape[2]):
        channel = img[:, :, c]
        low_val = np.percentile(channel, low_clip * 100)
        high_val = np.percentile(channel, high_clip * 100)
        if high_val - low_val > 1e-6:
            result[:, :, c] = np.clip((channel - low_val) / (high_val - low_val), 0, 1)
        else:
            result[:, :, c] = 0.5
    return result


def retinex_lle(img: np.ndarray, 
               sigma: float = 50,
               gamma: float = 0.4,
               target_mean: float = 0.42) -> np.ndarray:
    """
    Retinex for Low-Light Enhancement (Retinex_LLE)
    
    This version is specifically designed for LLIE benchmarks:
    1. Estimate illumination via Gaussian blur
    2. Compute reflectance = image / illumination
    3. Reconstruct with enhanced illumination
    4. Adjust brightness to match typical normal-light images
    
    Args:
        img: Input RGB image [H, W, 3] in range [0, 255]
        sigma: Gaussian blur sigma for illumination estimation
        gamma: Gamma for illumination enhancement (<1 brightens)
        target_mean: Target mean brightness (0.42 ≈ 107/255)
    
    Returns:
        Enhanced RGB image [H, W, 3] in range [0, 1]
    """
    img = img.astype(np.float64)
    
    # Convert to [0, 1]
    img_norm = img / 255.0
    img_norm = np.maximum(img_norm, 1e-4)
    
    # Estimate illumination for each channel
    illum = np.zeros_like(img_norm)
    for c in range(3):
        illum[:, :, c] = cv2.GaussianBlur(img_norm[:, :, c], (0, 0), sigma)
    illum = np.maximum(illum, 1e-4)
    
    # Compute reflectance
    reflectance = img_norm / illum
    reflectance = np.clip(reflectance, 0, 1)
    
    # Enhanced illumination (gamma correction on illumination)
    # gamma < 1 brightens dark regions more
    illum_enhanced = np.power(illum, gamma)
    
    # Reconstruct
    result = reflectance * illum_enhanced
    
    # Adjust overall brightness to match target
    current_mean = np.mean(result)
    if current_mean > 1e-4:
        scale = target_mean / current_mean
        result = result * scale
    
    result = np.clip(result, 0, 1)
    return result.astype(np.float32)


def msrcr(img: np.ndarray, 
          sigma_list: list = [15, 80, 200],
          G: float = 5.0,
          b: float = 25.0,
          alpha: float = 125.0,
          beta: float = 46.0) -> np.ndarray:
    """
    Multi-Scale Retinex with Color Restoration (MSRCR)
    Standard implementation - may produce gray-ish results.
    """
    img = img.astype(np.float64)
    
    # MSR
    msr = multi_scale_retinex(img, sigma_list)
    
    # Color Restoration
    img_sum = np.sum(img, axis=2, keepdims=True) + 1.0
    crf = beta * (np.log10(alpha * img + 1.0) - np.log10(img_sum))
    
    # Combine
    msrcr_out = G * (msr * crf + b)
    
    # Normalize
    result = simplest_color_balance(msrcr_out)
    return result.astype(np.float32)


def msr_standard(img: np.ndarray, sigma_list: list = [15, 80, 200]) -> np.ndarray:
    """Standard MSR with gain-offset mapping."""
    img = img.astype(np.float64)
    msr = multi_scale_retinex(img, sigma_list)
    msr_out = 192.0 * msr - 30.0
    result = simplest_color_balance(msr_out)
    return result.astype(np.float32)


def msrcp(img: np.ndarray, 
          sigma_list: list = [15, 80, 200],
          low_clip: float = 0.01,
          high_clip: float = 0.99) -> np.ndarray:
    """
    Multi-Scale Retinex with Color Preservation (MSRCP)
    
    Preserves original color ratios while enhancing intensity.
    Works on intensity channel only, then restores color.
    """
    img = img.astype(np.float64)
    
    # Compute intensity
    intensity = np.mean(img, axis=2, keepdims=True)
    intensity = np.maximum(intensity, 1.0)
    
    # MSR on intensity
    retinex_int = np.zeros_like(intensity)
    for sigma in sigma_list:
        blur = cv2.GaussianBlur(intensity, (0, 0), sigma)
        blur = np.maximum(blur, 1.0)
        retinex_int += np.log10(intensity) - np.log10(blur)
    retinex_int = retinex_int / len(sigma_list)
    
    # Gain-offset and normalize
    retinex_int = 192.0 * retinex_int - 30.0
    
    # Normalize intensity
    low_val = np.percentile(retinex_int, low_clip * 100)
    high_val = np.percentile(retinex_int, high_clip * 100)
    if high_val - low_val > 1e-6:
        retinex_int = (retinex_int - low_val) / (high_val - low_val)
    else:
        retinex_int = 0.5
    retinex_int = np.clip(retinex_int, 0, 1)
    
    # Color restoration
    Int_orig = np.maximum(intensity / 255.0, 1e-6)
    result = img / 255.0 * (retinex_int / Int_orig)
    result = np.clip(result, 0, 1)
    
    return result.astype(np.float32)


def retinex_enhance(img_255: np.ndarray, method: str = 'retinex',
                    sigma_list: list = [15, 80, 200]) -> np.ndarray:
    """
    Unified Retinex enhancement interface.
    
    Args:
        img_255: Input RGB image [H, W, 3] in range [0, 255]
        method: 'retinex' (recommended) | 'ssr' | 'msr' | 'msrcr'
        sigma_list: Gaussian sigma values
    
    Returns:
        Enhanced RGB image [H, W, 3] in range [0, 1]
    """
    if method == 'retinex':
        # Recommended for LLIE benchmarks
        return retinex_lle(img_255, sigma=50, gamma=0.4, target_mean=0.42)
    elif method == 'ssr':
        img = img_255.astype(np.float64)
        ssr = single_scale_retinex(img, sigma=sigma_list[0] if sigma_list else 80)
        ssr = 192.0 * ssr - 30.0
        return simplest_color_balance(ssr)
    elif method == 'msr':
        return msr_standard(img_255, sigma_list)
    elif method == 'msrcr':
        return msrcr(img_255, sigma_list)
    elif method == 'msrcp':
        return msrcp(img_255, sigma_list)
    else:
        raise ValueError(f"Unknown method: {method}")


def process_image(input_path: str, output_path: str, 
                  method: str = 'retinex'):
    """Process a single image with Retinex."""
    # Read image
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Cannot read image: {input_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float64)  # Keep in [0, 255] range
    
    # Enhance
    enhanced = retinex_enhance(img, method=method)
    
    # Save
    enhanced = (enhanced * 255).astype(np.uint8)
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, enhanced)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from tqdm import tqdm
    
    parser = argparse.ArgumentParser(description='Classic Retinex enhancement')
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--method', type=str, default='retinex',
                       choices=['retinex', 'ssr', 'msr', 'msrcr', 'msrcp'])
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    img_exts = ['.png', '.jpg', '.jpeg', '.bmp']
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in img_exts]
    
    print(f"Processing {len(images)} images with Retinex ({args.method.upper()})...")
    for img_path in tqdm(images):
        output_path = output_dir / f"{img_path.stem}.png"
        try:
            process_image(str(img_path), str(output_path), method=args.method)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"Results saved to {output_dir}")
