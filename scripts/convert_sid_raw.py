#!/usr/bin/env python3
"""
Convert SID RAW images to sRGB for cross-domain evaluation.

SID (See In the Dark) dataset contains RAW images with short/long exposure pairs.
We convert short-exposure RAW to sRGB for testing cross-domain generalization.
"""

import os
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

import rawpy
import cv2


def pack_raw(raw):
    """Pack Bayer raw image to 4 channels (RGGB pattern)"""
    im = raw.raw_image_visible.astype(np.float32)
    im = np.maximum(im - 512, 0) / (16383 - 512)  # normalize to [0, 1]
    
    # Pack to 4 channels
    H, W = im.shape
    out = np.stack([im[0::2, 0::2],   # R
                    im[0::2, 1::2],   # G1
                    im[1::2, 0::2],   # G2
                    im[1::2, 1::2]],  # B
                   axis=-1)
    return out


def raw_to_srgb_simple(raw_path, ratio=1.0):
    """
    Simple RAW to sRGB conversion using rawpy postprocessing.
    Applies gamma correction and histogram stretching for low-light images.
    
    Args:
        raw_path: Path to RAW file
        ratio: Brightness multiplier (default: 1.0)
        
    Returns:
        sRGB image as uint8 array [H, W, 3]
    """
    with rawpy.imread(str(raw_path)) as raw:
        # Use rawpy's postprocess with high brightness
        rgb = raw.postprocess(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=False,  # Enable auto brightness 
            output_bps=16,  # 16-bit for better dynamic range
            bright=ratio
        )
    
    # Convert to float for processing
    rgb = rgb.astype(np.float32) / 65535.0
    
    # Apply gamma correction for better visibility of dark regions
    gamma = 0.4  # Strong gamma to lift shadows
    rgb = np.power(rgb + 1e-8, gamma)
    
    # Normalize to use full dynamic range
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    
    # Scale to target brightness (~40-60 mean)
    current_mean = np.mean(rgb)
    target_mean = 0.2  # Target 20% brightness (about 50 in 0-255 scale)
    if current_mean > 0:
        scale = min(target_mean / current_mean, 3.0)
        rgb = rgb * scale
    
    rgb = np.clip(rgb, 0, 1)
    rgb = (rgb * 255).astype(np.uint8)
    
    return rgb


def raw_to_srgb_lowlight(raw_path, amplify=1.0):
    """
    Convert RAW to sRGB with low-light specific processing.
    Similar to SID paper's minimal processing.
    
    Args:
        raw_path: Path to RAW file
        amplify: Amplification factor for low-light
        
    Returns:
        sRGB image as uint8 array [H, W, 3]
    """
    with rawpy.imread(str(raw_path)) as raw:
        # Get raw data
        im = raw.raw_image_visible.astype(np.float32)
        
        # Black level subtraction
        black_level = raw.black_level_per_channel[0]
        im = np.maximum(im - black_level, 0)
        
        # Normalize
        white_level = raw.white_level
        im = im / (white_level - black_level)
        
        # Amplify for low-light
        im = im * amplify
        im = np.clip(im, 0, 1)
        
        # Simple demosaicing (using rawpy)
        rgb = raw.postprocess(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            output_bps=8,
            user_flip=0
        )
        
    return rgb


def process_sid_test(sid_dir, output_dir, num_samples=50):
    """
    Process SID test images and save as sRGB PNGs.
    
    Args:
        sid_dir: Path to SID dataset directory
        output_dir: Output directory for sRGB images
        num_samples: Number of samples to process (for quick testing)
    """
    sid_path = Path(sid_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Read test list
    test_list = sid_path / 'Sony_test_list.txt'
    if not test_list.exists():
        print(f"Test list not found: {test_list}")
        return
    
    # Parse test list
    with open(test_list, 'r') as f:
        lines = f.readlines()
    
    print(f"Found {len(lines)} test pairs in SID")
    
    # Sample unique short exposure images
    short_images = set()
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2:
            short_path = parts[0].replace('./', '')
            short_images.add(short_path)
    
    short_images = sorted(list(short_images))[:num_samples]
    print(f"Processing {len(short_images)} unique short-exposure images")
    
    # Process images
    processed = 0
    for img_path in tqdm(short_images, desc="Converting RAW to sRGB"):
        full_path = sid_path / img_path
        if not full_path.exists():
            print(f"Warning: {full_path} not found")
            continue
        
        try:
            # Convert RAW to sRGB with proper processing
            rgb = raw_to_srgb_simple(full_path, ratio=1.0)
            
            # Save as PNG
            out_name = Path(img_path).stem + '.png'
            out_file = out_path / out_name
            
            # Convert RGB to BGR for OpenCV
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_file), bgr)
            
            processed += 1
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"\nProcessed {processed} images to {out_path}")
    
    # Create test list file
    list_file = out_path.parent / 'sid_test.txt'
    with open(list_file, 'w') as f:
        for img in out_path.glob('*.png'):
            f.write(f"{img}\n")
    print(f"Test list saved to {list_file}")


def main():
    parser = argparse.ArgumentParser(description='Convert SID RAW to sRGB')
    parser.add_argument('--sid-dir', type=str, 
                       default='/home/yannayanna/datasets/SID',
                       help='Path to SID dataset')
    parser.add_argument('--out-dir', type=str,
                       default='/home/yannayanna/datasets/cross_domain_test/SID_sRGB',
                       help='Output directory for sRGB images')
    parser.add_argument('--num-samples', type=int, default=50,
                       help='Number of test samples to process')
    args = parser.parse_args()
    
    process_sid_test(args.sid_dir, args.out_dir, args.num_samples)


if __name__ == '__main__':
    main()
