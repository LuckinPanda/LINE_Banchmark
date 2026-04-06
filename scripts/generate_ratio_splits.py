#!/usr/bin/env python3
"""
Generate ratio-based training splits for data efficiency experiments.
Samples a percentage of the training data while keeping validation fixed.
"""

import argparse
import random
from pathlib import Path


def generate_ratio_splits(train_file: str, output_dir: str, 
                          ratios: list = [1, 5, 10, 25, 50, 100],
                          seed: int = 42):
    """
    Generate training splits at different ratios.
    
    Args:
        train_file: Path to full training split file
        output_dir: Directory to save ratio splits
        ratios: List of percentages to generate
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Read full training list
    with open(train_file, 'r') as f:
        all_lines = [line.strip() for line in f if line.strip()]
    
    total = len(all_lines)
    print(f"Total training samples: {total}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get base name
    base_name = Path(train_file).stem  # e.g., lolv2_rea_train
    
    # Shuffle once
    shuffled = all_lines.copy()
    random.shuffle(shuffled)
    
    for ratio in ratios:
        n_samples = max(1, int(total * ratio / 100))
        sampled = shuffled[:n_samples]
        
        output_file = output_dir / f"{base_name}_r{ratio}.txt"
        with open(output_file, 'w') as f:
            for line in sampled:
                f.write(line + '\n')
        
        print(f"Ratio {ratio:3d}%: {n_samples:4d} samples -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate ratio-based training splits')
    parser.add_argument('--train_file', type=str, required=True,
                       help='Path to full training split file')
    parser.add_argument('--output_dir', type=str, default='splits',
                       help='Output directory for ratio splits')
    parser.add_argument('--ratios', type=int, nargs='+', 
                       default=[1, 5, 10, 25, 50, 100],
                       help='Ratios to generate (percentages)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    args = parser.parse_args()
    
    generate_ratio_splits(args.train_file, args.output_dir, 
                         args.ratios, args.seed)
