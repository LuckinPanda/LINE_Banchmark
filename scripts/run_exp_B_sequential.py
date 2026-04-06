#!/usr/bin/env python3
"""
Experiment B: Data Efficiency - Sequential Training Runner
Runs all 48 training combinations (4 methods × 6 ratios × 2 datasets)
"""

import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
import time

# Configuration
METHODS = {
    'Zero-DCE++': {
        'lolv2': 'configs/baselines/zerodcepp_lolv2.yaml',
        'lsrw': 'configs/baselines/zerodcepp_lsrw.yaml'
    },
    'SCI': {
        'lolv2': 'configs/baselines/sci_lolv2.yaml',
        'lsrw': 'configs/baselines/sci_lsrw.yaml'
    },
    'Ours': {
        'lolv2': 'configs/ours/ours_lolv2.yaml',
        'lsrw': 'configs/ours/ours_lsrw.yaml'
    },
    'ReLLIE': {
        'lolv2': 'configs/baselines/rellie_lolv2.yaml',
        'lsrw': 'configs/baselines/rellie_lsrw.yaml'
    }
}

DATASETS = {
    'lolv2': {
        'name': 'LOLv2-Rea',
        'splits': {
            1: 'splits/lolv2_rea_train_r1.txt',
            5: 'splits/lolv2_rea_train_r5.txt',
            10: 'splits/lolv2_rea_train_r10.txt',
            25: 'splits/lolv2_rea_train_r25.txt',
            50: 'splits/lolv2_rea_train_r50.txt',
            100: 'splits/lolv2_rea_train_r100.txt'
        }
    },
    'lsrw': {
        'name': 'LSRW',
        'splits': {
            1: 'splits/lsrw_train_r1.txt',
            5: 'splits/lsrw_train_r5.txt',
            10: 'splits/lsrw_train_r10.txt',
            25: 'splits/lsrw_train_r25.txt',
            50: 'splits/lsrw_train_r50.txt',
            100: 'splits/lsrw_train_r100.txt'
        }
    }
}

RATIOS = [1, 5, 10, 25, 50, 100]
TARGET_EPOCHS = 100
BASE_BATCH_SIZE = 16
EXP_GROUP = 'B_data_eff'

def run_training(method, dataset_key, ratio, base_dir):
    """Run a single training configuration"""
    config_path = METHODS[method][dataset_key]
    split_path = DATASETS[dataset_key]['splits'][ratio]
    dataset_name = DATASETS[dataset_key]['name']
    
    # Build run name
    run_name = f"{method}_{dataset_key}_r{ratio}"
    log_file = base_dir / 'logs' / f'B_{run_name}.log'
    
    # 固定epoch预算：根据split大小动态计算total_iters
    with open(base_dir / split_path, 'r') as f:
        n_samples = sum(1 for line in f if line.strip())
    effective_bs = min(BASE_BATCH_SIZE, max(1, n_samples))
    steps_per_epoch = (n_samples + effective_bs - 1) // effective_bs
    total_iters = steps_per_epoch * TARGET_EPOCHS

    # Override settings
    override = f"train_list={split_path},exp_group={EXP_GROUP},train.total_iters={total_iters},train.log_interval=100"
    
    cmd = [
        sys.executable, 'scripts/train.py',
        '--config', config_path,
        '--override', override,
        '--run_tag', f'r{ratio}'  # Add ratio as run tag for unique directory
    ]
    
    print(f"\n{'='*60}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Training: {method} | {dataset_name} | {ratio}%")
    print(f"Config: {config_path}")
    print(f"Split: {split_path}")
    print(f"Samples: {n_samples} | Effective BS: {effective_bs} | Steps/Epoch: {steps_per_epoch}")
    print(f"Target epochs: {TARGET_EPOCHS} | Total iters: {total_iters}")
    print(f"Log: {log_file}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    with open(log_file, 'w') as f:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(base_dir)
        )
        
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        
        process.wait()
    
    elapsed = time.time() - start_time
    status = "SUCCESS" if process.returncode == 0 else f"FAILED (code {process.returncode})"
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {status} - Elapsed: {elapsed/60:.1f} min")
    
    return process.returncode == 0


def main():
    base_dir = Path(__file__).parent.parent
    os.chdir(base_dir)
    
    # Create directories
    (base_dir / 'logs').mkdir(exist_ok=True)
    (base_dir / 'runs' / EXP_GROUP).mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("Experiment B: Data Efficiency")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Methods: {list(METHODS.keys())}")
    print(f"Datasets: {[d['name'] for d in DATASETS.values()]}")
    print(f"Ratios: {RATIOS}")
    print(f"Total runs: {len(METHODS) * len(DATASETS) * len(RATIOS)}")
    print("=" * 70)
    
    results = []
    total_runs = len(METHODS) * len(DATASETS) * len(RATIOS)
    completed = 0
    
    # Iterate: Dataset -> Method -> Ratio
    for dataset_key in DATASETS:
        dataset_name = DATASETS[dataset_key]['name']
        print(f"\n\n{'#'*70}")
        print(f"# DATASET: {dataset_name}")
        print(f"{'#'*70}")
        
        for method in METHODS:
            for ratio in RATIOS:
                completed += 1
                print(f"\n[Progress: {completed}/{total_runs}]")
                
                success = run_training(method, dataset_key, ratio, base_dir)
                results.append({
                    'method': method,
                    'dataset': dataset_name,
                    'ratio': ratio,
                    'success': success
                })
    
    # Summary
    print("\n\n" + "=" * 70)
    print("EXPERIMENT B COMPLETE")
    print("=" * 70)
    
    successful = sum(1 for r in results if r['success'])
    failed = sum(1 for r in results if not r['success'])
    
    print(f"Successful: {successful}/{total_runs}")
    print(f"Failed: {failed}/{total_runs}")
    
    if failed > 0:
        print("\nFailed runs:")
        for r in results:
            if not r['success']:
                print(f"  - {r['method']} | {r['dataset']} | {r['ratio']}%")
    
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
