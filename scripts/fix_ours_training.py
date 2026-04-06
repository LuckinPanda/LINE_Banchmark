#!/usr/bin/env python3
"""补齐缺失的Ours方法训练"""
import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
import time

RATIOS = [1, 5, 10, 25, 50, 100]
TOTAL_ITERS = 4000
EXP_GROUP = 'B_data_eff'

CONFIGS = {
    'lolv2': {
        'config': 'configs/ours/ours_lolv2.yaml',
        'splits': {r: f'splits/lolv2_rea_train_r{r}.txt' for r in RATIOS},
        'name': 'LOLv2-Rea'
    },
    'lsrw': {
        'config': 'configs/ours/ours_lsrw.yaml',
        'splits': {r: f'splits/lsrw_train_r{r}.txt' for r in RATIOS},
        'name': 'LSRW'
    }
}

def main():
    base_dir = Path(__file__).parent.parent
    os.chdir(base_dir)
    (base_dir / 'logs').mkdir(exist_ok=True)
    
    print("=" * 60)
    print("补齐Ours方法训练")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    for dataset_key, cfg in CONFIGS.items():
        print(f"\n### {cfg['name']} ###")
        for ratio in RATIOS:
            run_name = f"Ours_{dataset_key}_r{ratio}"
            log_file = base_dir / 'logs' / f'B_{run_name}.log'
            
            override = f"train_list={cfg['splits'][ratio]},exp_group={EXP_GROUP},train.total_iters={TOTAL_ITERS},train.log_interval=100"
            
            cmd = [
                sys.executable, 'scripts/train.py',
                '--config', cfg['config'],
                '--override', override,
                '--run_tag', f'r{ratio}'
            ]
            
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Training: Ours | {cfg['name']} | {ratio}%")
            start = time.time()
            
            with open(log_file, 'w') as f:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(base_dir))
                for line in proc.stdout:
                    sys.stdout.write(line)
                    f.write(line)
                proc.wait()
            
            elapsed = time.time() - start
            status = "SUCCESS" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {status} - {elapsed/60:.1f} min")
    
    print(f"\n完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == '__main__':
    main()
