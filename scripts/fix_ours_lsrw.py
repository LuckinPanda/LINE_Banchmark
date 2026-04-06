#!/usr/bin/env python3
"""补齐LSRW的Ours方法训练"""
import subprocess, sys, os, time
from pathlib import Path
from datetime import datetime

RATIOS = [1, 5, 10, 25, 50, 100]
base_dir = Path(__file__).parent.parent
os.chdir(base_dir)

print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("补齐 Ours LSRW 训练...")

for ratio in RATIOS:
    log_file = base_dir / 'logs' / f'B_Ours_lsrw_r{ratio}.log'
    override = f"train_list=splits/lsrw_train_r{ratio}.txt,exp_group=B_data_eff,train.total_iters=4000,train.log_interval=100"
    cmd = [sys.executable, 'scripts/train.py', '--config', 'configs/ours/ours_lsrw.yaml', '--override', override, '--run_tag', f'r{ratio}']
    
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Training: Ours | LSRW | {ratio}%")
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
