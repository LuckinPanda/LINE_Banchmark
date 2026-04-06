#!/usr/bin/env python3
"""
运行时效率评测脚本 - Params/FLOPs/FPS

Usage:
    python scripts/eval_runtime.py --config configs/ours/ours_lolv2.yaml --out results/runtime/
"""

import os
import sys
import csv
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import get_model, load_config

# 尝试导入 thop
try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False


def count_parameters(model: nn.Module) -> int:
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: nn.Module, input_size: tuple = (1, 3, 512, 512), device='cpu') -> float:
    """计算 FLOPs"""
    if not THOP_AVAILABLE:
        return 0.0
    
    model = model.to(device)
    model.eval()
    
    x = torch.randn(*input_size).to(device)
    
    try:
        flops, params = profile(model, inputs=(x,), verbose=False)
        return flops
    except Exception as e:
        print(f"Warning: Could not compute FLOPs: {e}")
        return 0.0


def measure_speed(model: nn.Module, input_size: tuple = (1, 3, 512, 512), 
                  device='cuda', warmup: int = 10, repeat: int = 100) -> dict:
    """测量推理速度"""
    model = model.to(device)
    model.eval()
    
    x = torch.randn(*input_size).to(device)
    
    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
    
    if device == 'cuda':
        torch.cuda.synchronize()
    
    # 计时
    times = []
    with torch.no_grad():
        for _ in range(repeat):
            if device == 'cuda':
                torch.cuda.synchronize()
            
            start = time.time()
            _ = model(x)
            
            if device == 'cuda':
                torch.cuda.synchronize()
            
            times.append(time.time() - start)
    
    times = np.array(times)
    
    return {
        'avg_time': np.mean(times),
        'std_time': np.std(times),
        'min_time': np.min(times),
        'max_time': np.max(times),
        'fps': 1.0 / np.mean(times)
    }


def evaluate_model(config_path: str, input_sizes: list = None, device: str = 'cuda') -> dict:
    """评测单个模型"""
    if input_sizes is None:
        input_sizes = [(1, 3, 256, 256), (1, 3, 512, 512), (1, 3, 1024, 1024)]
    
    # 加载配置和模型
    config = load_config(config_path)
    method = config.get('method', 'Unknown')
    
    model = get_model(config)
    
    # 参数量
    params = count_parameters(model)
    params_m = params / 1e6
    
    results = {
        'method': method,
        'params': params,
        'params_m': params_m,
    }
    
    # 不同分辨率的测试
    for input_size in input_sizes:
        h, w = input_size[2], input_size[3]
        size_key = f"{h}x{w}"
        
        # FLOPs
        flops = count_flops(model, input_size, device)
        flops_g = flops / 1e9
        
        # 速度
        speed = measure_speed(model, input_size, device)
        
        results[f'flops_{size_key}'] = flops
        results[f'flops_g_{size_key}'] = flops_g
        results[f'time_ms_{size_key}'] = speed['avg_time'] * 1000
        results[f'fps_{size_key}'] = speed['fps']
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate model runtime efficiency')
    parser.add_argument('--config', type=str, nargs='+',
                       help='Path(s) to model config file(s)')
    parser.add_argument('--ckpt', type=str, nargs='+', default=[],
                       help='Path(s) to model checkpoint(s)')
    parser.add_argument('--out', type=str, default='results/runtime/',
                       help='Output directory')
    parser.add_argument('--sizes', type=str, default='256,512',
                       help='Input sizes to test (comma-separated)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'])
    args = parser.parse_args()
    
    # 解析输入尺寸
    sizes = [int(s) for s in args.sizes.split(',')]
    input_sizes = [(1, 3, s, s) for s in sizes]
    
    # 输出目录
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # 评测所有配置
    if args.config:
        for config_path in args.config:
            print(f"\nEvaluating {config_path}...")
            try:
                results = evaluate_model(config_path, input_sizes, args.device)
                all_results.append(results)
                
                print(f"  Method: {results['method']}")
                print(f"  Params: {results['params_m']:.2f} M")
                for size in sizes:
                    key = f"{size}x{size}"
                    print(f"  @ {key}: {results.get(f'flops_g_{key}', 0):.2f} GFLOPs, "
                          f"{results.get(f'fps_{key}', 0):.1f} FPS, "
                          f"{results.get(f'time_ms_{key}', 0):.2f} ms")
            except Exception as e:
                print(f"  Error: {e}")
    
    # 保存结果
    if all_results:
        # 生成表格字段
        fieldnames = ['Method', 'Params(M)', 'FLOPs(G)', 'FPS(512)', 'Time(ms@512)', 'Device']
        
        csv_path = out_dir / 'Table_runtime.csv'
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)
            
            for r in all_results:
                writer.writerow([
                    r['method'],
                    f"{r['params_m']:.2f}",
                    f"{r.get('flops_g_512x512', 0):.2f}",
                    f"{r.get('fps_512x512', 0):.1f}",
                    f"{r.get('time_ms_512x512', 0):.2f}",
                    args.device.upper()
                ])
        
        print(f"\nResults saved to {csv_path}")
        
        # 保存详细结果
        import json
        json_path = out_dir / 'runtime_detailed.json'
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"Detailed results saved to {json_path}")


if __name__ == '__main__':
    main()
