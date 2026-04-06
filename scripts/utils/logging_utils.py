#!/usr/bin/env python3
"""
日志工具模块 - 统一管理日志命名和时间戳

用法：
    from utils.logging_utils import get_timestamped_log_path, setup_experiment_logger
    
    # 获取带时间戳的日志路径
    log_path = get_timestamped_log_path("A_in_domain", "train")
    # 输出: runs/A_in_domain/logs/train_20260312_143052.log
"""

import os
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path('/home/yannayanna/projects/llie_benchmark')


def get_timestamp():
    """获取当前时间戳字符串 (YYYYMMDD_HHMMSS)"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def get_timestamped_log_path(experiment: str, name: str, ext: str = "log") -> Path:
    """
    生成带时间戳的日志路径
    
    Args:
        experiment: 实验名称 (如 "A_in_domain", "B_data_eff")
        name: 日志名称 (如 "train", "infer", "eval")
        ext: 文件扩展名
        
    Returns:
        完整的日志文件路径
        
    Example:
        get_timestamped_log_path("A_in_domain", "train_ours")
        -> runs/A_in_domain/logs/train_ours_20260312_143052.log
    """
    log_dir = PROJECT_ROOT / "runs" / experiment / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = get_timestamp()
    filename = f"{name}_{timestamp}.{ext}"
    
    return log_dir / filename


def get_experiment_results_dir(experiment: str, subdir: str = "") -> Path:
    """
    获取实验结果目录
    
    Args:
        experiment: 实验名称
        subdir: 子目录名 (tables, plots, metrics, qualitative)
        
    Returns:
        结果目录路径
    """
    base_dir = PROJECT_ROOT / "runs" / experiment / "results"
    if subdir:
        result_dir = base_dir / subdir
    else:
        result_dir = base_dir
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


# 实验名称映射
EXPERIMENTS = {
    "A": "A_in_domain",
    "B": "B_data_eff", 
    "C": "C_zero_shot",
    "D": "D_few_shot",
    "E": "E_rl_steps",
    "F": "F_ablation",
    "G": "G_sid_appendix",
}


def get_experiment_dir(exp_id: str) -> Path:
    """
    通过实验ID获取实验目录
    
    Args:
        exp_id: 实验ID (A/B/C/D/E/F/G) 或完整名称
    """
    if exp_id in EXPERIMENTS:
        exp_name = EXPERIMENTS[exp_id]
    else:
        exp_name = exp_id
    return PROJECT_ROOT / "runs" / exp_name


if __name__ == "__main__":
    # 测试
    print("Testing logging utilities...")
    print(f"Timestamp: {get_timestamp()}")
    print(f"Log path: {get_timestamped_log_path('A_in_domain', 'test')}")
    print(f"Results dir: {get_experiment_results_dir('A_in_domain', 'tables')}")
