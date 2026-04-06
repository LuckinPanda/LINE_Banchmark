#!/usr/bin/env python3
"""
统一训练脚本 - 支持所有深度学习方法
自动继承 common.yaml 配置，保证训练预算一致

Usage:
    python scripts/train.py --config configs/ours/ours_lolv2.yaml
    python scripts/train.py --config configs/baselines/zerodcepp_lolv2.yaml --override train.batch_size=8
"""

import os
import sys
import yaml
import argparse
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import PairedImageDataset
from scripts.utils.metrics import compute_metrics
from scripts.utils.augmentation import get_train_transforms


def load_config(config_path: str, common_path: str = None) -> Dict[str, Any]:
    """加载配置，自动合并 common.yaml"""
    if common_path is None:
        common_path = PROJECT_ROOT / "configs/common.yaml"
    
    # 加载 common 配置
    config = {}
    if Path(common_path).exists():
        with open(common_path, 'r') as f:
            config = yaml.safe_load(f)
    
    # 加载方法特定配置
    with open(config_path, 'r') as f:
        method_config = yaml.safe_load(f)
    
    # 深度合并
    def deep_merge(base: dict, override: dict) -> dict:
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    config = deep_merge(config, method_config)
    return config


def override_config(config: Dict[str, Any], overrides: str) -> Dict[str, Any]:
    """应用命令行覆盖参数"""
    if not overrides:
        return config
    
    for override in overrides.split(','):
        if '=' not in override:
            continue
        key_path, value = override.split('=', 1)
        keys = key_path.split('.')
        
        # 解析值类型
        try:
            if value.lower() in ['true', 'false']:
                value = value.lower() == 'true'
            elif '.' in value:
                value = float(value)
            else:
                value = int(value)
        except ValueError:
            pass  # 保持字符串
        
        # 设置嵌套值
        d = config
        for key in keys[:-1]:
            d = d.setdefault(key, {})
        d[keys[-1]] = value
    
    return config


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_model(config: Dict[str, Any]) -> nn.Module:
    """根据配置获取模型"""
    method = config.get('method', 'Ours').lower()
    
    if method in ['ours', 'retinex_adarenet']:
        # Our method: RetinexAdaReNet wrapper
        from scripts.models.ours import OursWrapper
        model = OursWrapper(config)
        
    elif method in ['zerodce', 'zerodcepp', 'zero-dce++', 'zero-dce']:
        from scripts.models.zerodce import ZeroDCEWrapper
        model = ZeroDCEWrapper(config)
            
    elif method == 'sci':
        from scripts.models.sci import SCIWrapper
        model = SCIWrapper(config)
        
    elif method in ['rellie', 'ruas']:
        # ReLLIE/RUAS: 使用 RUAS wrapper
        from scripts.models.ruas import RUASWrapper
        model = RUASWrapper(config)
        
    elif method == 'retinexnet':
        # RetinexNet: 使用 RetinexNet 训练 wrapper
        from scripts.models.retinexnet_train import RetinexNetWrapper
        model = RetinexNetWrapper(config)
        
    elif method == 'enlightengan':
        sys.path.insert(0, str(PROJECT_ROOT.parent / 'EnlightenGAN'))
        from models.models import create_model
        model = create_model(config)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return model


def get_optimizer(model: nn.Module, config: Dict[str, Any]) -> optim.Optimizer:
    """获取优化器"""
    train_cfg = config.get('train', {})
    opt_name = train_cfg.get('optimizer', 'adam').lower()
    lr = float(train_cfg.get('lr', 1e-4))
    wd = float(train_cfg.get('weight_decay', 0))
    
    if opt_name == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def get_scheduler(optimizer: optim.Optimizer, config: Dict[str, Any]):
    """获取学习率调度器"""
    train_cfg = config.get('train', {})
    schedule = train_cfg.get('lr_schedule', 'cosine')
    total_iters = train_cfg.get('total_iters', 200000)
    warmup_iters = train_cfg.get('warmup_iters', 1000)
    
    if schedule == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters - warmup_iters)
    elif schedule == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=total_iters // 4, gamma=0.5)
    elif schedule == 'constant':
        return optim.lr_scheduler.LambdaLR(optimizer, lambda x: 1.0)
    else:
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_iters - warmup_iters)


def get_run_dir(config: Dict[str, Any], run_tag: str = None) -> Path:
    """生成符合命名规范的运行目录
    格式: {ExpGroup}/{Method}/{TrainSet}/seed{S}/bs{B}_crop{C}_iters{I}
    """
    exp_group = config.get('exp_group', 'A_in_domain')
    method = config.get('method', 'Ours')
    train_set = config.get('train_set', 'LOLv2-Rea')
    seed = config.get('seed', 0)
    batch_size = config.get('train', {}).get('batch_size', 16)
    crop_size = config.get('train', {}).get('crop_size', 256)
    total_iters = config.get('train', {}).get('total_iters', 200000)
    
    # 格式化 iters
    if total_iters >= 1000000:
        iters_str = f"{total_iters // 1000000}M"
    elif total_iters >= 1000:
        iters_str = f"{total_iters // 1000}k"
    else:
        iters_str = str(total_iters)
    
    run_name = f"bs{batch_size}_crop{crop_size}_iters{iters_str}"
    if run_tag:
        run_name = f"{run_name}_{run_tag}"
    
    run_dir = PROJECT_ROOT / "runs" / exp_group / method / train_set / f"seed{seed}" / run_name
    return run_dir


def train(config: Dict[str, Any], run_dir: Path, resume_path: str = None):
    """主训练循环
    
    Args:
        config: 配置字典
        run_dir: 运行目录
        resume_path: 恢复训练的checkpoint路径
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 确保目录存在
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    
    # 保存配置
    with open(run_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # 设置日志
    writer = SummaryWriter(log_dir=str(run_dir / "logs"))
    
    train_cfg = config.get('train', {})
    
    # 加载数据
    train_list = config.get('train_list')
    val_list = config.get('val_list')
    
    if not train_list or not Path(train_list).exists():
        raise ValueError(f"Training list not found: {train_list}")
    
    transforms = get_train_transforms(config)
    train_dataset = PairedImageDataset(
        list_file=train_list,
        crop_size=train_cfg.get('crop_size', 256),
        transforms=transforms
    )
    batch_size = train_cfg.get('batch_size', 16)
    # 如果样本数小于batch_size，调整batch_size并禁用drop_last
    if len(train_dataset) < batch_size:
        print(f"Warning: Dataset size ({len(train_dataset)}) < batch_size ({batch_size}). Adjusting...")
        batch_size = max(1, len(train_dataset))
        drop_last = False
    else:
        drop_last = len(train_dataset) > batch_size  # 只有样本足够多时才drop_last
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.get('dataloader', {}).get('num_workers', 8),
        pin_memory=True,
        drop_last=drop_last
    )
    
    val_loader = None
    if val_list and Path(val_list).exists():
        val_dataset = PairedImageDataset(
            list_file=val_list,
            crop_size=None,  # 验证不裁剪
            transforms=None
        )
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 初始化模型
    model = get_model(config)
    model = model.to(device)
    
    # 优化器和调度器
    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)
    
    # 训练预算
    total_iters = train_cfg.get('total_iters', 200000)
    val_interval = train_cfg.get('val_interval', 5000)
    save_interval = train_cfg.get('save_interval', 5000)
    log_interval = train_cfg.get('log_interval', 100)
    
    # 训练循环
    model.train()
    best_psnr = 0
    current_iter = 0
    
    # 恢复训练
    if resume_path and Path(resume_path).exists():
        print(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        current_iter = checkpoint.get('iter', 0)
        best_psnr = checkpoint.get('psnr', 0)
        # 恢复scheduler状态
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        else:
            # 兼容旧checkpoint：直接设置last_epoch
            scheduler.last_epoch = current_iter
        print(f"Resumed from iteration {current_iter}, best PSNR: {best_psnr:.2f}")
    
    print(f"Starting training for {total_iters} iterations...")
    print(f"Run directory: {run_dir}")
    print(f"Dataset size: {len(train_loader.dataset)}, Batches: {len(train_loader)}")
    
    while current_iter < total_iters:
        for batch in train_loader:
            if current_iter >= total_iters:
                break
            
            low_img = batch['low'].to(device)
            gt_img = batch['gt'].to(device)
            
            # 前向传播
            optimizer.zero_grad()
            
            # 模型特定的前向和损失计算
            method = config.get('method', 'Ours').lower()
            
            
            if method == 'retinexnet' and hasattr(model, 'forward_train_decom'):
                # Retinex-Net special two-stage training
                # For simplicity, use decomposition phase training
                loss, output = model.forward_train_decom(low_img, gt_img)
            elif hasattr(model, 'forward_train'):
                # 自定义训练前向
                loss, output = model.forward_train(low_img, gt_img)
            else:
                # 通用前向
                output = model(low_img)
                loss = nn.L1Loss()(output, gt_img)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            grad_clip = train_cfg.get('gradient_clip')
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()
            scheduler.step()
            
            current_iter += 1
            
            # 日志
            if current_iter % log_interval == 0:
                lr = optimizer.param_groups[0]['lr']
                writer.add_scalar('Loss/train', loss.item(), current_iter)
                writer.add_scalar('LR', lr, current_iter)
                print(f"Iter [{current_iter}/{total_iters}] Loss: {loss.item():.4f} LR: {lr:.2e}")
                sys.stdout.flush()
            
            # 验证
            if val_loader and current_iter % val_interval == 0:
                metrics = validate(model, val_loader, device, config)
                writer.add_scalar('Metrics/PSNR', metrics['psnr'], current_iter)
                writer.add_scalar('Metrics/SSIM', metrics['ssim'], current_iter)
                print(f"Validation - PSNR: {metrics['psnr']:.2f}, SSIM: {metrics['ssim']:.4f}")
                
                # 保存最佳模型
                if metrics['psnr'] > best_psnr:
                    best_psnr = metrics['psnr']
                    torch.save({
                        'iter': current_iter,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'psnr': best_psnr,
                        'config': config
                    }, ckpt_dir / "best.pth")
                    print(f"Saved best model (PSNR: {best_psnr:.2f})")
                
                model.train()
            
            # 定期保存
            if current_iter % save_interval == 0:
                torch.save({
                    'iter': current_iter,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'psnr': best_psnr,
                    'config': config
                }, ckpt_dir / f"iter_{current_iter}.pth")
    
    # 保存最终模型
    torch.save({
        'iter': current_iter,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'psnr': best_psnr,
        'config': config
    }, ckpt_dir / "final.pth")
    
    writer.close()
    print(f"Training completed! Best PSNR: {best_psnr:.2f}")
    print(f"Checkpoints saved to {ckpt_dir}")


def validate(model: nn.Module, val_loader: DataLoader, device: torch.device, config: Dict) -> Dict:
    """验证函数"""
    model.eval()
    psnr_list = []
    ssim_list = []
    
    with torch.no_grad():
        for batch in val_loader:
            low_img = batch['low'].to(device)
            gt_img = batch['gt'].to(device)
            
            output = model(low_img)
            
            # 裁剪到 [0, 1]
            if config.get('test', {}).get('clamp', True):
                output = torch.clamp(output, 0, 1)
            
            metrics = compute_metrics(output, gt_img)
            psnr_list.append(metrics['psnr'])
            ssim_list.append(metrics['ssim'])
    
    return {
        'psnr': np.mean(psnr_list),
        'ssim': np.mean(ssim_list)
    }


def main():
    parser = argparse.ArgumentParser(description='Unified training script')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to method config file')
    parser.add_argument('--override', type=str, default='',
                       help='Config overrides, e.g., train.batch_size=8,train.lr=1e-5')
    parser.add_argument('--run_tag', type=str, default=None,
                       help='Additional tag for run directory')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    config = override_config(config, args.override)
    
    # 设置种子
    set_seed(config.get('seed', 0))
    
    # 获取运行目录 - 优先使用 args.run_tag，否则从 config 中获取
    run_tag = args.run_tag or config.get('run_tag')
    run_dir = get_run_dir(config, run_tag)
    
    # 打印配置摘要
    print("=" * 60)
    print("Training Configuration")
    print("=" * 60)
    print(f"Method: {config.get('method', 'Unknown')}")
    print(f"Train Set: {config.get('train_set', 'Unknown')}")
    print(f"Batch Size: {config.get('train', {}).get('batch_size', 16)}")
    print(f"Total Iters: {config.get('train', {}).get('total_iters', 200000)}")
    print(f"Run Dir: {run_dir}")
    if args.resume:
        print(f"Resume from: {args.resume}")
    print("=" * 60)
    
    # 开始训练
    train(config, run_dir, resume_path=args.resume)


if __name__ == '__main__':
    main()
