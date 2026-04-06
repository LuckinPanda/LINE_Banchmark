#!/usr/bin/env python3
"""
Few-shot 微调脚本
用于实验 D：少量样本适应

Usage:
    python scripts/finetune.py \
        --ckpt runs/A_in_domain/Ours/LSRW/seed0/bs16_crop256_iters200k/checkpoints/best.pth \
        --train_list splits/lolv2_rea_kshot10.txt \
        --val_list splits/lolv2_rea_val.txt \
        --iters 10000 \
        --lr 1e-5 \
        --out runs/D_few_shot/Ours/LSRW_to_LOLv2/K10
"""

import os
import sys
import yaml
import argparse
import random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.utils.dataset import PairedImageDataset
from scripts.utils.metrics import compute_metrics, MetricsAccumulator
from scripts.utils.augmentation import get_train_transforms
from scripts.train import get_model, set_seed


def finetune(args):
    """微调主函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载预训练 checkpoint
    checkpoint = torch.load(args.ckpt, map_location='cpu')
    config = checkpoint.get('config', {})
    
    # 更新配置
    config['train']['lr'] = args.lr
    config['train']['total_iters'] = args.iters
    config['train']['batch_size'] = args.batch_size or config['train'].get('batch_size', 8)
    
    # 设置种子
    set_seed(config.get('seed', 0))
    
    # 创建输出目录
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    
    # 保存配置
    with open(out_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # 加载数据
    transforms = get_train_transforms(config)
    train_dataset = PairedImageDataset(
        list_file=args.train_list,
        crop_size=config['train'].get('crop_size', 256),
        transforms=transforms
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['train']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = None
    if args.val_list and Path(args.val_list).exists():
        val_dataset = PairedImageDataset(
            list_file=args.val_list,
            crop_size=None,
            transforms=None
        )
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 加载模型
    model = get_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # 优化器（使用较小的学习率）
    if args.freeze_backbone:
        # 冻结主干网络，只训练最后几层
        for name, param in model.named_parameters():
            if 'head' not in name and 'output' not in name:
                param.requires_grad = False
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = model.parameters()
    
    optimizer = optim.Adam(params, lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)
    
    # Tensorboard
    writer = SummaryWriter(log_dir=str(out_dir / "logs"))
    
    # 微调循环
    model.train()
    best_psnr = 0
    current_iter = 0
    val_interval = max(1000, args.iters // 10)
    
    print(f"Starting fine-tuning for {args.iters} iterations...")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Learning rate: {args.lr}")
    
    while current_iter < args.iters:
        for batch in train_loader:
            if current_iter >= args.iters:
                break
            
            low_img = batch['low'].to(device)
            gt_img = batch['gt'].to(device)
            
            optimizer.zero_grad()
            
            if hasattr(model, 'forward_train'):
                loss, output = model.forward_train(low_img, gt_img)
            else:
                output = model(low_img)
                loss = nn.L1Loss()(output, gt_img)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            current_iter += 1
            
            if current_iter % 100 == 0:
                lr = optimizer.param_groups[0]['lr']
                writer.add_scalar('Loss/train', loss.item(), current_iter)
                writer.add_scalar('LR', lr, current_iter)
                print(f"Iter [{current_iter}/{args.iters}] Loss: {loss.item():.4f} LR: {lr:.2e}")
            
            if val_loader and current_iter % val_interval == 0:
                model.eval()
                metrics_acc = MetricsAccumulator(use_lpips=False)
                
                with torch.no_grad():
                    for val_batch in val_loader:
                        low = val_batch['low'].to(device)
                        gt = val_batch['gt'].to(device)
                        pred = model(low)
                        pred = torch.clamp(pred, 0, 1)
                        metrics_acc.update(pred, gt)
                
                metrics = metrics_acc.compute()
                writer.add_scalar('Metrics/PSNR', metrics['psnr'], current_iter)
                writer.add_scalar('Metrics/SSIM', metrics['ssim'], current_iter)
                print(f"Validation - PSNR: {metrics['psnr']:.2f}, SSIM: {metrics['ssim']:.4f}")
                
                if metrics['psnr'] > best_psnr:
                    best_psnr = metrics['psnr']
                    torch.save({
                        'iter': current_iter,
                        'model_state_dict': model.state_dict(),
                        'psnr': best_psnr,
                        'config': config
                    }, ckpt_dir / "best.pth")
                
                model.train()
    
    # 保存最终模型
    torch.save({
        'iter': current_iter,
        'model_state_dict': model.state_dict(),
        'config': config
    }, ckpt_dir / "final.pth")
    
    writer.close()
    print(f"Fine-tuning completed! Best PSNR: {best_psnr:.2f}")


def main():
    parser = argparse.ArgumentParser(description='Few-shot fine-tuning')
    parser.add_argument('--ckpt', type=str, required=True,
                       help='Path to pre-trained checkpoint')
    parser.add_argument('--train_list', type=str, required=True,
                       help='Path to K-shot training list')
    parser.add_argument('--val_list', type=str, default=None,
                       help='Path to validation list')
    parser.add_argument('--iters', type=int, default=10000,
                       help='Number of fine-tuning iterations')
    parser.add_argument('--lr', type=float, default=1e-5,
                       help='Learning rate for fine-tuning')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (default: use from checkpoint config)')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze backbone and only train head')
    parser.add_argument('--out', type=str, required=True,
                       help='Output directory')
    args = parser.parse_args()
    
    finetune(args)


if __name__ == '__main__':
    main()
