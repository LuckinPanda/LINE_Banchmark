# 公平对比训练总结

## 问题发现

**原始设置（不公平）**：
- 我的模型：150 轮
- 对比模型：200k iters ≈ **7,356 轮**（49 倍差距）

这会导致对比模型过度训练，无法公平比较模型能力。

## 公平设置

**所有模型统一训练 ~150 轮**：

$$\text{Epochs} = \frac{\text{Total Iterations} \times \text{Batch Size}}{\text{Training Samples}} = \frac{4,000 \times 16}{435} \approx 147 \text{ epochs}$$

### 训练配置

| 参数 | 值 |
|------|-----|
| 训练集 | LOLv1 (435 张) |
| 验证集 | LOLv1_val (50 张) |
| Batch size | 16 |
| Crop size | 256×256 |
| 迭代次数 | 4,000 |
| 训练轮次 | ~147 epochs |
| 学习率 | 1e-4 |
| 保存间隔 | 500 iters |
| 验证间隔 | 500 iters |

## 配置文件

所有公平对比配置文件位于 `configs/baselines/`:

- `zerodcepp_lolv1_fair.yaml` - Zero-DCE++ (150 epochs)
- `sci_lolv1_fair.yaml` - SCI (150 epochs)
- `ruas_lolv1_fair.yaml` - RUAS (150 epochs)
- `retinexnet_lolv1_fair.yaml` - Retinex-Net (150 epochs)

## 执行脚本

```bash
# 启动公平对比训练
bash scripts/run_exp_A_fair.sh

# 监控训练进度
bash scripts/monitor_fair_exp.sh

# 查看 TensorBoard
tensorboard --logdir runs/A_cross_domain_fair --port 6006
```

## 输出目录

```
runs/A_cross_domain_fair/
├── Zero-DCE++/
│   └── LOLv1/
│       └── seed0/
│           └── bs16_crop256_iters4k/
│               ├── checkpoints/
│               ├── logs/
│               └── validation/
├── SCI/
├── RUAS/
└── Retinex-Net/
```

## 预计时间

- **单模型**：~25-40 分钟
- **全部 4 模型**：~2-3 小时
- **对比原计划**：60-64 小时（节省 95% 时间）

## 论文说明

建议在论文方法部分说明：

> "To ensure fair comparison, all deep learning methods are trained for the same number of epochs (approximately 150). This corresponds to 4,000 iterations with batch size 16 on the LOLv1 training set containing 435 images. We use early stopping based on validation performance to prevent overfitting."

## 当前状态

✅ **训练已开始**
- Zero-DCE++ 正在训练中
- 已完成 500 次迭代（12.5%）
- 首次验证 PSNR: 16.13, SSIM: 0.4580
- 已保存最佳模型

## 下一步

1. ✅ 等待 Zero-DCE++ 完成（约 30-35 分钟）
2. ⏳ SCI 自动开始训练
3. ⏳ RUAS 自动开始训练
4. ⏳ Retinex-Net 自动开始训练
5. ⏳ 运行推理和评估

## 监控命令

```bash
# 实时监控
watch -n 30 'bash scripts/monitor_fair_exp.sh'

# 查看最新 checkpoint
ls -lht runs/A_cross_domain_fair/Zero-DCE++/LOLv1/seed0/bs16_crop256_iters4k/checkpoints/ | head

# 查看训练日志
tail -f runs/A_cross_domain_fair/Zero-DCE++/LOLv1/seed0/bs16_crop256_iters4k/logs/*.log
```
