# LLIE Benchmark

统一的低光图像增强（Low-Light Image Enhancement）实验框架。

## 当前进度 (2026-03-12 更新)

### ✅ 已完成实验
| 实验 | 状态 | 方法数 | 说明 |
|------|------|--------|------|
| **A: In-domain** | ✅完成 | 7 | LOLv2-Rea同域测试 (Retinex-Net重训中) |
| **B: Data Efficiency** | ✅完成 | 4 | LOLv2-Rea + LSRW 数据效率曲线 |
| **C: Zero-shot** | ✅完成 | 5+ | DICM, SID跨域测试 (NIQE指标) |
| **G: SID Appendix** | ✅完成 | 5 | SID_sRGB跨域测试 |

### 🔄 进行中
- Retinex-Net在LOLv2-Rea上重新训练 (100轮，公平比较)

### 📊 包含的方法
**深度学习**: Ours, Zero-DCE++, SCI, RUAS, Retinex-Net (URetinex-Net++)  
**传统方法**: Classic-Retinex (MSRCR), LIME, NPE

## 目录结构

```
llie_benchmark/
├── data/                       # 原始数据（只读）
│   ├── LOLv2-Rea/             # 689 train + 100 test
│   ├── LOLv2-Rea_unified/     # 统一命名符号链接 (for Retinex-Net)
│   ├── LSRW/
│   ├── BrighteningTrain/
│   ├── LOLv1_eval15/
│   ├── DICM/                  # 69张无参考跨域测试
│   └── SID_sRGB/              # 50张RAW转sRGB跨域测试
├── splits/                     # 统一划分与文件清单（固定seed生成）
├── configs/                    # 配置文件
│   ├── common.yaml             # 统一训练/测试协议
│   └── baselines/              # Baseline方法配置
├── runs/                       # 所有实验输出（按实验组织）
│   ├── A_in_domain/
│   │   ├── {Method}/          # 各方法checkpoint
│   │   ├── results/tables/    # 实验A专属表格
│   │   ├── results/plots/     # 实验A专属图表
│   │   └── logs/              # 训练日志 (带时间戳)
│   ├── B_data_eff/
│   │   ├── results/tables/
│   │   └── results/plots/
│   ├── C_zero_shot/
│   │   ├── results/tables/
│   │   └── results/metrics/
│   └── G_sid_appendix/
│       └── results/metrics/
├── results/                    # 通用结果（已迁移到runs/下）
│   ├── pred/                   # 预测图像
│   └── temp/                   # 临时文件
├── logs/                       # 全局日志
└── scripts/                    # 脚本
    ├── analyze_exp_A.py        # 生成实验A统计图表
    ├── eval_exp_B.py           # 实验B评估
    ├── train.py                # 统一训练脚本
    ├── infer.py                # 推理脚本
    ├── models/                 # 模型wrapper
    │   └── retinex_net.py      # URetinex-Net++ wrapper
    ├── traditional/            # 传统方法实现
    └── utils/
        └── logging_utils.py    # 日志工具（带时间戳）
```

## 日志命名规范

所有日志文件使用时间戳命名：
```
{name}_{YYYYMMDD}_{HHMMSS}.log

例如：
train_ours_20260312_143052.log
infer_zerodcepp_20260312_151030.log
```

使用方法：
```python
from scripts.utils.logging_utils import get_timestamped_log_path
log_path = get_timestamped_log_path("A_in_domain", "train_ours")
```

## 快速开始

### 1. 环境配置

```bash
pip install torch torchvision
pip install numpy opencv-python matplotlib pandas
pip install lpips  # 可选，用于 LPIPS 指标
pip install thop   # 可选，用于 FLOPs 计算
```

### 2. 准备数据

将数据集放入 `data/` 目录：
- LOLv2-Rea
- LSRW
- BrighteningTrain
- LOLv1_eval15

### 3. 生成数据划分

```bash
python scripts/make_splits.py --data_root data/ --output_dir splits/
```

### 4. 运行实验

一键执行所有实验：
```bash
bash scripts/run_all_experiments.sh
```

或单独运行：

```bash
# 训练
python scripts/train.py --config configs/ours/ours_lolv2.yaml

# 推理
python scripts/infer.py --ckpt <CKPT_PATH> --list splits/lolv2_rea_test.txt --out <OUT_DIR>

# 评测
python scripts/eval_metrics.py --pred <PRED_DIR> --list splits/lolv2_rea_test.txt --out results/tables/A_lolv2.csv
```

## 实验列表

| 实验组 | 名称 | 描述 |
|-------|------|------|
| A | In-domain | 同域训练测试 + LOL-eval15 外测 |
| B | Data Efficiency | 数据效率曲线 (1%-100%) |
| C | Zero-shot | 跨数据集零样本泛化 |
| D | Few-shot | 少量样本适应 (K=1,5,10,50) |
| E | RL Steps | RL 决策步数分析 |
| F | Ablation | 消融实验 |
| G | SID (RAW) | RAW 数据附录实验 |

## 方法命名规范

| 方法 | 配置前缀 |
|------|---------|
| Ours | `ours_` |
| Zero-DCE++ | `zerodcepp_` |
| SCI | `sci_` |
| ReLLIE | `rellie_` |
| LIME | 传统方法 |
| NPE | 传统方法 |

## 输出表格格式

### Table 1: In-domain
| Dataset | Method | TrainSet | PSNR | SSIM | LPIPS | NIQE | Notes |

### Table 2: Zero-shot Matrix
| SourceTrain | TargetTest | Method | PSNR | SSIM | LPIPS |

### Table 3: Few-shot
| SourceTrain | TargetAdapt | TargetTest | K | Method | PSNR | SSIM | LPIPS |

### Table 4: Ablation
| TrainSet | Variant | PSNR | SSIM | LPIPS |

### Runtime
| Method | Params(M) | FLOPs(G) | FPS(512) | Time(ms@512) | Device |

## 可视化拼图

列顺序固定为：
`Low | GT | Ours | ReLLIE | SCI | Zero-DCE++ | LIME | NPE`

```bash
python scripts/make_qual_grid.py \
    --dataset LOLv2-Rea \
    --test_list splits/lolv2_rea_test.txt \
    --cols Low,GT,Ours,ReLLIE,SCI,Zero-DCE++,LIME,NPE \
    --pred_roots pred_map.json \
    --out results/qualitative/A_LOLv2_grid.png
```

## 配置覆盖

可通过命令行覆盖配置：
```bash
python scripts/train.py \
    --config configs/ours/ours_lolv2.yaml \
    --override train.batch_size=8,train.lr=2e-4
```

## 训练预算一致性

所有模型必须满足：
```
seen_patches = batch_size × total_iters
```

默认配置：`batch_size=16, total_iters=200000`

如果 batch 减半，则 iters 翻倍。

## License

MIT
