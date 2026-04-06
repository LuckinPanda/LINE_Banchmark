# 快速参考卡片

## 📊 监控实验 A 训练进度

### 方式 1：实时监控（推荐）
```bash
cd /home/yannayanna/projects/llie_benchmark
bash scripts/monitor_exp_A.sh
```
**功能**：每 10 秒自动刷新，显示训练进程、checkpoint 状态、GPU 使用率

### 方式 2：快速查看
```bash
# 查看训练进程
ps aux | grep train.py | grep -v grep

# 查看最新 checkpoint
ls -lht runs/A_lolv1_cross_domain/*/LOLv1/seed0/*/checkpoints/*.pth | head -4

# 查看 GPU 状态
nvidia-smi

# 查看 TensorBoard 日志
tensorboard --logdir runs/A_lolv1_cross_domain --port 6006
```

---

## 🚀 执行实验

### 实验 A：跨域对比
```bash
# 训练（4 个模型，~12-24 小时）
bash scripts/run_exp_A_lolv1.sh

# 推理（5 个测试集 × 7 个方法）
bash scripts/infer_exp_A.sh

# 评估（计算 PSNR/SSIM/LPIPS/MAE）
python scripts/eval_exp_A.py --output results/pred/A_lolv1
```

### 实验 B：数据效率
```bash
# 训练（7 比例 × 4 模型 = 28 次训练，~36-72 小时）
bash scripts/run_exp_B_dataeff.sh
```

---

## 📁 输出位置

| 类型 | 路径 |
|------|------|
| 训练 checkpoint | `runs/A_lolv1_cross_domain/{Method}/LOLv1/seed0/bs16_crop256_iters200k/checkpoints/` |
| TensorBoard 日志 | `runs/A_lolv1_cross_domain/{Method}/LOLv1/seed0/bs16_crop256_iters200k/logs/` |
| 推理结果 | `results/pred/A_lolv1/{Method}/{TestSet}/` |
| 评估表格 | `results/tables/Table1_main.csv` |

**目录结构说明**：
- `seed0/` 目录下会创建参数子目录（如 `bs16_crop256_iters200k`）
- checkpoint 和 logs 在该参数子目录内

---

## 🛑 中断与恢复

### 中断训练
```bash
# 找到进程 ID
ps aux | grep train.py

# 终止进程
kill <PID>
```

### 恢复训练
```bash
python scripts/train.py \
    --config configs/baselines/zerodcepp_lolv1.yaml \
    --resume runs/A_lolv1_cross_domain/Zero-DCE++/LOLv1/seed0/bs16_crop256_iters200k/checkpoints/latest.pth
```

---

## 📈 TensorBoard 可视化

```bash
# 启动 TensorBoard
tensorboard --logdir runs/A_lolv1_cross_domain --port 6006

# 浏览器访问
# http://localhost:6006
```

---

## ✅ 检查清单

训练前：
- [ ] 数据集路径正确
- [ ] 配置文件中的 `train_list`、`val_list` 存在
- [ ] GPU 显存足够（≥8GB）
- [ ] Python 依赖已安装

训练后：
- [ ] 每个模型都有 checkpoint
- [ ] 验证集指标正常
- [ ] TensorBoard 有日志

推理前：
- [ ] 所有模型训练完成
- [ ] checkpoint 文件存在
- [ ] 测试集路径正确

评估前：
- [ ] 所有预测结果已生成
- [ ] 预测图像数量与测试集一致
- [ ] 图像格式正确（PNG，[0,255]）
