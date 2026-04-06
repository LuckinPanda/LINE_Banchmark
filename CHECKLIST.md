# LLIE Benchmark 实验执行 Checklist

**最后更新**: 2026-03-12

按顺序打勾执行：

## Step 1: 数据准备
- [x] 1.1 将数据集放入 `data/` 目录
  - [x] LOLv2-Rea (689 train + 100 test)
  - [x] LSRW
  - [x] BrighteningTrain
  - [x] LOLv1_eval15
  - [x] SID_sRGB (50张，从RAW转换)
  - [x] DICM (69张，跨域测试)
  - [x] LOLv2-Rea_unified (统一命名符号链接)
- [x] 1.2 运行 `python scripts/make_splits.py` 生成数据划分
- [x] 1.3 验证 splits/*.txt 文件可被正常读取

## Step 2: 配置验证
- [x] 2.1 检查 `configs/common.yaml` 配置
- [x] 2.2 确保所有深度模型继承 common（crop/batch/iters/aug 一致）
- [x] 2.3 确认训练预算一致性：seen_patches = batch_size × total_iters

## Step 3: 实验 A - 同域训练测试 ✅
### A-1: LOLv2-Rea
- [x] Ours 训练 (100轮)
- [x] Zero-DCE++ 训练 (100轮)
- [x] SCI 训练 (100轮)
- [x] RUAS 训练 (100轮)
- [ ] **Retinex-Net 重训练** (100轮，进行中)
- [x] 所有模型推理 + 评测

### A-2: 传统方法
- [x] Classic-Retinex (MSRCR) 推理
- [x] LIME 推理
- [x] NPE 推理
- [x] 评测完成

### A-输出
- [x] 生成 `runs/A_in_domain/results/tables/exp_A_lolv2_rea.csv`
- [x] 生成 `runs/A_in_domain/results/tables/Table_A_indomain_lolv2_summary.csv`
- [x] 生成 `runs/A_in_domain/results/plots/Fig_A_indomain_*.png` (5张图)

## Step 4: 实验 B - 数据效率 ✅
- [x] LOLv2-Rea ratio 曲线 (1/5/10/25/50/100%) - 4方法×6比例=24次训练
- [x] LSRW ratio 曲线 - 4方法×6比例=24次训练
- [x] 生成 `runs/B_data_eff/results/tables/Table_B_dataeff_lolv2.csv`
- [x] 生成 `runs/B_data_eff/results/tables/Table_B_dataeff_lsrw.csv`
- [x] 生成 `runs/B_data_eff/results/plots/B_curve_*.png` (4张图)

## Step 5: 实验 C - 跨域泛化 ✅
### C-1: DICM跨域 (无参考)
- [x] 所有方法推理 (8种方法)
- [x] NIQE指标计算
- [x] 生成 `runs/C_zero_shot/results/metrics/nref_DICM.csv`

### C-2: SID跨域
- [x] RAW → sRGB 转换 (50张)
- [x] 所有方法推理 (5种方法)
- [x] NIQE指标计算
- [x] 生成 `runs/G_sid_appendix/results/metrics/nref_SID_sRGB.csv`

### C-输出
- [x] 生成 `runs/C_zero_shot/results/tables/cross_domain_*.csv`

## Step 6: 实验 D - 少量样本适应
- [ ] 待执行

## Step 7: 实验 E - RL 步数分析
- [ ] 待执行

## Step 8: 实验 F - 消融实验
- [ ] 待执行

## Step 8: 实验 F - 消融实验
- [ ] Ours-full 训练
- [ ] Ours-w/o-RL 训练
- [ ] Ours-w/o-KeyReward 训练
- [ ] (可选) Ours-w/o-Consistency 训练
- [ ] 所有变体评测
- [ ] 生成 `results/tables/Table4_ablation.csv`
- [ ] 生成 `results/qualitative/F_ablation_grid.png`

## Step 9: 运行时效率
- [ ] 所有方法 Params 计算
- [ ] 所有方法 FLOPs 计算
- [ ] 所有方法 FPS 测试
- [ ] 生成 `results/runtime/Table_runtime.csv`

## Step 10: 结果汇总
- [ ] 运行 `python scripts/collect_results.py`
- [ ] 验证最终表格：
  - [ ] `results/tables/Table1_in_domain_final.csv`
  - [ ] `results/tables/Table2_zero_shot_final.csv`
  - [ ] `results/tables/Table3_fewshot_final.csv`
  - [ ] `results/tables/Table4_ablation_final.csv`
  - [ ] `results/runtime/Table_runtime.csv`
- [ ] 检查所有图表已生成

## Step 11: (可选) 附录实验 G - SID RAW
- [ ] SID 训练
- [ ] 生成 `results/tables/Appendix_SID.csv`
- [ ] 生成 `results/qualitative/Appendix_SID_grid.png`

---

## 注意事项

1. **训练预算一致性**：如果某模型 batch 只能用 8，则 total_iters 翻倍到 400000
2. **数据划分固定**：seed=0 生成一次后不要修改
3. **方法命名统一**：LIME, NPE, Zero-DCE++, SCI, ReLLIE, Ours
4. **可视化列顺序固定**：Low | GT | Ours | ReLLIE | SCI | Zero-DCE++ | LIME | NPE
5. **选图规则**：每个 test 集固定 8 张（4 张随机 + 4 张人工挑选）
