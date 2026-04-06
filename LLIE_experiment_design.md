# 低光图像增强 Baseline Comparison 实验设计指导（最终版）

> 目标：在**统一的数据划分与训练/推理协议**下，对 4 个深度学习模型 + 3 个传统方法进行系统对比；训练使用 **LOLv1**，测试覆盖多个外部数据集；评测指标为 **PSNR / SSIM / LPIPS / MAE**。  
> 本文档用于指导助手执行实验与产出论文级表格/图像。

---

## 1. 对比方法（Baselines）

### 1.1 深度学习（4个）
1. **Zero-DCE++**
2. **SCI**
3. **RUAS**
4. **Retinex-Net**（监督式配对训练的经典方法）

> 备注（写进论文更稳妥）：Retinex-Net 原始设定为**监督式配对训练**；Zero-DCE++ / SCI / RUAS 常见设定为**reference-free / 自监督（不依赖配对GT训练）**。  
> 你的实验可以采用“各方法按其论文/官方实现的默认训练范式”，但需要在表格中明确标注 **(Supervised / Reference-free)**，避免被质疑不公平。

### 1.2 传统方法（3个）
1. **LIME**
2. **NPE**
3. **Classic-Retinex**（传统 Retinex 变体/实现）

> 传统方法无需训练：直接对测试集推理输出。

---

## 2. 数据集与使用方式

### 2.1 训练集（仅一个）
- **LOLv1**  
  - 使用 485 张训练对（low/normal）作为训练数据（你当前表述中“只有 485 张图”，按常见划分理解为训练集规模为 485）。
  - 如果你有独立的 LOLv1 eval15（15 张）测试对：**只用于测试**，不参与训练与调参。

### 2.2 测试集（跨数据集测试）
- **BrighteningTrain**（建议使用其 test split；若无官方 split，固定 80/10/10 切分并记录 seed）
- **DICM**
- **LOLv2-Rea**
- **LSRW**
- **llie_benchmark/data/SID_sRGB**（SID 转 sRGB 版本）

> 重要提醒：  
> - 若某测试集**没有配对GT**（常见情况：DICM 可能无GT），则**无法计算 PSNR/SSIM/LPIPS/MAE**。  
>   - 方案A（推荐）：该数据集只做**定性可视化**与无参考指标（如 NIQE/BRISQUE），并在论文中注明。  
>   - 方案B：如果你手上确实有 DICM 的配对GT版本，则按配对评测执行即可。  
> 本文档按“若存在GT则计算四项指标”的执行逻辑编排，助手执行前应确认每个测试集是否提供 GT。

---

## 3. 统一训练/推理协议（确保可比性）

### 3.1 通用输入输出约定
- 输入/输出色彩空间：**sRGB**
- 像素范围：**[0,1]**（或 [0,255]，但所有模型与指标必须一致；推荐统一为 [0,1]）
- 输出裁剪：推理输出 clip 到 [0,1]

### 3.2 数据增强（训练阶段，深度方法统一）
- random horizontal flip
- random vertical flip
- random rotate 0/90/180/270
- 不使用 color jitter（避免改变低光分布导致比较不稳）

### 3.3 训练预算统一（深度方法）
- 统一以 **total_iters**（或 epochs 等价）对齐训练预算  
- 若某模型 batch size 受限，则保证 **seen_patches = batch_size × total_iters** 对齐（batch 减半 → iters 翻倍）

建议默认设置（可按显存调整，但需统一规则）：
- crop size：256×256
- batch size：16（不足可 8/4）
- total iters：200k（或你现有工程里的“正式训练量”）
- 使用 val 集进行 best checkpoint 选择（禁止用任何 test 调参）

---

## 4. 评测指标定义与计算约定（必须统一）

对**有GT的测试集**，统一计算：
1. **PSNR**（dB）
2. **SSIM**
3. **LPIPS**（建议指定 backbone，例如 Alex/VGG；全实验保持一致）
4. **MAE**（Mean Absolute Error）

### 4.1 MAE 约定（建议）
- 在 RGB 三通道上计算：  
  - `MAE = mean(|pred - gt|)`，其中 pred/gt 在 [0,1]  
- 先逐图计算，再对数据集取平均（避免分辨率差异带来权重偏置）

### 4.2 LPIPS 约定（避免“实现差异”）
- 固定一个实现与 backbone（如 lpips==0.1.4 + AlexNet）  
- 输入归一化按该实现要求执行（常见是 [-1,1]），并确保所有方法一致

---

## 5. 实验任务列表（你当前项目的“最终任务重设定”）

### 实验 A：主表 Baseline Comparison（Train on LOLv1 → Test on 多数据集）
**目的**：展示在训练域与跨域测试上的整体性能。

**训练**：
- 在 LOLv1（485 train）上分别训练 4 个深度模型：Zero-DCE++ / SCI / RUAS / Retinex-Net  
- 保存 `best.pth`（基于 val 选择）与 `final.pth`
训练轮次150轮，公平对比

**测试**：
对每个训练好的模型（+ 3 个传统方法）在下列测试集推理并评测（若存在GT）：
- BrighteningTrain
- DICM
- LOLv2-Rea
- LSRW
- SID_sRGB（llie_benchmark/data/SID_sRGB）

**输出**：
- `Table-1`：每个测试集一张对比表（或合并成一张大表：Dataset×Method）
- `Qualitative-1`：每个测试集固定 6–8 张图的拼图（低光/GT/各方法）

---

### 实验 B：数据效率（Data Efficiency，按比例子集训练）
**目的**：证明在训练数据减少时，你的方法（或你关注的模型）表现更稳/更省数据。

> 你已指定：比例不从 1% 开始，而从 15% 起。

**子集比例**（基于 LOLv1 485 训练对）：
- 15%, 20%, 30%, 50%, 75%, 80%, 100%

对应样本数（向下取整，建议固定到具体数量并写入 split 文件名）：
- 15% → 72（485×0.15=72.75）
- 20% → 97
- 30% → 145
- 50% → 242
- 75% → 363
- 80% → 388
- 100% → 485

> 执行要求：  
> - 每个比例使用**固定随机种子 seed=0**抽样，并保存清单（txt）以保证可复现。  
> - val 集建议固定不变（例如从完整训练集另抽固定 5% 做 val），避免“比例越小 val 也越小”造成不稳定。

**训练**：
- 对每个比例分别训练 4 个深度模型（至少训练你最关注的模型；若算力紧张可先做 2–3 个，再补齐）
- 训练预算对齐规则同 3.3

**测试**：
- 推荐主测试集：LOLv2-Rea / LSRW / BrighteningTrain（更能体现跨域与规模差异）
- 可选补充：SID_sRGB（若你希望强调极端域）

**输出**：
- `Figure-B1`：指标 vs 训练比例（每个测试集一张曲线，或同图多曲线）
- `Table-B`：每个比例的数值表（便于论文/附录）

---

### 实验 C：跨数据集泛化（Zero-shot）
**目的**：固定训练域（LOLv1），比较各方法在不同目标域的掉点幅度，体现 generalization。

**执行**：
- 直接复用实验 A 的 LOLv1 训练权重
- 在所有目标测试集上评测
- 计算相对 drop（若你把 LOLv1 test 也纳入，则可对比 in-domain vs cross-domain）

**输出**：
- `Figure-C1`：不同测试集上的性能柱状图
- `Figure-C2`：相对 drop 柱状图（更直观）

---

## 6. 运行效率（建议作为附表）
为每个深度模型统计：
- Params（M）
- FLOPs（G）或 MACs（G）
- FPS 或 ms（固定输入分辨率，如 512×512）

输出：
- `Table-Runtime`

---

## 7. 产出物清单（助手最终交付）
1. `results/tables/Table1_main.csv`（主对比总表：Dataset×Method×指标）
2. `results/tables/TableB_dataeff.csv`（数据效率表：Ratio×Method×TestSet×指标）
3. `results/tables/TableRuntime.csv`
4. `results/plots/FigureB_ratio_curves_*.png`[text](configs)
5. `results/plots/FigureC_generalization_*.png`
6. `results/qualitative/{dataset}_grid.png`（每个测试集至少一张）

---

## 8. 结果表字段（统一 CSV 字段名）
建议统一如下字段，便于自动汇总：
- `TrainSet`（固定 LOLv1）
- `TrainRatio`（仅实验B；实验A填 1.0）
- `TestSet`
- `Method`
- `PSNR`
- `SSIM`
- `LPIPS`
- `MAE`
- `Seed`
- `Notes`（Supervised/Reference-free/Traditional）

---

## 9. 风险点与检查清单（执行前必须确认）
1. **DICM 是否有 GT**：没有 GT 就不要输出 PSNR/SSIM/LPIPS/MAE（否则指标无意义）。  
2. **SID_sRGB 的 GT 路径是否一致**：short/long 对应关系必须正确。  
3. **Retinex-Net 训练是否使用 GT**：若是监督训练，表格中必须标注，避免“监督信息不一致”的质疑。  
4. **LPIPS 实现与输入归一化**：固定版本与 backbone，全流程一致。  
5. **所有模型推理输出范围一致**：clip 到 [0,1] 后再算指标。

---

## 10. 推荐的论文描述模板（可直接引用）
> “We train four deep enhancement models (Zero-DCE++, SCI, RUAS, Retinex-Net) on LOLv1 and evaluate on multiple datasets including BrighteningTrain, DICM, LOLv2-Rea, LSRW, and SID_sRGB. Classical enhancement methods (LIME, NPE, Classic-Retinex) are included as non-learning baselines. For datasets with paired references, we report PSNR, SSIM, LPIPS, and MAE. We further study data efficiency by training on LOLv1 subsets (15%, 20%, 30%, 50%, 75%, 80%, 100%) with fixed sampling seed.”
