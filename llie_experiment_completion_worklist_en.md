# LLIE Experiment Completion and Paper Strengthening Worklist (for the Execution Agent)

## 0. Purpose of This Document

This document is intended to guide the execution agent in completing the currently missing key experiments and paper content for the LLIE project under a unified standard, so that the final paper forms a complete, reproducible, and defensible evidence chain. The objective is **not** to keep expanding the experimental scope without control, but to strengthen the paper in a targeted manner around one central question:

**Are the paper's methodological claims fully supported by evidence?**

The six tasks that must be completed are:

1. Three categories of ablations: stable proxy / RDNet structure / adaptation strategy  
2. Three-seed stability verification for 50% / 75% / 100% data ratios  
3. Failure-case analysis on LOLv2-Rea, BrighteningTrain, and SICE  
4. Completion of the SID_sRGB appendix  
5. Intermediate-result visualization  
6. Synchronization of the runtime table and the paper text  

---

## 1. General Principles

The following principles must be followed during execution.

### 1.1 Goal Principle
- Every new experiment must directly serve the paper's claims, not merely increase the number of experiments.
- Prioritize evidence gaps that reviewers are likely to question immediately.
- Every experiment must ultimately become a table, figure, or paragraph in the paper, not just a set of scattered logs.

### 1.2 Fairness Principle
- All comparison experiments must use consistent data splits, training budgets, evaluation scripts, and post-processing strategies.
- If the training protocol changes, the reason must be clearly documented, and horizontal fairness must be preserved.
- Every new experiment must record the random seed, config file, checkpoint path, and result-summary path.

### 1.3 Deliverable Principle
Each task must produce all of the following:
- Reproducible configuration files (yaml / shell / python invocation)
- Raw results (csv / json / txt / log)
- Summary tables (ready for direct use in the paper)
- Figures or image outputs when needed
- A paragraph or section draft that can be directly inserted into the paper

### 1.4 Naming Principle
Suggested new directory structure:

```text
experiments/
  completion_round/
    ablation/
    stability/
    failure_cases/
    sid_appendix/
    visualizations/
    runtime/
    paper_sync/
```

Suggested naming convention:
- Config files: `*.yaml`
- Run scripts: `run_*.sh`
- Raw results: `raw_*.csv` / `raw_*.json`
- Summary tables: `Table_*.csv`
- Figures: `Fig_*.png`
- Paper text drafts: `paper_text_*.md`

---

## 2. Overall Execution Order (Must Follow Priority)

Proceed in the following order. Do **not** launch tasks in a disorganized parallel manner.

### Highest Priority: Complete the core evidence chain first
1. Three categories of ablations
2. Three-seed stability verification
3. Failure-case analysis

### Second Priority: Improve completeness and interpretability
4. Intermediate-result visualization
5. SID_sRGB appendix completion
6. Runtime table and paper-text synchronization

Rationale:
- Ablation and stability experiments are the core evidence for whether the paper's claims truly hold.
- Failure-case analysis explains the method's weaknesses and improves credibility.
- Visualization, SID, and runtime reporting improve completeness and persuasiveness, but they are slightly less central than the main evidence chain.

---

## 3. Task 1: Three Categories of Ablation Experiments

# Objective
Verify whether the three core claims in the paper each hold independently:
- Whether the Stable Proxy genuinely improves numerical stability and cross-domain performance
- Whether the RDNet architectural design is genuinely effective
- Whether the strategy of “freezing illumination and adapting only the reflection branch” is better than alternative adaptation schemes

Without this section, the current paper can only show that the **overall method works**; it cannot show **why it works**.

---

## 3.1 Ablation A: Stable Proxy Ablation

### A1. Variants that must be compared
At minimum, run the following variants:

1. **Full model**  
   Use the complete stable proxy design.

2. **w/o stable proxy**  
   Remove the stable reflection proxy and revert to a standard reflection-recovery path.

3. **w/o clamp/truncation**  
   Remove the bounded design involving `tau`, `epsilon`, and `Pmax`, keeping only direct division or a weakly constrained version.

4. **Optional: w/o filtered input**  
   If the current `Pref` construction includes an input-filtering step, additionally test the version without filtering.

### A2. Recommended test sets
Prioritize:
- LOLv2-Rea
- SICE
- DICM

Rationale:
- These datasets are more suitable for exposing cross-domain behavior and dark-region numerical instability.
- It is unnecessary to run all test sets first; start with the most representative cross-domain sets.

### A3. Metrics to track
- PSNR
- SSIM
- LPIPS
- MAE
- NIQE (if the dataset supports no-reference evaluation)

### A4. Qualitative figures that must be saved
For each variant, save at least:
- Input image
- Output image
- Zoomed-in dark-region crop
- `Pref` visualization if convenient

### A5. Questions that the analysis must answer
The final analysis text must clearly answer:
- Whether the stable proxy reduces noise amplification in dark regions
- Whether clamp/truncation improves cross-domain stability
- Whether the gains mainly appear in perceptual metrics, no-reference metrics, or paired metrics

### A6. Final deliverables
- `Table_Ablation_StableProxy.csv`
- `Fig_Ablation_StableProxy_*.png`
- `paper_text_ablation_stable_proxy.md`

### A7. Acceptance criteria
- At least 3 variants completed
- Results on at least 2 representative datasets
- Quantitative table + qualitative figures + written analysis
- Enough evidence to directly support the paper's “stable reflection proxy” contribution

---

## 3.2 Ablation B: RDNet Structure Ablation

### B1. Variants that must be compared
At minimum, run the following variants:

1. **Full RDNet**
2. **w/o rotation branch**  
   Remove the rotation-enhanced branch.
3. **w/o illumination condition**  
   Remove `Le` from the input and use only `Pref`.
4. **direct restore instead of residual correction**  
   Predict the restored reflectance directly instead of predicting residual correction.
5. **Optional: w/o fusion gate**  
   Remove gated fusion and replace it with simple concatenation or summation.

### B2. Recommended test sets
Prioritize:
- LOLv1-eval15 (to demonstrate effectiveness on the source-domain-like set)
- LOLv2-Rea or SICE (to demonstrate cross-domain effectiveness)

### B3. Key observations
Focus on the following:
- After removing the rotation branch, do directional textures, edges, and fine structures degrade?
- After removing the illumination condition, does local restoration in bright/dark regions worsen?
- After switching to direct restoration, does the output become less stable or show more artifacts?

### B4. Qualitative figure requirements
Choose images containing:
- Fine-texture regions
- Edge-structure regions
- Dark regions mixed with noise

### B5. Final deliverables
- `Table_Ablation_RDNet.csv`
- `Fig_Ablation_RDNet_*.png`
- `paper_text_ablation_rdnet.md`

### B6. Acceptance criteria
- At least 4 variants completed
- Results on at least 2 datasets
- The analysis must correspond item by item to the RDNet design motivations

---

## 3.3 Ablation C: Adaptation Strategy Ablation

### C1. Variants that must be compared
At minimum, run:

1. **Zero-shot**  
   No target-domain adaptation.
2. **Adapt RDNet only**  
   Freeze illumination and adapt only the reflection-recovery branch.
3. **Adapt illumination only**  
   Freeze RDNet and update only the illumination path.
4. **Adapt all**  
   Adapt the full network.

### C2. Recommended test sets
Prioritize:
- LOLv2-Rea
- SICE
- DICM

### C3. Phenomena to inspect
Special attention must be paid to:
- Brightness drift
- Color shift
- Residual noise
- Structural loss
- Changes in no-reference naturalness

### C4. Intermediate evidence to save
If implementation cost allows, additionally save:
- Illumination-map comparisons
- Output brightness histograms
- Simple color-distribution statistics

### C5. Questions that must be answered
- Why is “adapt RDNet only” better than “adapt all” or “adapt illumination only”?
- Even if it is not absolutely best on every metric, is it more stable in terms of stability, generalization, or color consistency?

### C6. Final deliverables
- `Table_Ablation_Adaptation.csv`
- `Fig_Ablation_Adaptation_*.png`
- `paper_text_ablation_adaptation.md`

### C7. Acceptance criteria
- All 4 adaptation variants completed
- At least one quantitative comparison and one qualitative comparison
- The result must support the paper's “freeze illumination branch” claim

---

## 4. Task 2: Three-Seed Stability Verification for 50% / 75% / 100%

# Objective
Verify whether the current data-efficiency phenomenon—“75% performs best while 100% drops back”—is genuinely stable rather than accidental.

---

## 4.1 Why this must be done
Current observation:
- 75% performs best on LOLv2-Rea
- 100% is lower than 75%

This result is likely to attract questions such as:
- Is training unstable?
- Is this a seed-specific accident?
- Is this source-domain overfitting?
- Is this caused by checkpoint selection?

Without a three-seed experiment, the phenomenon will be difficult to explain convincingly.

---

## 4.2 Execution plan

### Re-run only the following data ratios:
- 50%
- 75%
- 100%

### For each ratio, run the following random seeds:
- seed 0
- seed 1
- seed 2

### Recommended test sets
At minimum:
- LOLv2-Rea

If resources allow, also add:
- LSRW
- BrighteningTrain

### Training rules that must be unified
- Same epoch budget
- Same data augmentation
- Same batch size
- Same best-checkpoint saving rule
- Same evaluation script

---

## 4.3 What must be saved

### Quantitative results
For each ratio, save:
- Results for each seed
- mean ± std

### Training-process evidence
Save at least:
- Train-loss curves
- Validation-metric curves (if available)
- Comparison between best checkpoint and last checkpoint

### Recommended tables
Add:
- `Table_DataEff_Seeds.csv`
- `Table_DataEff_MeanStd.csv`

### Recommended figures
Add:
- `Fig_DataEff_MeanStd.png`
- `Fig_DataEff_Curves_75_vs_100.png`

---

## 4.4 Required analysis
The final analysis must answer:
- Whether 75% > 100% is statistically stable
- If std is large, conclude that the issue is training fluctuation; do not force an interpretation as a general law
- If std is small and 75% remains consistently better, then further explain:
  - Whether full-data training overfits the source-domain distribution more easily
  - Whether the current training budget is insufficient for full-data training
  - Whether full-data training introduces a more complex distribution that hurts cross-domain generalization

---

## 4.5 Final deliverables
- `Table_DataEff_Seeds.csv`
- `Table_DataEff_MeanStd.csv`
- `Fig_DataEff_MeanStd.png`
- `paper_text_dataeff_stability.md`

### Acceptance criteria
- All 3 ratios × 3 seeds completed
- Results can be aggregated into mean ± std
- At least one trend figure produced
- A clear conclusion on the “75% > 100%” phenomenon, not just a description

---

## 5. Task 3: Failure-Case Analysis

# Objective
Explain the weaknesses of the current method instead of showing only best-case results. This task is meant to improve the paper's credibility and persuasiveness.

Target datasets:
- LOLv2-Rea
- BrighteningTrain
- SICE

Rationale:
- These are exactly the datasets where Ours does not fully dominate the competitors or where the metrics are split.

---

## 5.1 Image-selection principle
Select 3–5 images from each dataset, for approximately 9–15 cases in total.

Selected cases must cover:
- Cases where Ours is clearly worse than the strongest competitor
- Cases where Ours has better metrics but not necessarily better visual quality
- Cases where Ours shows color shift / residual noise / oversmoothing / insufficient brightness / unstable highlights

Do **not** select only images favorable to the method.

---

## 5.2 Comparison targets
Each case should show at least:
- Input
- Ours
- Strongest competitor (the best-performing method on that dataset)
- GT (if available)

Suggested emphasis:
- LOLv2-Rea: mainly compare against Classic-Retinex and Zero-DCE++
- BrighteningTrain: mainly compare against Zero-DCE++
- SICE: mainly compare against Zero-DCE++ and Classic-Retinex

---

## 5.3 Analysis dimensions
For each image, describe at least:
- Whether brightness is sufficient
- Whether dark-region noise remains
- Whether colors shift
- Whether textures are oversmoothed
- Whether bright regions are overexposed
- Whether structural edges are preserved

In the final writeup, categorize cases by phenomenon instead of writing an image-by-image narrative.

Suggested categories:
1. Insufficient brightness caused by real-domain exposure-distribution shift
2. Inadequate detail recovery under complex noise
3. Insufficient color consistency in some natural scenes
4. Better structure preservation at the cost of some pixel-level fidelity

---

## 5.4 Output requirements
### Image outputs
- `Fig_Failure_LOLv2Rea_*.png`
- `Fig_Failure_BrighteningTrain_*.png`
- `Fig_Failure_SICE_*.png`

### Table output (optional)
For each case, record:
- Image name
- Main failure phenomenon
- Strongest competitor
- Short conclusion

Example:
- `Table_FailureCases.csv`

### Text output
- `paper_text_failure_cases.md`

---

## 5.5 Acceptance criteria
- All three datasets have cases
- At least 3 cases per dataset
- The analysis must identify explicit failure types rather than saying “looks slightly worse”
- The results must support a “limitation analysis” paragraph in the discussion section

---

## 6. Task 4: SID_sRGB Appendix Completion

# Objective
Upgrade SID_sRGB from “mentioned in the experimental design but not fully supported in the paper” to a proper appendix experiment.

---

## 6.1 Role of this task
This part is not the core of the main results, but it serves two purposes:
- Demonstrate the method's generalization potential under more extreme low-light conditions
- Avoid a mismatch where the paper mentions a dataset but does not provide supporting evidence

---

## 6.2 Minimum completion standard
Complete at least one of the following:

### Option A: Qualitative appendix
- Select several SID_sRGB samples
- Show Input / Ours / baseline / GT (if available)
- Provide short analysis

### Option B: Lightweight quantitative + qualitative appendix
- Report a small amount of quantitative evaluation (if the pipeline is available)
- Add qualitative figures

Option B is preferred, but if the cost is too high, complete Option A first.

---

## 6.3 Recommended comparison targets
It is unnecessary to rerun all baselines.
Prioritize:
- Ours
- Zero-DCE++
- Classic-Retinex
- Optionally Retinex-Net

Rationale:
- One strong deep baseline
- One traditional baseline
- One Retinex-family baseline

---

## 6.4 Analysis focus
Focus on:
- Whether severe noise amplification appears in extreme dark scenes
- Whether color recovery remains natural
- Whether the output becomes globally gray, yellow, or overexposed
- Whether details are washed out

---

## 6.5 Final deliverables
- `Fig_Appendix_SID_Qualitative_*.png`
- `Table_Appendix_SID.csv` (if quantitative results are available)
- `paper_text_sid_appendix.md`

### Acceptance criteria
- At least a coherent set of qualitative figures
- If quantitative results are provided, the metrics and protocol must be described clearly
- The appendix should contain an independent subsection for SID_sRGB

---

## 7. Task 5: Intermediate-Result Visualization

# Objective
Use the advantage of the method's explicit staged pipeline to show that the model is not a black box and that it produces interpretable intermediate representations.

This is one of the most effective ways to improve the paper's persuasiveness.

---

## 7.1 Intermediate quantities that must be visualized
At minimum, visualize:
- Input low-light image `I`
- Illumination map `L_T`
- Enhanced illumination `L_e`
- Stable reflection proxy `P_ref`
- Residual correction `Delta`
- Final output `I_hat`

If `Delta` is difficult to interpret directly, use a normalized heatmap.

---

## 7.2 Image-selection principle
Choose 4–6 representative images:
- Extremely dark images
- Noisy images
- Texture-rich images
- Color-complex images
- It is also acceptable to include 1–2 images from the failure-case analysis

---

## 7.3 Presentation format
Recommended layout: one figure with multiple columns:
- Input | `L_T` | `L_e` | `P_ref` | `Delta` | Output

If page space is limited:
- Put 1–2 representative figures in the main paper
- Put the rest in the appendix

---

## 7.4 Analysis focus
For each intermediate quantity, the written analysis should explain its functional role in the method:
- `L_T`: whether it is smooth and whether it captures the illumination distribution
- `L_e`: whether it performs reasonable brightening
- `P_ref`: whether it mitigates the explosion caused by direct division in dark regions
- `Delta`: where corrections are concentrated and whether they mainly target noise/artifact regions

---

## 7.5 Final deliverables
- `Fig_Visualization_Pipeline_*.png`
- `paper_text_visualization.md`

### Acceptance criteria
- At least 4 full-pipeline visualizations completed
- Clear and consistent labels in all figures
- Analysis text ready to be inserted into the interpretability or experimental-analysis section

---

## 8. Task 6: Runtime Table and Paper-Text Synchronization

# Objective
Formally incorporate the existing runtime results into the paper so that the efficiency analysis is complete and the paper text is consistent with the experimental assets.

---

## 8.1 First inspect the existing runtime assets
The agent should first confirm that the following are already available:
- Params
- FLOPs
- FPS
- Latency (ms)
- Input size used for statistics
- Hardware information

If any critical metadata is missing, record it first before editing the paper.

---

## 8.2 Unify the measurement protocol
All methods must use the same setting:
- batch size = 1
- fixed input resolution (recommend explicitly using 512, or whatever the current paper uses)
- same device
- warmup count clearly stated
- number of averaged runs clearly stated
- latency and FPS must correspond to each other

---

## 8.3 Recommended table format
Create:
- `Table_Runtime.csv`

Suggested columns:
- Method
- Params (M)
- FLOPs (G)
- Latency (ms)
- FPS
- Input Size
- Device

---

## 8.4 Paper-text synchronization tasks
The agent must update the following parts of the paper one by one:

### (1) Implementation details section
- State the runtime test platform
- State the measurement protocol

### (2) Experimental results section
- Add a short efficiency-analysis paragraph
- Point out that Ours has a small parameter count, but is not necessarily the fastest
- Explain the difference relative to lightweight methods such as RUAS

### (3) Remove outdated statements
If the draft still contains text such as:
- “Runtime JSON has not been saved, so runtime results are not reported”
- “The data-efficiency table will be added later”

These must be deleted or replaced with the latest content.

---

## 8.5 Final deliverables
- `Table_Runtime.csv`
- `paper_text_runtime.md`
- `paper_sync_checklist.md`

### Acceptance criteria
- Runtime table can be inserted directly into the paper
- No outdated statement in the text contradicts current experimental assets
- Efficiency analysis is concise but complete

---

## 9. Global Paper Synchronization Checklist (Must Be Executed)

After all tasks are finished, perform one full paper-synchronization check and confirm the following item by item.

### 9.1 Result-consistency check
- Table values are consistent with the csv files
- Figure numbers match figure files
- Dataset names are spelled consistently
- Method names are unified (e.g., Zero-DCE++, Classic-Retinex)

### 9.2 Logic-consistency check
- Every contribution claimed in the introduction has matching evidence in the experiments
- Every key module described in the method section appears in the ablation experiments
- The discussion section explains the current weaknesses
- The conclusion does not exaggerate to “best on all datasets”

### 9.3 Appendix-consistency check
- SID_sRGB has been completed
- Extra visualization figures are numbered
- Failure cases correspond to the discussion in the main text

### 9.4 Cleanup of outdated content
Delete or replace:
- Placeholder statements
- Outdated table references
- Experimental descriptions that are no longer valid
- Text inconsistent with the latest benchmark assets

---

## 10. Recommended Final Deliverable List

At minimum, the agent should deliver the following files:

```text
experiments/completion_round/
  ablation/
    Table_Ablation_StableProxy.csv
    Table_Ablation_RDNet.csv
    Table_Ablation_Adaptation.csv
    Fig_Ablation_*.png
    paper_text_ablation_*.md

  stability/
    Table_DataEff_Seeds.csv
    Table_DataEff_MeanStd.csv
    Fig_DataEff_*.png
    paper_text_dataeff_stability.md

  failure_cases/
    Fig_Failure_*.png
    Table_FailureCases.csv
    paper_text_failure_cases.md

  sid_appendix/
    Fig_Appendix_SID_*.png
    Table_Appendix_SID.csv
    paper_text_sid_appendix.md

  visualizations/
    Fig_Visualization_Pipeline_*.png
    paper_text_visualization.md

  runtime/
    Table_Runtime.csv
    paper_text_runtime.md

  paper_sync/
    paper_sync_checklist.md
    revised_paper_sections.md
```

---

## 11. Recommended Execution Rhythm (Very Important)

To avoid rework, the agent should proceed as follows:

### Stage 1: Build the smallest complete loop first
First complete:
- Stable proxy ablation
- Adaptation-strategy ablation
- Three-seed data-efficiency verification

After these are done, generate a first-round summary immediately. Do not wait until all tasks are finished.

### Stage 2: Strengthen the evidence
Then continue with:
- RDNet structure ablation
- Failure-case analysis
- Intermediate-result visualization

### Stage 3: Complete the paper
Finally complete:
- SID_sRGB appendix
- Runtime synchronization
- Unified paper revision

---

## 12. Execution Requirements for the Agent

### Must do
- After completing each task, immediately produce tables / figures / text; do not keep only logs
- Do not change the definition of the main method on your own
- Do not switch to unfair settings in order to obtain better results
- Preserve failed results as well

### Must not do
- Do not keep expanding the number of baselines indefinitely
- Do not introduce large new model modifications unless explicitly requested by the user
- Do not provide only quantitative results without analysis
- Do not provide only figures without reproducibility records

---

## 13. Final Goal (The Agent Must Understand This)

The objective is not simply to “run a few more experiments,” but to raise the paper to the following state:

1. **Each contribution is evidenced**: every main claim is supported by ablation  
2. **Observed phenomena are explainable**: effects such as 75% > 100% have a statistical conclusion  
3. **Weaknesses are not avoided**: failure cases define the method boundary  
4. **The method is interpretable**: intermediate results show the pipeline is meaningful  
5. **The paper is synchronized**: the text is fully consistent with the latest experimental assets  

Only after reaching these five conditions can the current LLIE project move from “many experiments have been run” to “the argument is truly complete.”
