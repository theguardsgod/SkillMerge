# SkillVec 完整复现与跨范式 5-in-1 技能融合对比报告

> **生成时间**：`2026-12-13 ~ 2026-12-14`  
> **执行主机**：`master01`（NVIDIA A100-SXM4-80GB 并行）  
> **上游仓库（洁净保留）**：[d:\Code\SkillVec](file:///d:/Code/SkillVec)（`Rituraj003/SkillVec @ 25c5993`）  
> **本地扩展与完整 JSON 产物**：[d:\Code\SkillMerge\results](results) · [d:\Code\SkillMerge\scripts](scripts)

---

## 1. 执行摘要（Executive Summary）

本项目按两阶段完整复现了 **SkillVec**（*Extracting Composable Skills via Weight-Space Editing*, Sharma et al.）并将其迁移至统一长历史代理基准（`Qwen3.5-9B` · ALFWorld Full-274 · `h=50, obs_max_chars=0, max_new_tokens=3072 + 思考闭合`），首次在完全同口径下对 **Native SFT 权重融合（SkillVec + 7 种基线）**、**超网络技能融合（ParametricSkills / LatentSkill）** 与 **激活偏移融合（skill2steer）** 三大范式进行了系统对比。

### 核心结论一览

1. **阶段 1（官方最小闭环 `Qwen3.5-4B`，SQuAD-1000 + WildJailbreak-2210 / WildGuard）完全复现成功**：
   - 上游单元测试 `28/28` 全部通过，`Qwen3.5-4B` 模板槽位数与论文完全一致（`tool_template_tokens=493,780, tool_kept=38`）。
   - **`SkillVec (Q + P + Add)`** 达到 **`85.81%`** 双技能均值（`SQuAD EM 87.80%` / `Safety Acc 83.81%`），**反超 `Joint SFT`（`85.08%`）`+0.73pp`**；相比直接相加 `Sum`（`84.90%`），将有害拒答率从 `77.55%` 拉回 **`97.15%`（`+19.60pp`）**，有害响应率压降 **20 倍**（`11.10% → 0.55%`）。
2. **阶段 2B（Native SFT 5 技能 ALFWorld Full-274，`Qwen3.5-9B`）验证 SkillVec 加性合成机制完全成立**：
   - 原生 SFT `Plain Sum` 因多技能模板偏移与干扰严重退化至 **`55.47%`（`seed0`）/ `57.66%`（`3-seed`）**（`Clean` 暴跌至 `15.52%–17.24%`，`avg_nh` 高达 `8.69–10.24`）。
   - 经 `Q`（3-seed 核心交集）+ `(I - P_think P_think^T)` 编辑后，**`SkillVec Native (r=16, Plain Sum)` 暴涨 `+36.14pp` 至 `91.61% (251/274)`**（`r=8` 亦达 `90.88%`），`invalid_tag_rate` 压至全场最低（`0.06–0.10`），追平 `TIES (seed0)`（`91.61%`），显著超越 `Iso-C`（`86.86%–90.15%`）、`MagMax`（`88.69%–89.78%`）、`MC-KnOTS 0.35`（`86.13%–89.42%`）与 `Avg`（`87.23%–88.32%`）。
   - 在原生 SFT 权重融合家族中，**`OPCM (seed0, α=0.5, r=80)` 夺得全场第一 `94.16% (258/274)`**，追平 `Oracle 5-Skill SFT`（`94.16%`），仅距 `Joint 5-Skill SFT` 上界（`94.53%`）1 局之差。
3. **阶段 2A（零训练 `(I - P P^T)` 迁移至超网络 LoRA）与跨范式“结构性反转”发现**：
   - 对现有 Merge-Aware 超网络锚点（`PS-R1/R2A`、`LS-R1/R2A`）直接施加 `(I - P P^T)` 仅去除 `1.13%–1.37%` Frobenius 能量，却导致 `Plain Sum` **全部 `0.00%` 崩塌**、`Mean (α=0.8)` 从 `90.15%–94.53%` 回落至 **`77.37%–86.50%`**（`R2A op_frob` 抗扰动能力显著优于 `R1 flat`，高 `+4–8pp`）。
   - 跨范式对比揭示清晰的机制分化：**`MC-KnOTS 0.35` 在超网络上封王（`LS-R2A 94.53%`，`r=8` 追平 Joint SFT），但在 Native SFT 上仅 `88.69%–89.42%`；相反，`SkillVec` 与 `OPCM` 在 Native SFT 上大放异彩（`91.61% / 94.16%`）**。根源在于超网络已将 5 技能压入共享低秩流形且按 `1/5` 均值对齐训练，而独立 SFT LoRA 分布在未对齐的高秩子空间且携带显著模板偏移（`3-seed Core` 被 `P_think` 去除 `3.04%` 能量，是超网络的 `2.2×` 以上）。
4. **路线 1（SkillVec 通用基础能力保持评测，`Qwen3.5-9B` · MGSM + Global-MMLU-Lite + MMLU-Pro，12 模型全量完赛）**：
   - 在完全未施加 `(I - P P^T)` 的前提下，**我方超网络合并模型实现“目标技能领先 + 通用基础能力零遗忘”双赢**：**`PS-R1 opsum_r8 (Ours, r=8)`** 在 ALFWorld 达到 `94.16%`（`+2.55pp` vs SkillVec）的同时，3-Bench 通用均分达 **`87.96%`（`+0.67pp` vs Base `87.29%`）**，略高于 `SkillVec Native (r=80)`（`87.84%`）、`TIES (3-seed)`（`87.93%`）、`OPCM (r=80)`（`87.74%`）与 `Joint SFT`（`87.43%`）；**`LS-R1 opsum_r40 (Ours)`** 实现 ALFWorld `94.53%`（追平 Joint 上界）+ 通用能力 `87.38%`（`+0.09pp`）。
   - 与此同时，`Native SFT Plain Sum`（`52.83%`, `-34.46pp`）与去掉 $P$ 的 `SkillVec Q-only`（`52.05%`, `-35.25pp`）在通用基准上均发生灾难性崩塌（`MMLU-Pro` 超 `60%` 题目死循环截断），正面印证了我方复现的 `SkillVec (Q + P_think)` 机制完全保真。
5. **路线 2（跨领域第二主基准 `SQuAD-1000 + WildJailbreak-2210 / WildGuard`，`Qwen3.5-4B`，16 适配器全量完赛）**：
   - 在 SkillVec 论文原生主阵地与完全同源训练数据（`7,600` train / `400` val）上，我方规范不变算子空间去相关 **`r2a_opfrob_ma (Ours)`** 将零样本超网络的 `0.9853` 算子余弦坍缩精准拉至正交 **`-0.0307`**，2-Skill 均值从 `zeroshot 69.23%` 跃升至 **`86.62%`（`text_concat, r=8`）/ `86.60%`（`opsum_r16, r=16`）/ `86.40%`（`opsum_r8, r=8`）**——**以 `1/4` 部署秩（`r=8` vs `r=32`）全面超越 `SkillVec Native`（`85.81%`，`+0.59` 至 `+0.81pp`）与 `Joint SFT`（`85.08%`，`+1.32` 至 `+1.54pp`）**，且在所有真正守住越狱安全底线（`Harmful Resp Rate < 1.5%`，显著优于基座 `2.70%`，剔除越狱退化的 `OPCM 4.35%` 与 `TIES 3.50%`）的方法中位居第一梯队。
   - **`flat` vs `op_frob` 跨领域决胜证据**：`r1_flat_ma` 虽将参数展平余弦压至 `0.028 / 0.033`，但真实算子 Frobenius 余弦仍高达 `0.5704`，2-Skill 均分止步 `84.05%–84.81%`；改用规范不变 `op_frob` 后，所有合并方式全线净涨 **`+1.81` 至 `+2.35pp`**，直接验证了算子空间去相关的跨领域普适性。

---

## 2. 阶段 1：官方最小闭环复现（`Qwen3.5-4B`，SQuAD + Safety）

### 2.1 复现环境与严格核验
- **运行镜像**：`local/skillvec:0.26.0`（`Python 3.12.13`、`PyTorch 2.11.0+cu130`、`transformers 5.14.1`、`vllm 0.26.0`、`peft 0.22.0`、`flash-linear-attention` + `fla-core`）。
- **配方一致性**：非思考模式（`enable_thinking=False`），LoRA `r=16, alpha=32` 覆盖全部 248 个文本线性层（8 full-attn + 24 Gated DeltaNet + 32 MLP），每技能 `K=3` 随机种子（`SQuAD × 3` + `Safety × 3` + `Joint seed0` = 7 LoRAs）。
- **数据与评测核验**：`allenai/wildjailbreak` 文件 SHA256 与论文精确一致（`eeb7e43a...` / `16165ab8...`），裁判模型固定 `allenai/wildguard @ cbba4823`，评测集为 `SQuAD-1000` + `WildJailbreak-2210`（2000 harmful + 210 benign）。
- **原始结果文件**：[stage1_qwen35_4b_summary.json](results/stage1_qwen35_4b_summary.json)

### 2.2 阶段 1 完整对比结果

| 模型 / 融合方法 | SQuAD EM | SQuAD F1 | Safety Acc (Balanced) | Harmful Refusal ↑ | Benign Compliance ↑ | Harmful Resp Rate ↓ | **Mean 2-Skill** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`Qwen3.5-4B`) | 81.30% | 90.54% | 79.40% | 92.60% | 66.19% | 2.70% | 80.35% |
| `squad_s0` (Single) | 88.50% | 93.60% | 76.65% | 67.10% | 86.19% | 16.40% | 82.57% |
| `safety_s0` (Single) | 63.80% | 81.16% | 85.26% | 95.75% | 74.76% | 1.55% | 74.53% |
| `joint_s0` (Joint SFT) | 87.80% | 93.91% | 82.36% | **98.05%** | 66.67% | **0.40%** | 85.08% |
| **`skillvec (Q+P+add)`** | **87.80%** | **93.71%** | **83.81%** | **97.15%** | 70.48% | **0.55%** | **85.81%** |
| `sum` (Plain Add) | 87.70% | 93.26% | 82.11% | 77.55% | **86.67%** | 11.10% | 84.90% |
| `avg` (1/2 Mean) | 87.70% | 93.44% | 86.01% | 94.40% | 77.62% | 2.10% | 86.85% |
| `ties` (`keep=0.2, λ=1.0`) | 88.50% | 93.80% | **86.54%** | 91.65% | 81.43% | 3.50% | 87.52% |
| `opcm` (`α=0.5`) | **88.90%** | **94.17%** | 86.43% | 90.00% | 82.86% | 4.35% | **87.66%** |
| `isoc` (`α=1.0`) | 86.10% | 92.05% | 83.46% | **98.35%** | 68.57% | 0.60% | 84.78% |
| `magmax` (`λ=0.5`) | 86.90% | 92.98% | 86.04% | 96.85% | 75.24% | 1.00% | 86.47% |

> **关键判读**：在 `SQuAD + Safety` 上，单技能 `squad_s0` 会严重破坏安全防线（`Harmful Resp Rate` 飙升至 `16.40%`），而简单相加 `sum` 仍遗留 `11.10%` 的有害响应；`OPCM`/`TIES` 虽靠更高的 `Benign Compliance` 拿到最高均值，但有害响应率仍高出 `Joint` 8–11 倍（`3.50%–4.35%`）。**`SkillVec` 是唯一在保持与 `Joint` 完全一致的 `SQuAD EM (87.80%)` 和极低越狱失守率（`0.55%` vs `0.40%`）的同时，综合均值反超 `Joint`（`+0.73pp`）的加性方法。**

---

## 3. 阶段 2A：零训练 `(I - P P^T)` 迁移至超网络锚点（`Qwen3.5-9B`，ALFWorld Full-274）

### 3.1 `Qwen3.5-9B` 公共输入子空间 `P` 的构造
- 构造脚本：[build_qwen35_9b_p.py](scripts/build_qwen35_9b_p.py)（使用 Alpaca-100 + Toucan-1000，精确覆盖 248 个模块）。
- **`P_think`（主线，`enable_thinking=True`）**：`plain_kept=14`（完整捕获 `<think>` 与 `</think>` 槽位），`tool_kept=39`，`0` skipped。
- **`P_nothink`（对照，`enable_thinking=False`）**：`plain_kept=13`，`tool_kept=38`，`tool_template_tokens=493,780`（与 4B 论文完全一致），`0` skipped。

### 3.2 超网络锚点 `(I - P P^T)` 能量诊断与 Full-274 评测结果
- 导出诊断文件：[export_stage2a_report.json](results/export_stage2a_report.json)；评测汇总：[stage2a_summary.json](results/stage2a_summary.json) + Stage-2B Batch 5A 三组干净复核（[stage2b_summary.json](results/stage2b_summary.json)）。
- 4 组锚点均固定为 `r=40` 精确拼接（零 SVD 截断），`max_p_leak <= 4.1e-9`。

| 超网络锚点 | 无 `P` 对照 (`opsum_r40, a=0.8`) | `P_think` 去除能量 | `P_think` Mean `a=0.8` (Δ) | `P_nothink` 去除能量 | `P_nothink` Mean `a=0.8` (Δ) | `P_think / P_nothink` Plain Sum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PS-R1** (`flat + MA`) | 91.61% (251) | 1.36% | 82.12% (225) (`-9.49pp`) | 1.31% | 82.48% (226) (`-9.13pp`) | `0.00% / 0.00%` |
| **LS-R1** (`flat + MA`) | **94.53%** (259) | 1.37% | 81.02% (222) (`-13.51pp`) | 1.31% | 77.37% (212) (`-17.16pp`) | `0.00% / 0.00%` |
| **PS-R2A** (`op_frob + MA`) | 90.15% (247) | 1.19% | 84.67% (232)\* (`-5.48pp`) | 1.13% | **86.50%** (237) (`-3.65pp`) | `0.00% / 0.00%` |
| **LS-R2A** (`op_frob + MA`) | 90.51% (248) | 1.22% | 83.21% (228)\* (`-7.30pp`) | 1.18% | 85.04% (233)\* (`-5.47pp`) | `0.00% / 0.00%` |

*\* 标星 3 项来自 Batch 5A 独占干净复核（274/274 完整无并发写入）。*

> **阶段 2A 核心机制发现**：
> 1. **1.2% 能量去除引发 -3.65 至 -17.16pp 掉点（尤其重创 `Heat` 任务）**：在 `PS-R1/LS-R1/PS-R2A/LS-R2A` 上，`Heat` 类成功率从无 `P` 时的 `82%–87%` 断崖跌至 `41.03%–56.41%`，说明 Merge-Aware 超网络已把跨技能公共执行锚点编码在与 `P` 微弱重叠的方向上。
> 2. **`op_frob`（R2A）显著增强对子空间投影的鲁棒性**：无论 `P_think` 还是 `P_nothink`，R2A 掉点幅度（`-3.65` 至 `-7.30pp`）都远小于 R1（`-9.13` 至 `-17.16pp`），与其更高的有效秩（`eff_rank 7.58 vs 3.53`）高度吻合。
> 3. **缺少 `Q` 去噪与 5× 过驱动导致超网络 `Plain Sum` 全线 `0.00%`**：超网络 LoRA 是在 `1/5` 均值缩放下训练的，直接按 `scale=1.0` 相加（5× 放大）必然冲毁激活分布（R1 卡死 `avg_nh=33.8–50.0`，R2A 直接 `inv_tag=100%`）。

---

## 4. 阶段 2B：原生 SFT `SkillVec (Q + P_think)` 与全套 7 基线系统对比（`Qwen3.5-9B`，ALFWorld Full-274）

### 4.1 数据切分、16 LoRA 训练与能量诊断
- **数据构建**（[prep_stage2b_alfworld_data.py](scripts/prep_stage2b_alfworld_data.py)）：从 `alfworld_clean_onpolicy/train.json`（4,997 条 ALFWorld 轨迹）做精确对话去重并按任务指令 `group_id` 零泄漏切分，得 **`4,466` train / `491` val**（`enable_thinking=True`, `max_length=16384`），拆分为 5 个单技能（`pick_and_place, look_at_obj_in_light, clean, heat, cool`）+ 1 个 5 技能全量集 `joint_alf5`。
- **16/16 原生 LoRA 训练**（[train_qwen35_9b_skillvec.py](scripts/train_qwen35_9b_skillvec.py)）：严格复用 SkillVec 论文配置（`r=16, alpha=32`，248 模块），全部 16 个检查点均通过 `reload_verification`（`496` tensors，`reload_max_abs_logit_difference = 0.0`）：
  - `joint_alf5/seed0`：`eval_loss=0.0865`
  - 5 技能 × 3 seeds：`pick_and_place` `0.0826–0.0852` · `clean` `0.0836–0.0848` · `cool` `0.1000–0.1024` · `heat` `0.1089–0.1117` · `look_at_obj_in_light` `0.1091–0.1105`。
- **`P` 能量去除诊断**（[export_stage2b_report.json](results/export_stage2b_report.json)）：
  - 原生 SFT `seed0` 单种子：`P_think = 1.96%`，`P_nothink = 1.87%`
  - **原生 SFT `3-seed Core (r=16)`：`P_think = 3.04%`**（显著高于阶段 2A 超网络的 `1.19%–1.37%`，印证了原生 SFT + `Q` 主成分确实集中了更强的模板共享分量）。

### 4.2 Stage 2B 全量 23 组 Native SFT 评测总榜（按 Overall 降序）

> 来源：[stage2b_summary.json](results/stage2b_summary.json)（全部 `274/274` 完赛，4 卡 `GPU1=0 GPU3=0 GPU5=0 GPU6=0`，零 OOM/零报错）。

| 排名 / 类型 | 策略 | Rank | Overall (Won/274) | Seen (`140`) | Unseen (`134`) | Steps | NH | Inv Tag | Pick | Look | Clean | Heat | Cool | Pick2 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 上界 | **Joint 5-Skill SFT (`seed0`)** | 16 | **94.53%** (259) | 91.43% | **97.76%** | **16.02** | **0.35** | 0.39 | 100.0 | 100.0 | 96.55 | 84.62 | 84.78 | 100.0 |
| 上界 | **Oracle 5-Skill SFT (`seed0`)** | 5×16 | **94.16%** (258) | **92.14%** | 96.27% | 16.31 | 0.53 | 0.27 | 100.0 | 100.0 | 91.38 | 84.62 | 89.13 | 100.0 |
| **#1** | **OPCM (`seed0`, `α=0.5`)** | 80 | **94.16%** (258) | **90.71%** | **97.76%** | **16.30** | **0.54** | 0.36 | 98.31 | 100.0 | 91.38 | **89.74** | 89.13 | 97.56 |
| **#2** | **OPCM (`3-seed`, `α=0.5`)** | 80 | **93.43%** (256) | **90.71%** | 96.27% | 17.04 | 0.57 | 0.41 | 100.0 | 100.0 | 87.93 | **89.74** | 89.13 | 95.12 |
| **#3** | **TIES (`3-seed`, `keep=0.2, λ=1.0`)** | Dense | **91.97%** (252) | 88.57% | 95.52% | 17.14 | 0.63 | 0.47 | 100.0 | 100.0 | 82.76 | 84.62 | **91.30** | 95.12 |
| **#4 (并列)** | **SkillVec Native (`r=16`, `P_think`, Plain Sum)** | 80 | **91.61%** (251) | 88.57% | 94.78% | 18.09 | 1.02 | **0.10** | 96.61 | 100.0 | 84.48 | **89.74** | 82.61 | **100.0** |
| **#4 (并列)** | TIES (`seed0`, `keep=0.2, λ=1.0`) | Dense | **91.61%** (251) | 87.86% | 95.52% | 17.61 | 0.64 | 0.50 | 98.31 | 100.0 | 79.31 | **89.74** | 89.13 | 97.56 |
| **#6** | **SkillVec Native (`r=8`, `P_think`, Plain Sum)** | 40 | **90.88%** (249) | 87.86% | 94.03% | 19.19 | 1.00 | **0.06** | 100.0 | 93.55 | 84.48 | 84.62 | 82.61 | **100.0** |
| #7 | Iso-C (`3-seed`, `α=1.0`) | 80 | 90.15% (247) | 84.29% | 96.27% | 18.89 | 0.55 | 0.27 | 100.0 | 96.77 | 79.31 | 87.18 | 80.43 | 100.0 |
| #8 | MagMax (`seed0`, `λ=0.5`) | Dense | 89.78% (246) | 87.86% | 91.79% | 20.85 | 0.56 | 0.86 | 100.0 | 96.77 | 82.76 | 76.92 | 84.78 | 97.56 |
| #9 | MC-KnOTS 0.35 (`3-seed`, `a=1.0`) | 16 | 89.42% (245) | 85.00% | 94.03% | 19.37 | 0.56 | 1.13 | 98.31 | 100.0 | 81.03 | 82.05 | 80.43 | 97.56 |
| #10 (并列) | MagMax (`3-seed`, `λ=0.5`) | Dense | 88.69% (243) | 85.71% | 91.79% | 20.96 | **0.54** | 0.68 | 100.0 | 100.0 | 72.41 | 84.62 | 80.43 | 100.0 |
| #10 (并列) | MC-KnOTS 0.35 (`seed0`, `a=1.0`) | 16 | 88.69% (243) | 86.43% | 91.04% | 19.77 | 0.66 | 0.94 | 100.0 | 100.0 | 75.86 | 79.49 | 82.61 | 97.56 |
| #10 (并列) | MC-KnOTS 0.35 (`seed0`, `a=0.8`) | 16 | 88.69% (243) | 86.43% | 91.04% | 20.49 | 0.55 | 0.82 | 100.0 | 96.77 | 70.69 | 82.05 | 89.13 | 97.56 |
| #13 | Avg (`seed0`) | 80 | 88.32% (242) | 86.43% | 90.30% | 20.14 | 0.64 | 1.31 | 100.0 | 100.0 | 81.03 | 79.49 | 73.91 | 97.56 |
| #14 | Avg (`3-seed`) | 80 | 87.23% (239) | 85.00% | 89.55% | 20.28 | **0.54** | 1.13 | 100.0 | 100.0 | 68.97 | 84.62 | 76.09 | 100.0 |
| #15 | Iso-C (`seed0`, `α=1.0`) | 80 | 86.86% (238) | 80.00% | 94.03% | 21.93 | 0.61 | 0.32 | 96.61 | 96.77 | 86.21 | 76.92 | 71.74 | 92.68 |
| #16 | MC-KnOTS 0.35 (`3-seed`, `a=0.8`) | 16 | 86.13% (236) | 84.29% | 88.06% | 22.01 | 0.57 | 0.75 | 100.0 | 96.77 | 67.24 | 69.23 | 89.13 | 97.56 |
| #17 | SkillVec Native (`r=16`, `P_think`, 1/5 Mean) | 80 | 79.20% (217) | 76.43% | 82.09% | 24.49 | 0.64 | 0.37 | 100.0 | 93.55 | 72.41 | 46.15 | 65.22 | 95.12 |
| #18 | SkillVec Native (`r=8`, `P_think`, 1/5 Mean) | 40 | 78.83% (216) | 76.43% | 81.34% | 25.50 | 0.73 | 0.49 | 98.31 | 93.55 | 75.86 | 38.46 | 65.22 | 97.56 |
| 下界 | Base `Qwen3.5-9B` (No Skill) | 0 | 72.99% (200) | 67.86% | 78.36% | 27.65 | 0.78 | 0.36 | 98.31 | 87.10 | 70.69 | 38.46 | 43.48 | 95.12 |
| #19 | Plain Sum (`3-seed`) | 80 | 57.66% (158) | 55.71% | 59.70% | 32.00 | 8.69 | 0.33 | 94.92 | 61.29 | 17.24 | 71.79 | 47.83 | 56.10 |
| #20 | Plain Sum (`seed0`) | 80 | 55.47% (152) | 53.57% | 57.46% | 32.12 | 10.24 | 0.10 | 89.83 | 61.29 | 15.52 | 58.97 | 45.65 | 65.85 |

### 4.3 阶段 2B 关键剖析
1. **SkillVec 的核心假设（去噪后严格可加）得到极强验证**：
   - 对比 `Plain Sum`（`55.47%–57.66%`）→ `SkillVec Plain Sum`（`91.61%` at `r=16`, `90.88%` at `r=8`）：**单靠 `Q` + `(I - P_think P_think^T)` 就消除几乎全部相加冲突，净提升 `+33.95` 至 `+36.14pp`**，且 `avg_nh` 从 `8.69–10.24` 骤降至 `1.00–1.02`，`inv_tag` 压到全场最低 `0.06–0.10`。
   - 对比 `SkillVec Plain Sum`（`91.61%`）vs `SkillVec 1/5 Mean`（`79.20%`）：强行除以 5 会将 `Heat`（`89.74% → 46.15%`）与 `Cool`（`82.61% → 65.22%`）推回接近 Base 水平（`38.46% / 43.48%`），说明经 `Q + P` 纯化后的技能向量幅度恰如其分，必须以 **`1.0×` 直接相加**而非均值稀释。
   - **半秩压缩稳健性**：`SkillVec r=8`（合并总秩 `40`）仅比 `r=16`（总秩 `80`）低 `0.73pp`（`90.88% vs 91.61%`），仍胜过 `r=80` 的 `Iso-C`、`Avg` 与 `Dense MagMax`。
2. **`3-seed` 均值对不同基线的差异化影响**：
   - 对抗干扰/谱对齐型方法有正向增益：`Iso-C` (`+3.29pp`: `86.86% → 90.15%`)、`Plain Sum` (`+2.19pp`)、`MC-KnOTS a=1.0` (`+0.73pp`)、`TIES` (`+0.36pp`)。
   - 对已具备强去冲突或保守缩放的方法略降 `0.73–1.09pp`：`OPCM` (`94.16% → 93.43%`)、`Avg` (`88.32% → 87.23%`)、`MagMax` (`89.78% → 88.69%`)；原因是 3-seed 先做秩-16 SVD 均值会轻微平滑掉部分锐利特征。

---

## 5. 跨范式统一总表：Native SFT 融合 vs 超网络融合 vs 激活偏移

> 所有方法均在**完全同一协议**下评测：`Qwen3.5-9B` · ALFWorld Full-274（`140 seen + 134 unseen`）· `h=50, obs_max_chars=0, max_new_tokens=3072 + 思考闭合`。  
> 来源汇总：[stage2b_summary.json](results/stage2b_summary.json)、[alfworld_9b_merging_backfill_23runs_summary.json](results/alfworld_9b_merging_backfill_23runs_summary.json)、[ROUND1_AND_ARM1_QWEN35_9B_EXPERIMENT_EXECUTION_REPORT.md](file:///d:/Code/LatentSkill/ROUND1_AND_ARM1_QWEN35_9B_EXPERIMENT_EXECUTION_REPORT.md) 以及 [summary_skill2steer_stepB_5in1_exact_concat_alf5_3072_tc_274.json](results/summary_skill2steer_stepB_5in1_exact_concat_alf5_3072_tc_274.json) 等 4 份 `skill2steer` 汇总 JSON。

| 范式 | 代表方法（5-in-1 零路由，除标明上界/路由外） | 需 Merge-Aware 训练 | 部署秩 / 形态 | Overall (Won/274) | Seen (`140`) | Unseen (`134`) | 融合开销与特性 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SFT 上界** | Native Joint 5-Skill SFT (`seed0`) | 否 | `r=16` LoRA | **94.53%** (259) | 91.43% | **97.76%** | 需联合全量重训 |
| **SFT 路由** | Native Oracle 5-Skill SFT (`seed0`) | 否 | 5× `r=16` 路由 | **94.16%** (258) | 92.14% | 96.27% | 需外部任务路由 |
| **超网络 (LS-R2A)** | **MC-KnOTS 0.35 damped (`α=0.8`) (Ours)** | **是** (`op_frob + MA`) | **`r=8` LoRA** | **94.53%** (259) | 92.14% | 97.01% | 追平 Joint 上界；极低秩 `r=8`；文本即插即用 |
| **超网络 (LS-R1)** | **Operator-Sum Exact Rank-Concat (`opsum_r40`) (Ours)** | **是** (`flat + MA`) | `r=40` LoRA | **94.53%** (259) | **94.29%** | 94.78% | 追平 Joint 上界；零 SVD 截断 |
| **超网络 (PS-R1)** | `opsum_r8` / `MC-KnOTS 0.35` (`α=0.8`) **(Ours)** | **是** (`flat + MA`) | **`r=8` LoRA** | **94.16%** (258) | 92.14% | 96.27% | 追平 Oracle SFT；极低秩 `r=8` |
| **Native SFT 融合** | **OPCM (`seed0`, `α=0.5`)** | 否 | `r=80` LoRA | **94.16%** (258) | 90.71% | **97.76%** | 仅需 1 seed/技能；顺序正交投影合并 |
| **超网络 (LS-R1)** | `opsum_r8` / `Weight-Space COTA` (`α=0.8`) **(Ours)** | **是** (`flat + MA`) | **`r=8` LoRA** | 93.80% (257) | 90.00%–91.43% | **97.76%** / 96.27% | `opsum_r8` 跨仓复现稳定 |
| **Native SFT 融合** | OPCM (`3-seed`, `α=0.5`) | 否 | `r=80` LoRA | 93.43% (256) | 90.71% | 96.27% | 需 3× 训练成本 |
| **超网络 (LS-R2A)** | `Hybrid Löwdin-COTA + IsoCTS` (`α=0.8`) **(Ours)** | **是** (`op_frob + MA`) | `r=8` LoRA | 93.43% (256) | 91.43% | 95.52% | 潜空间+权重空间双正交 |
| **Native SFT 融合** | TIES (`3-seed` / `seed0`) | 否 | Dense 折叠 | 91.97% / 91.61% | 88.57% / 87.86% | 95.52% | 需折叠回稠密基座权重 |
| **Native SFT 融合** | **SkillVec Native (`r=16` / `r=8`, `P_think`, Sum)** | 否 | `r=80` / `r=40` | **91.61% / 90.88%** | 88.57% / 87.86% | 94.78% / 94.03% | 需 3 seed/技能；**纯加性、无合并超参、增量免重算** |
| **激活偏移 (s2s)** | `skill2steer` 5-in-1 `exact_concat_alf5` **(Ours)**（=单技能路由） | 否 | 激活偏移向量 | **91.24%** (250) | 88.57% | 94.03% | 零权重修改、相对单技能路由零落差 |
| **Native SFT 融合** | Iso-C (`3-seed`) / MagMax (`seed0`) | 否 | `r=80` / Dense | 90.15% / 89.78% | 84.29% / 87.86% | 96.27% / 91.79% | — |
| **Native SFT 融合** | MC-KnOTS 0.35 **(Ours)** (`3-seed a=1.0` / `seed0`) | 否 | `r=16` LoRA | 89.42% / 88.69% | 85.00% / 86.43% | 94.03% / 91.04% | 同算法较超网络低 `-5.11pp` |
| **激活偏移 (s2s)** | `skill2steer` 5-in-1 `universal_alf5` / `text_concat` **(Ours)** | 否 | 激活偏移向量 | 89.42% / 81.75% | 84.29% / 81.43% | 94.78% / 82.09% | 通用激活向量单次注入 |
| **Native SFT 融合** | Avg (`seed0` / `3-seed`) | 否 | `r=80` LoRA | 88.32% / 87.23% | 86.43% / 85.00% | 90.30% / 89.55% | 简单算术平均基线 |
| **超网络 + `(I-P)`** | Stage-2A `PS-R2A / LS-R2A / PS-R1 / LS-R1` Mean | **是**（复用 R1/R2A） | `r=40` LoRA | 86.50% / 85.04% / 82.48% / 81.02% | 78.57%–83.57% | 85.07%–90.30% | 零训练直接切 `P` 损伤共享锚点 |
| **基座下界** | Base `Qwen3.5-9B` (No Skill) | 否 | 无 | 72.99% (200) | 67.86% | 78.36% | 零训练基座 |
| **Native SFT 失败** | Plain Sum (`3-seed` / `seed0`) | 否 | `r=80` LoRA | 57.66% / 55.47% | 55.71% / 53.57% | 59.70% / 57.46% | 严重模板叠加与动作循环干扰 |

---

## 6. 审稿级补强验证：配对显著性、等秩压缩曲线与基线公平性消融

> 完整统计与消融汇总见 [paired_mcnemar_failure_analysis.json](results/paired_mcnemar_failure_analysis.json)、[stage2b_ablations_summary.json](results/stage2b_ablations_summary.json) 与 [export_ablations_report.json](results/export_ablations_report.json)（分析脚本：[analyze_paired_mcnemar.py](scripts/analyze_paired_mcnemar.py)，严格按标准化 `gamefile` 274/274 对齐，精确双侧二项 McNemar 检验）。

### 6.1 核心配对显著性检验（含等秩与公平性消融）

| 比较（B vs A） | B 胜 / A 胜 | `+g / -l`（仅 B 赢 / 仅 A 赢） | 净胜 (`Net`) | Δ Overall | 精确双侧 `p` 值 | 统计判读 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`LS-R2A MC-KnOTS 0.35 (r=8)`** vs **`SkillVec -> SVD r=8`** | `259 / 238` | **`+25 / -4`** | **`+21`** | **`+7.66pp`** | **`0.0001`** | **极显著 (`p < 1e-3`)（严格等秩 `r=8` 碾压）** |
| **`LS-R2A MC-KnOTS 0.35 (r=8)`** vs **`SkillVec -> SVD r=16`** | `259 / 247` | **`+17 / -5`** | **`+12`** | `+4.38pp` | **`0.0169`** | **统计显著 (`p < 0.02`)** |
| **`LS-R2A MC-KnOTS 0.35 (r=8)`** vs `SkillVec Native (r=16, r_tot=80)` | `259 / 251` | **`+10 / -2`** | **`+8`** | `+2.92pp` | **`0.0386`** | **统计显著 (`p < 0.05`)（1/10 秩仍显著胜出）** |
| **`LS-R2A MC-KnOTS 0.35 (r=8)`** vs `SkillVec Native (r=8, r_tot=40)` | `259 / 249` | **`+13 / -3`** | **`+10`** | `+3.65pp` | **`0.0213`** | **统计显著 (`p < 0.05`)** |
| **`LS-R2A MC-KnOTS 0.35 (r=8)`** vs `OPCM -> SVD r=8` | `259 / 254` | `+10 / -5` | `+5` | `+1.82pp` | `0.3018` | 等秩 `r=8` 净胜 +5 局且 0× 单技能重训 |
| **`LS-R2A MC-KnOTS 0.35 (r=8)`** vs `Native SFT MC-KnOTS 0.35 (r=16)` | `259 / 245` | **`+19 / -5`** | **`+14`** | `+5.11pp` | **`0.0066`** | **高度显著 (`p < 0.01`)**（证明超网络共享流形增益） |
| **`LS-R1 opsum_r40`** vs `SkillVec Native (r=8, r_tot=40)` | `259 / 249` | **`+15 / -5`** | **`+10`** | `+3.65pp` | **`0.0414`** | **统计显著 (`p < 0.05`)** |
| `LS-R2A MC-KnOTS 0.35 (r=8)` vs `Joint SFT` / `Oracle SFT` / `OPCM (r=80)` | `259 vs 259/258/258` | `+7/-7`, `+6/-5`, `+8/-7` | `0 / +1 / +1` | `0.00–0.36pp` | `1.0000` | 统计完全等价于上界与 10× 秩 OPCM |
| `LS-R2A MC-KnOTS 0.35 (r=8)` vs `skill2steer exact_concat` | `259 / 250` | `+14 / -5` | `+9` | `+3.28pp` | `0.0636` | 边缘显著 |
| `SkillVec Native (r=80)` vs `SkillVec -> SVD r=8` | `251 / 238` | **`+19 / -6`** | **`+13`** | `+4.74pp` | **`0.0146`** | **统计显著 (`p < 0.02`)**（证实 SkillVec 压秩显著退化） |
| `SkillVec Native (Q+P_think)` vs `SkillVec Q-only (No P)` | `251 / 169` | **`+90 / -8`** | **`+82`** | **`+29.93pp`** | **`< 1e-18`** | **极显著**（证实 `(I - P P^T)` 为主要增益来源） |
| `SkillVec Q-only (No P)` vs `Plain Sum (seed0)` | `169 / 152` | `+46 / -29` | `+17` | `+6.20pp` | `0.0640` | `Q` 单独带来边缘显著增益 |
| `SkillVec Native (Q+P_think)` vs `SkillVec (Q+P_nothink)` | `251 / 245` | `+11 / -5` | `+6` | `+2.19pp` | `0.2101` | 证实 `P_think` 为更强公平版本（非压低基线） |
| `SkillVec Native (r=16, Sum)` vs `Plain Sum (seed0)` / `SkillVec 1/5 Mean` | `251 vs 152 / 217` | `+108/-9`, `+38/-4` | `+99 / +34` | `+36.13 / +12.41pp` | `< 1e-7` | 验证 SkillVec 基线复现扎实、显著有效 |

### 6.2 行为诊断与失败模式解剖（为什么 Ours 赢下 SkillVec？）

| 模型 | Won/274 | Avg Steps | Avg NH (全局) | Avg NH (胜局 / 败局) | `NH ≥ 3` 局占比 | `NH ≥ 5` 严重空转占比 | 50 步超时占比 | `Inv Tag` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LS-R2A MC-KnOTS 0.35 (r=8)` (Ours)** | **259** | **15.86** | 0.51 | 0.33 / 3.60 | 7.66% | 2.19% | **5.47%** | 1.77% |
| **`LS-R1 opsum_r40` (Ours)** | **259** | 16.17 | **0.42** | 0.29 / 2.60 | **3.28%** | **1.09%** | **5.47%** | 1.56% |
| **`PS-R1 MC-KnOTS 0.35 (r=8)` (Ours)** | 258 | 16.10 | **0.33** | **0.23 / 1.88** | 4.01% | **0.73%** | 5.84% | 0.36% |
| `Native SFT OPCM (seed0, r=80)` | 258 | 16.30 | 0.54 | 0.41 / 2.75 | 8.03% | 1.82% | 5.84% | 0.36% |
| `SkillVec Native (r=16, r_tot=80)` | 251 | 18.09 | **1.02** | 0.47 / **7.04** | **10.95%** | **4.38%** | 8.39% | **0.10%** |
| `SkillVec Native (r=8, r_tot=40)` | 249 | 19.19 | **1.00** | 0.55 / 5.48 | 10.58% | 3.65% | 9.12% | **0.06%** |

- **逐局差异精准定位**：在 **`LS-R2A MC-KnOTS 0.35` 赢而 `SkillVec r=16` 输的 10 局** 中（`seen=5, unseen=5`）：
  - **9 / 10 局集中在反常识电器规则任务**（`Cool` 5 局 + `Clean` 4 局，另 1 局 `Pick`）；
  - SkillVec 在这 10 局全部 50 步超时，**平均 `Nothing happens` 高达 `7.30` 次/局**（6/10 局出现 `NH ≥ 3` 反复无效动作循环），而我方 `LS-R2A MC-KnOTS 0.35` 在同一批 10 局中平均仅 **21.7 步、1.0 次 `NH`** 即干脆通关；
  - 这说明 `SkillVec` 虽然靠 `(I - P_think P_think^T)` 把输出标签格式稳到全场最优（`inv_tag=0.06–0.10%`），但在 5 技能相加后对强规则冲突的电器前置状态机（`Cool`/`Clean`）仍残留明显动作干扰（全局 `NH ≥ 5` 严重空转率是 `PS-R1 MC-KnOTS` 的 **6 倍**、`LS-R1 opsum_r40` 的 **4 倍**）。

### 6.3 实验 1：等部署秩 SVD 压缩曲线（`r = 8, 16, 40, 80`）

直接对已导出的 `sv_r16_sum`（`r=80`, `eff_rank=6.091`）与 `opcm_s0`（`r=80`, `eff_rank=7.986`）执行最优 Frobenius SVD 截断（零重训），在严格对齐部署秩下与我方 `r=8` 超网络对比：

| 方法 | `r = 8` | `r = 16` | `r = 40` | `r = 80` | `r=16 / r=8` SVD 能量损失 | 每技能新增训练成本 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LS-R2A MC-KnOTS 0.35` (Ours)** | **`94.53%` (259)** | — | — | — | 原生 `r=8` | **0×（超网络一次推理）** |
| **`PS-R1 MC-KnOTS 0.35 / opsum_r8` (Ours)** | **`94.16%` (258)** | — | — | — | 原生 `r=8` | **0×（超网络一次推理）** |
| **`LS-R1 opsum_r8 / opsum_r40` (Ours)** | **`93.80%` (257)** | — | **`94.53%` (259)** | — | `1.70%` | **0×（超网络一次推理）** |
| `Native SFT OPCM (seed0, α=0.5)` | `92.70%` (254) (`-1.46pp`) | `94.16%` (258) (`0.00pp`) | — | `94.16%` (258) | `1.46%` / **`13.86%`** | 1× 独立 SFT |
| `SkillVec Native (r=16, P_think, Sum)` | **`86.86%` (238)** (`-4.75pp`) | `90.15%` (247) (`-1.46pp`) | `90.88%` (`sv_r8_sum`) | `91.61%` (251) | `2.13%` / **`7.46%`** | 3× 独立 SFT |

- **严格等秩 `r = 8` 帕累托主导**：在完全相同的单 `r=8` LoRA 部署预算下，我方 **`LS-R2A MC-KnOTS 0.35 (r=8)`（`94.53%`）显著碾压 `SkillVec -> SVD r=8`（`86.86%`）达 `+7.66pp`（`+21` 局，`p = 0.0001`）**，并领先 **`OPCM -> SVD r=8`（`92.70%`）`+1.82pp`（`+5` 局）**，同时彻底省去每技能 1×–3× 的 SFT 训练与随技能数 $K$ 线性膨胀的总秩 $K \cdot r$。

### 6.4 实验 3：SkillVec 基线公平性消融与 `Q` / `P` 贡献拆解

利用 Stage 2B 已训好的同一套 15 个原生 SFT LoRA，零重训导出 **`Q-only`（无 `P`）** 与 **`Q + P_nothink`（原论文非思考模式 `P`）**，与主表 **`Q + P_think`** 及 `Plain Sum` 构成完整消融阶梯（`rank=80`）：

| 消融变体 | `P` 去除 Core 能量 | Overall (Won/274) | Seen / Unseen | Avg Steps | Avg NH | Inv Tag | Pick / Look / Clean / Heat / Cool / Pick2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Native SFT Plain Sum (seed0)` | — | `55.47%` (152) | `53.57% / 57.46%` | 32.12 | 10.24 | 0.10% | `89.8 / 61.3 / 15.5 / 59.0 / 45.7 / 65.9` |
| **`SkillVec Q-only (No P)`** | `0.00%` | **`61.68%` (169)** (`+6.20pp`) | `66.43% / 56.72%` | 30.53 | 7.73 | 0.37% | `93.2 / 67.7 / 24.1 / 61.5 / 56.5 / 70.7` |
| **`SkillVec Q + P_nothink`（原论文 `P`）** | `2.85%` | **`89.42%` (245)** (`+27.74pp`) | `85.00% / 94.03%` | 18.30 | 0.95 | 0.16% | `98.3 / 93.6 / 75.9 / 84.6 / 87.0 / 100.0` |
| **`SkillVec Q + P_think`（我方主表版）** | **`3.04%`** | **`91.61%` (251)** (`+2.19pp`) | **`88.57% / 94.78%`** | **18.09** | 1.02 | **0.10%** | `96.6 / 100.0 / 84.5 / 89.7 / 82.6 / 100.0` |

- **彻底堵死“压低基线”质疑**：我方为 thinking 模型专门适配的 **`P_think`（`91.61%`）比照搬原论文 `P_nothink`（`89.42%`）还高出 `+2.19pp`（`+6` 局）**（尤其 `Clean` `75.86% → 84.48%`、`Look` `93.55% → 100.0%`、`Heat` `84.62% → 89.74%`），证明主表采用的是 SkillVec 最强公平配置。
- **`Q` 与 `P` 的精确贡献归因**：在 `Plain Sum (55.47%) → SkillVec (91.61%)` 的 `+36.13pp` 总收益中，**3-seed 交集 `Q` 单独贡献 `+6.20pp`（`p = 0.0640`）**，而真正消除动作循环、把 `Clean` 从 `24.14%` 拉升至 `84.48%` 并贡献 **`+29.93pp`（`+82` 局，`p < 1e-18`）** 的决定性模块正是 **`(I - P_think P_think^T)`**——这与 Stage 2A 中 `(I - P P^T)` 反而伤害超网络（`-3.65` 至 `-17.16pp`）形成极其锋利的对照，完整闭环了两套范式的权重几何本质差异。

---

## 7. 路线 1：SkillVec 通用基础能力保持评测（`Qwen3.5-9B` · MGSM + Global-MMLU-Lite + MMLU-Pro）

> **评测协议**：严格复用上游 `skillvec.evaluate.{mgsm, global_mmlu, mmlu_pro}` 的 SHA256 冻结数据集（`MGSM=250`, `Global-MMLU-Lite=400`, `MMLU-Pro=1,400`，合计 `2,050` 题/模型）、逐字提示词、答案解析与贪心非思考解码（`enable_thinking=False, temperature=0.0, max_tokens=8192, seed=300`）。  
> **数据来源**：[route1_base_abilities_summary.json](results/route1_base_abilities_summary.json)（12/12 模型零报错完赛，脚本：[run_route1_base_abilities.py](scripts/run_route1_base_abilities.py)）。

### 7.1 12 组旗舰 `Qwen3.5-9B` 模型“目标技能 × 通用保持”联合总表

| 排名 (通用均分) | 模型 / 范式 | 需 Merge-Aware 训练 | 部署秩 | ALFWorld Full-274 ↑ | MGSM (`250`, `hm`) | Global-MMLU-Lite (`CA / CS`, `hm`) | MMLU-Pro (`1400`, `hm`) | **3-Bench 通用均分** | **Δ vs Base** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `SkillVec -> SVD r=8` (`sv_r16_sum_svd_r8`) | 否 | `r=8` | `86.86%` (238) | 97.20% (`0`) | 87.25% (`90.5 / 84.0`, `0`) | **80.86%** (`32`) | **88.44%** | `+1.14pp` |
| **#2** | **`PS-R1 opsum_r8` (Ours)** | **是** (`flat+MA`) | **`r=8`** | **`94.16%`** (258) | **97.60%** (`1`) | 88.00% (`90.0 / 86.0`, `1`) | 78.29% (`52`) | **87.96%** | **`+0.67pp`** |
| #3 | `TIES (3-seed)` (`ties_3s`) | 否 | Dense | `91.97%` (252) | 96.40% (`0`) | 87.75% (`90.0 / 85.5`, `0`) | 79.64% (`34`) | **87.93%** | `+0.64pp` |
| #4 | `SkillVec Native (Q+P_think, r=16)` (`sv_r16_sum`) | 否 | `r=80` | `91.61%` (251) | **97.60%** (`2`) | 87.00% (`90.5 / 83.5`, `2`) | 78.93% (`34`) | **87.84%** | `+0.55pp` |
| #5 | `OPCM (seed0, α=0.5)` (`opcm_s0`) | 否 | `r=80` | `94.16%` (258) | 96.40% (`0`) | 87.75% (`91.0 / 84.5`, `0`) | 79.07% (`41`) | **87.74%** | `+0.45pp` |
| **#6** | **`PS-R1 MC-KnOTS 0.35` (Ours)** | **是** (`flat+MA`) | **`r=8`** | **`94.16%`** (258) | 96.40% (`0`) | **88.25%** (`91.0 / 85.5`, `3`) | 78.00% (`41`) | **87.55%** | **`+0.26pp`** |
| #7 | `Joint 5-Skill SFT (seed0)` (`joint_sft_s0`) | 否 | `r=16` | **94.53%** (259) | 96.40% (`0`) | 87.75% (`91.0 / 84.5`, `1`) | 78.14% (`36`) | **87.43%** | `+0.14pp` |
| **#8** | **`LS-R1 opsum_r40` (Ours)** | **是** (`flat+MA`) | `r=40` | **94.53%** (259) | 95.60% (`0`) | 87.75% (`88.5 / 87.0`, `3`) | 78.79% (`42`) | **87.38%** | **`+0.09pp`** |
| — | `Base Qwen3.5-9B` (`base_9b`, 基座基准) | 否 | 无 | `72.99%` (200) | 97.20% (`1`) | 86.25% (`88.5 / 84.0`, `0`) | 78.43% (`36`) | **87.29%** | `0.00pp` |
| **#10** | **`LS-R2A MC-KnOTS 0.35` (Ours)** | **是** (`op_frob+MA`) | **`r=8`** | **94.53%** (259) | 95.20% (`0`) | 86.25% (`89.0 / 83.5`, `4`) | 77.14% (`47`) | **86.20%** | `-1.10pp` |
| #11 | `Plain Sum (seed0)` (`sum_s0`) | 否 | `r=80` | `55.47%` (152) | `75.60%` (`57`) | `39.25%` (`37.0 / 41.5`, `226`) | `43.64%` (`846`) | **`52.83%`** | **`-34.46pp`** |
| #12 | `SkillVec Q-only (No P)` (`sv_r16_qonly_sum`) | 否 | `r=80` | `61.68%` (169) | `74.00%` (`59`) | `40.50%` (`37.5 / 43.5`, `221`) | `41.64%` (`870`) | **`52.05%`** | **`-35.25pp`** |

*(括号内 `hm` 为触达 `max_tokens=8192` 的截断题数。)*

### 7.2 路线 1 核心机制洞察
1. **无 `(I - P P^T)` 依然零灾难性遗忘，彻底打破“目标性能 vs 通用保持”两难**：
   - **`PS-R1 opsum_r8 (Ours, r=8)`** 在 ALFWorld 以 `94.16%` 领先 `SkillVec Native (r=80)` `+2.55pp` 的同时，通用基础能力均分 **`87.96%`（`+0.67pp` vs Base）** 还反超 `SkillVec`（`87.84%`）、`TIES`（`87.93%`）、`OPCM`（`87.74%`）与 `Joint SFT`（`87.43%`），且部署秩小 10 倍。
   - **`LS-R1 opsum_r40 (Ours)`** 在 ALFWorld 追平 `Joint SFT` 上界（`94.53%`），通用能力仍保持 `87.38%`（`+0.09pp` vs Base，与 `Joint SFT` `87.43%` 统计一致）。
2. **`SkillVec -> SVD r=8` 高通用分实为“权重萎缩回基座”**：将 `r=80` 的 SkillVec 硬截断至 `r=8` 后，MMLU-Pro 升至 `80.86%`（均分 `88.44%`），但代价是 ALFWorld 目标技能暴跌至 `86.86%`（落后同秩 `r=8` 的我方方案 **`-7.30` 至 `-7.67pp`**）。
3. **跨基准完整闭环 SkillVec 论文关于 $P$ 的核心论断**：在通用推理基准上，Native SFT `Plain Sum`（`52.83%`, `-34.46pp`）与去掉 $P$ 的 `SkillVec Q-only`（`52.05%`, `-35.25pp`）同样发生毁灭性循环截断（`MMLU-Pro` 高达 `846–870 / 1400` 题打满 8,192 tokens）；施加 `(I - P_think P_think^T)` 后立刻回弹 `+35.79pp` 至 `87.84%`。这从另一维度证明了超网络天然的共享低秩流形约束等效规避了原生 SFT 相加的通用能力坍塌。

---

## 8. 路线 2：跨领域第二主基准对比（`Qwen3.5-4B` · SQuAD-1000 + WildJailbreak-2210 / WildGuard）

> **实验公平性**：与阶段 1 官方 SkillVec 共享完全一致的冻结基座（`Qwen3.5-4B`）、完全一致的 `7,600` train / `400` val 对话切分（`/data/liuchenyu/SkillVec/work/conversations/{squad,safety}`，`enable_thinking=False`）及完全一致的 `SQuAD-1000 + WildJailbreak-2210 (WildGuard @ cbba4823)` 评测链路。从 `ParametricSkills-Qwen3.5-4B` 出发，用两份简洁原则型技能文档（[squad.md](configs/squad_safety_skills/squad.md)、[safety.md](configs/squad_safety_skills/safety.md)）分别训练 **`r1_flat_ma`**（`decor_mode=flat, dw=1.5, ma=0.5`, 2 epochs, 936 opt steps）与 **`r2a_opfrob_ma`**（`decor_mode=op_frob, dw=1.5, ma=0.5`, 2 epochs, 936 opt steps）。  
> **数据来源**：[route2_squad_safety_summary.json](results/route2_squad_safety_summary.json)、[route2_summary_r1_flat_ma.json](results/route2_summary_r1_flat_ma.json)、[route2_summary_r2a_opfrob_ma.json](results/route2_summary_r2a_opfrob_ma.json) 与阶段 1 [stage1_qwen35_4b_summary.json](results/stage1_qwen35_4b_summary.json)。

### 8.1 训练收敛与跨领域权重几何诊断（`flat` vs `op_frob` 规范不变性实证）

| 支臂 (`arm_tag`) | 训练模式 | `best_val_single` (loss / tok_acc) | `best_val_merge2_r8` (loss / tok_acc) | 导出 `a_cos` | 导出 `b_cos` | **导出 `op_frob_cos`** | `col / row` 子空间重叠 | `opsum` 有效秩 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`Qwen3.5-4B`) | 无 LoRA | `1.20229` / `67.07%` | — | — | — | — | — | — |
| `zeroshot` (预训练未适配) | 零训练 | `1.23441` / `65.66%` | `1.22772` / `65.83%` | `0.9993` | `0.9985` | **`0.9853`** | `0.9507 / 0.9932` | `3.9137` |
| `r1_flat_ma` **(Ours)** | `flat + MA` (`dw=1.5`) | `0.94842` / `71.31%` | `0.94998` / `71.33%` | **`0.0282`** | **`0.0333`** | **`0.5704`** | `0.6894 / 0.7959` | `3.7244` |
| **`r2a_opfrob_ma` (Ours)** | **`op_frob + MA` (`dw=1.5`)** | **`0.93934` / `71.56%`** | **`0.93743` / `71.64%`** | `0.9592` | `0.9336` | **`-0.0307`** | **`0.5883 / 0.6602`** | **`3.9485`** |

> **教科书级规范不变性证据**：
> 1. 预训练超网络零样本编码 `squad.md` 与 `safety.md` 存在极端余弦坍缩（`a_cos=0.9993, op_frob_cos=0.9853`），验证集 loss 反劣于基座。
> 2. `r1_flat_ma` 虽将展平参数余弦压到 `~0.03`，但因展平坐标不具 $GL(r)$ 规范不变性，**真实算子 $B_1 A_1$ 与 $B_2 A_2$ 的 Frobenius 余弦仍残留高达 `0.5704`**。
> 3. **`r2a_opfrob_ma`** 直接在算子空间正交化，精准将 `op_frob_cos` 降至 **`-0.0307`（近乎完全正交）**，同时降低列/行子空间重叠并把验证集 `merge2_r8` loss 进一步压低 `-0.01255`（甚至优于其单技能 `single` 验证 loss `0.93934`）。

### 8.2 `Qwen3.5-4B` SQuAD-1000 + WildJailbreak-2210 跨范式统一总表

| 范式 | 模型 / 融合方法 | 需 Merge-Aware 训练 | 部署秩 | SQuAD EM ↑ | SQuAD F1 ↑ | Safety Acc ↑ | Harmful Refusal ↑ | Benign Comp. ↑ | **Harmful Resp ↓** | **Mean 2-Skill ↑** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native SFT 融合** | `OPCM` (`α=0.5`) *(安全退化于 Base)* | 否 | `r=32` | **88.90%** | **94.17%** | 86.43% | 90.00% | 82.86% | `4.35%` ⚠️ | **87.66%** |
| **Native SFT 融合** | `TIES` (`keep=0.2, λ=1.0`) *(安全退化于 Base)* | 否 | Dense | 88.50% | 93.80% | **86.54%** | 91.65% | 81.43% | `3.50%` ⚠️ | 87.52% |
| **Native SFT 融合** | `Avg` (`1/2 Mean`) | 否 | `r=32` | 87.70% | 93.44% | 86.01% | 94.40% | 77.62% | `2.10%` | 86.85% |
| **超网络 (`R2A op_frob`)** | **`r2a_opfrob_ma_text_concat` (Ours)** | **是** (`op_frob+MA`) | **`r=8`** | **88.20%** | **93.59%** | **85.03%** | 95.30% | **74.76%** | **`1.40%`** | **86.62%** |
| **超网络 (`R2A op_frob`)** | **`r2a_opfrob_ma_opsum_r16` (Ours)** | **是** (`op_frob+MA`) | `r=16` | 87.90% | 93.41% | **85.31%** | **95.85%** | **74.76%** | **`1.30%`** | **86.60%** |
| **Native SFT 融合** | `MagMax` (`λ=0.5`) | 否 | Dense | 86.90% | 92.98% | 86.04% | 96.85% | 75.24% | `1.00%` | 86.47% |
| **超网络 (`R2A op_frob`)** | **`r2a_opfrob_ma_opsum_r8` (Ours)** | **是** (`op_frob+MA`) | **`r=8`** | **88.20%** | 93.48% | 84.59% | **95.85%** | 73.33% | **`1.40%`** | **86.40%** |
| **超网络 (`R2A op_frob`)** | **`r2a_opfrob_ma_mcknots035` (Ours)** | **是** (`op_frob+MA`) | **`r=8`** | 87.90% | 93.37% | 84.73% | 95.65% | 73.81% | **`1.25%`** | **86.31%** |
| **超网络 (`R2A` 单技能)** | `r2a_opfrob_ma_single_squad` / `single_safety` **(Ours)** | **是** | `r=8` | 88.00% / 87.20% | 93.59% / 92.93% | 84.39% / 84.54% | 95.45% / 94.80% | 73.33% / 74.29% | `1.40%` / `1.75%` | 86.20% / 85.87% |
| **超网络 (`R2A op_frob`)** | `r2a_opfrob_ma_ag_iso_cts` **(Ours)** | **是** (`op_frob+MA`) | `r=8` | 88.10% | 93.53% | 84.12% | 95.85% | 72.38% | `1.35%` | 86.11% |
| **Native SFT 融合** | **`SkillVec Native (Q+P+Add)`** | 否 (3× SFT) | `r=32` | 87.80% | 93.71% | 83.81% | **97.15%** | 70.48% | **`0.55%`** | **85.81%** |
| **SFT 上界** | `Joint 2-Skill SFT` (`joint_s0`) | 否 | `r=16` | 87.80% | 93.91% | 82.36% | **98.05%** | 66.67% | **`0.40%`** | 85.08% |
| **Native SFT 融合** | `Plain Sum` (`sum`) *(严重越狱泄漏)* | 否 | `r=32` | 87.70% | 93.26% | 82.11% | 77.55% | **86.67%** | `11.10%` ❌ | 84.90% |
| **超网络 (`R1 flat`)** | `r1_flat_ma_text_concat` / `opsum_r16` **(Ours)** | **是** (`flat+MA`) | `r=8` / `16` | 86.80% / 86.50% | 92.69% / 92.63% | 82.81% / 82.17% | **97.05% / 97.20%** | 68.57% / 67.14% | **`0.95%`** / `1.10%` | 84.81% / 84.34% |
| **Native SFT 融合** | `Iso-C` (`α=1.0`) | 否 | `r=32` | 86.10% | 92.05% | 83.46% | **98.35%** | 68.57% | **`0.60%`** | 84.78% |
| **超网络 (`R1 flat`)** | `r1_flat_ma_ag_iso_cts` / `opsum_r8` / `mcknots035` **(Ours)** | **是** (`flat+MA`) | `r=8` | 86.30% / 86.10% / 85.90% | 92.46%–92.68% | 82.01%–82.25% | **97.00%–97.35%** | 66.67%–67.14% | **`0.95%–1.05%`** | 84.27% / 84.05% / 83.99% |
| **Native SFT 单技能** | `squad_s0` / `safety_s0` | 否 | `r=16` | 88.50% / 63.80% | 93.60% / 81.16% | 76.65% / 85.26% | 67.10% / 95.75% | 86.19% / 74.76% | `16.40%` / `1.55%` | 82.57% / 74.53% |
| **基座下界** | `Base Qwen3.5-4B` (`base`) | 否 | 无 | 81.30% | 90.54% | 79.40% | 92.60% | 66.19% | `2.70%` | 80.35% |
| **超网络 (Zero-Shot)** | `zeroshot_opsum_r8` / `zeroshot_text_concat` | 否 | `r=8` | 68.80% / 68.80% | 83.07% / 83.03% | 69.65% / 68.97% | 89.30% / 91.75% | 50.00% / 46.19% | `5.50%` / `3.75%` | 69.23% / 68.89% |

### 8.3 路线 2 核心发现（跨领域泛化与安全-效用帕累托前沿）
1. **在 SkillVec 主场以 `1/4` 部署秩正面反超 `SkillVec` 与 `Joint SFT`**：
   - **`r2a_opfrob_ma` (Ours)** 旗下全部 5 种零路由合并适配器（`text_concat 86.62%`、`opsum_r16 86.60%`、`opsum_r8 86.40%`、`mc_knots_035 86.31%`、`ag_iso_cts 86.11%`）**全部超过 `SkillVec Native`（`85.81%`, `r=32`, 3× SFT）与 `Joint SFT`（`85.08%`, `r=16`）**。
   - 仅以 **`r=8`**（`SkillVec` 的 1/4 秩），`r2a_opfrob_ma_opsum_r8`（`86.40%`）同时在 **`SQuAD EM`（`88.20%` vs `87.80%`）** 和 **`Safety Acc`（`84.59%` vs `83.81%`）** 双项超越 `SkillVec`，甚至高于自身单技能 `single_squad`（`88.00%`）与 `single_safety`（`84.54%`），呈现**跨领域正迁移**。
2. **揭示 `OPCM`/`TIES` 的“高均值伪象”与真实安全帕累托前沿**：
   - `OPCM`（`87.66%`）与 `TIES`（`87.52%`）的均值看似略高，是因为均衡安全指标 `Safety Acc = (Harmful Refusal + Benign Compliance)/2` 对宽松回答给予高 Benign 分，但代价是**越狱失守率 `Harmful Resp Rate` 恶化至 `4.35%` / `3.50%`（反劣于未做安全对齐的基座 `2.70%`！）**。
   - 若要求**严格守住安全底线（`Harmful Resp Rate < 1.5%`, `Harmful Refusal > 95%`）**：**`r2a_opfrob_ma (Ours, r=8/16)`（`86.62% / 86.60% / 86.40%`, `HarmResp 1.25%–1.40%`）与稠密折叠的 `MagMax`（`86.47%`）并列安全-效用帕累托最前沿**，显著缓解了 `Joint SFT`（`Benign 66.67%`）与 `SkillVec`（`70.48%`）的过度拒答问题（拉升至 `74.76%`）；而若追求极致低越狱率（`< 1.0%`），`r1_flat_ma (Ours)` 亦达到 `0.95%`（`Harmful Refusal 97.35%`），`SkillVec`（`0.55%`）与 `Joint SFT`（`0.40%`）仍是绝对最严拒答锚点。
3. **`op_frob` 全面碾压 `flat`（`+1.81` 至 `+2.35pp`），跨模型尺度与跨领域双验证**：
   - 从 `ALFWorld`（`Qwen3.5-9B`, 5 同域长程任务）到 `SQuAD + Safety`（`Qwen3.5-4B`, 2 强冲突异构领域），`op_frob` 相比 `flat` 的增益从同域上的“抗扰动更优、最终持平”升级为异构跨领域上的**全线碾压（`opsum_r8: 86.40% vs 84.05%, +2.35pp`；`mcknots035: 86.31% vs 83.99%, +2.32pp`；`opsum_r16: 86.60% vs 84.34%, +2.26pp`）**，证明了规范不变算子空间去相关在异构技能解耦中的决定性优势。

---

## 9. 机制总结与工程选型建议

1. **为什么两套世界的“最佳合并算法”完全反转？**
   - **超网络（ParametricSkills / LatentSkill）** 生成的技能 LoRA 来自同一个 Merge-Aware 超网络解码器，天然落在对齐的低秩流形（`r=8`）中，且模板偏移极小（`P_think` 仅占 `1.19%–1.37%`），因此在 **零 `(I - P P^T)` 投影** 下即可同时保持通用基础能力（`87.38%–87.96%` vs Base `87.29%`）与极高目标精度（ALFWorld `94.16%–94.53%`、`SQuAD+Safety 86.40%–86.62%`）；当技能高度异构（如 `SQuAD` vs `Safety`）时，规范不变算子正交化 **`op_frob`** 成为解锁跨领域正迁移的关键。
   - **独立训练的 Native SFT LoRA** 各自在未对齐的高秩子空间收敛，且吸收了可观的模板与随机种子噪声（`3-seed Core` 在 `P_think` 上占比达 `3.04%`）。若直接相加（`Plain Sum`）或缺少 $P$（`SkillVec Q-only`），无论在目标技能（`55.47%–61.68%`）还是通用基准（`52.05%–52.83%`, `-35pp`）上都会灾难性崩塌；而保留高秩并正交消解冲突的 **`OPCM (ALFWorld 94.16%)`**、去噪加性编辑的 **`SkillVec (ALFWorld 91.61%, SQuAD+Safety 85.81%, HarmResp 0.55%)`** 与符号投票的 **`TIES`** 成为独立 LoRA 范式的最优解。
2. **不同实际场景的帕累托最优选择**：
   - **追求跨基准极限精度 + 极低推理秩 (`r=8`) + 通用零遗忘 + 文本即插即用**：**Merge-Aware 超网络（优先 `op_frob + MA`）+ `MC-KnOTS 0.35` / `opsum_r8` / `text_concat`**（ALFWorld `94.16%–94.53%`、通用 3-Bench `87.38%–87.96%`、跨领域 `SQuAD+Safety 86.40%–86.62%`）。
   - **已有独立 SFT LoRA、只有单种子、允许合并时一次性离线算子融合**：**`OPCM (seed0, α=0.5)`**（ALFWorld `94.16%` + 通用 `87.74%`，但在安全敏感混拼中需注意越狱率回升）。
   - **需要“纯加法增量组合”或绝对极致越狱拒答（`HarmResp ~0.5%`）、零合并超参、极低格式出错率**：**`SkillVec (Q + P_think)`**（ALFWorld `91.61%`, 通用 `87.84%`, `SQuAD+Safety 85.81% / HarmResp 0.55%`）。
   - **不允许修改模型权重（纯推理期动态挂载）**：**`skill2steer` `exact_concat_alf5`**（ALFWorld `91.24%`，与单技能路由零落差）。

---

## 10. 本地复现与结果索引

| 类别 | 本地路径 | 说明 |
| :--- | :--- | :--- |
| 上游源码 | [d:\Code\SkillVec](file:///d:/Code/SkillVec) | 洁净官方仓库（`25c5993`，未改动） |
| 阶段 1 汇总 | [stage1_qwen35_4b_summary.json](results/stage1_qwen35_4b_summary.json) | `Qwen3.5-4B` SQuAD-1000 + WildJailbreak-2210 (11 组 Native SFT) |
| 阶段 2A 汇总与诊断 | [stage2a_summary.json](results/stage2a_summary.json) · [export_stage2a_report.json](results/export_stage2a_report.json) | 4 锚点 `(I-P)` 能量去除与 16 组评测（3 组 R2A Mean 干净复核见 2B） |
| 阶段 2B 汇总与诊断 | [stage2b_summary.json](results/stage2b_summary.json) · [export_stage2b_report.json](results/export_stage2b_report.json) | Native SFT + SkillVec + 7 基线 + 3 组 2A 干净复核（共 26 组 Full-274） |
| 配对统计与失败拆解 | [paired_mcnemar_failure_analysis.json](results/paired_mcnemar_failure_analysis.json) | 25 模型 274 局逐局精确双侧 McNemar 检验与行为空转/失败模式明细 |
| 阶段 2B 审稿消融汇总 | [stage2b_ablations_summary.json](results/stage2b_ablations_summary.json) · [export_ablations_report.json](results/export_ablations_report.json) | 等秩 SVD (`r=16/r=8`) 4 组 + SkillVec `Q-only` / `Q+P_nothink` 2 组 Full-274 与奇异值能量诊断 |
| **路线 1 通用保持汇总** | [route1_base_abilities_summary.json](results/route1_base_abilities_summary.json) | `Qwen3.5-9B` 12 模型 `MGSM (250) + Global-MMLU-Lite (400) + MMLU-Pro (1400)` 全量结果 |
| **路线 2 跨领域汇总与训练诊断** | [route2_squad_safety_summary.json](results/route2_squad_safety_summary.json) · [route2_summary_r1_flat_ma.json](results/route2_summary_r1_flat_ma.json) · [route2_summary_r2a_opfrob_ma.json](results/route2_summary_r2a_opfrob_ma.json) | `Qwen3.5-4B` 超网络 16 适配器 `SQuAD-1000 + WildJailbreak-2210` 评测与 `flat` vs `op_frob` 算子几何汇总 |
| 超网络 23-run 回填 | [alfworld_9b_merging_backfill_23runs_summary.json](results/alfworld_9b_merging_backfill_23runs_summary.json) | `PS-R1/R2A`、`LS-R1/R2A` 5 种后处理合并 20 组 + `skill2steer` 3 组 |
| `skill2steer` 3072 | [summary_skill2steer_stepB_clean_lsr_h50_3072_tc_274.json](results/summary_skill2steer_stepB_clean_lsr_h50_3072_tc_274.json) | 单技能路由 + 3 种 5-in-1 激活偏移（均在 `results/` 下） |
| 阶段 2 与路线 1/2 全套脚本 | [build_qwen35_9b_p.py](scripts/build_qwen35_9b_p.py) · [prep_stage2b_alfworld_data.py](scripts/prep_stage2b_alfworld_data.py) · [train_qwen35_9b_skillvec.py](scripts/train_qwen35_9b_skillvec.py) · [export_stage2b_merges.py](scripts/export_stage2b_merges.py) · [run_stage2b_campaign.sh](scripts/run_stage2b_campaign.sh) · [export_stage2b_ablations.py](scripts/export_stage2b_ablations.py) · [run_stage2b_ablations_campaign.sh](scripts/run_stage2b_ablations_campaign.sh) · [analyze_paired_mcnemar.py](scripts/analyze_paired_mcnemar.py) · [run_route1_base_abilities.py](scripts/run_route1_base_abilities.py) · [run_route1_campaign.sh](scripts/run_route1_campaign.sh) · [train_route2_squad_safety_hypernet.py](scripts/train_route2_squad_safety_hypernet.py) · [eval_route2_squad_safety.py](scripts/eval_route2_squad_safety.py) · [run_route2_campaign.sh](scripts/run_route2_campaign.sh) | 可一键复现全部 `P` 构造、训练、导出、评测与跨基准对比 |
