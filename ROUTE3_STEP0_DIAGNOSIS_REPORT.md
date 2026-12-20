# Route 3 第 0 步（T0–T5）完整诊断报告

> T0–T4 完成时间：2026-12-19 04:55 CST · 门控 T5（经用户确认启动）完成时间：2026-12-19 21:03 CST · 全程零改动旧脚本/旧结果/旧卡、零测试集泄漏。
>
> 配套 IF 审计专题报告：[ROUTE3_STEP0_IF_AUDIT.md](ROUTE3_STEP0_IF_AUDIT.md)
>
> 本地同步产出（全部经远端 SHA256 校验，来源 `${R3_WORK}/step0_diag/`，其中 `R3_WORK=/data/liuchenyu/SkillMerge/work/route3_4skill`）：
> - [step0_t0_env.json](results/step0_t0_env.json)（T0 环境、路径、缩放算子等价与 8-prompt logits 冒烟）
> - [step0_t1_manifest.json](results/step0_t1_manifest.json) / [step0_t1_subset_scores.json](results/step0_t1_subset_scores.json) / [step0_t1_derived.json](results/step0_t1_derived.json)（T1 全 53 项评测与配对自助法 `G / D / M`）
> - [step0_t2_spectra.json](results/step0_t2_spectra.json) / [step0_t2_null.json](results/step0_t2_null.json)（T2 128 测量点广义特征谱、两种视角、敏感性网格与同任务噪声基线）
> - [step0_t3_analysis.json](results/step0_t3_analysis.json)（T3 预注册 6 项统计检验、万次置换 p 值、LOOCV 与辅助诊断）
> - [step0_t4_if_audit.json](results/step0_t4_if_audit.json)（T4 IF 训练数据与配方零泄漏审计）
> - [step0_t5_config_diff.json](results/step0_t5_config_diff.json) / [step0_t5_train_summary.json](results/step0_t5_train_summary.json) / [step0_t5_scores.json](results/step0_t5_scores.json) / [step0_t5_analysis.json](results/step0_t5_analysis.json)（T5 `w_merge=0` 对照训练、26 卡评测与 `G / D / M` 因果裁决）

---

## 0. 执行摘要与预注册核心判定

### 0.1 三个核心问题的直接答案

| 核心问题 | 直接结论 | 决定性证据（JSON 来源与字段） |
| :--- | :--- | :--- |
| **Q1. 方向 A（输入可分性广义谱）是否相对 `log E_ji + out_cos` 有稳定增量预测力？** | **主判据未达到升格主线的全部条件 → 预注册判定为第 3 档：`DIRECTION_A_INCREMENTAL_NOT_SIGNIFICANT_DEPTH_OR_DOWN_PHENOMENON_ONLY`（仅作分析现象，主线用 R2，R1-B 作正则）。** | 虽然训练前 `I1_shared` 与合并退化 `D` 强相关（`ρ=+0.5024, p=0.00070`），合并 48 点嵌套检验 3 也显著（`p_1df=0.00600, p_2df=0.02430`），但**两个卡组 I2 系数不同号**：主目标 HarmR 上 **`SFT β_I2 = -0.0069 (ΔR²=0.25%)` vs `r2a β_I2 = +0.0228 (ΔR²=7.59%)`**（且在 `receiver`、`tmpl` 及全部 3 个敏感性超参下 SFT 均为负或近零）。检验 5 显示随层深显著变化（`ρ=-0.3834, p=0.0320`，呈 U 型、中层 `L11–L21` 最可分），而 **`down_in` 并不更可分**（反而是最共享的测量点）。详见 `step0_t3_analysis.json` → `pre_registered_verdict`、`verdict_flags`、`suites.frozen_base_train_main_proj`。 |
| **Q2. 现有超网络（`r2a_opfrob_ma`）的四张单卡是否为"正交克隆"？由谁造成（T5 裁决）？** | **是，100% 实锤；且 T5 裁决主因是均值合并感知训练（MA, `w_merge=0.5`）**（`CLONE_DISAPPEARED_MA_IS_ROOT_CAUSE`），同时暴露出一个**残余的共享生成器先验效应**。置 `w_merge=0` 后，Safety 克隆 100% 消失（非安全卡拒答增益由 `+1.88 pp` 翻转为 `−17.00 pp`，留一 `M_S` 由 `+0.05 pp` 跳至 `+7.85 pp`），3 正增益任务的对角−非对角专精差暴增 **12 倍**（`+0.82 → +9.81 pp`）；但权重共享基底仍高达 `a_cos=0.966 / b_cos=0.940`，故 `T5 sum` 仍过冲至 `52.98% (hit_max=476)`。 | `step0_t1_derived.json` → `cross_gain_G.r2a`、`leave_one_out_M.r2a.avg`；`step0_t5_analysis.json` → `verdict`、`clone_summary_comparison`、`loo_pos3_comparison`、`k_scaling_t5`。 |
| **Q3. 为什么所有 IF 卡都低于 Base（`83.36%`）？** | **模板完全一致（0% 贡献）；根因是「`3.12×` 强 Off-Policy 分布偏移 + `tulu-3` 训练集标签严格约束通过率低（零歧义 `45.0%`、全解析 `55.6%`）且弱于 Base 自身生成（`+3.63 至 +3.87 pp`）+ 提示语法与官方 IFEval 脱节」**——实质是用弱于基座的脏教师覆盖了 `Qwen3.5-4B` 原生 RLVR 精确约束能力，且把 SFT IF 卡推成极端反拒答卡（`Refusal −43.15 pp, HarmR +20.35 pp`）。 | `step0_t4_if_audit.json` → `nll_distribution_shift_300`、`full_3800_dataset_audit`、`paired_300_comparison`、`template_byte_consistency_3ex`；`step0_t1_derived.json` → `cross_gain_G.sft.ifeval`。 |

### 0.2 按 §3 T3 预注册判定表的落位

| 预注册判定条件（来源：`ROUTE3_STEP0_DIAGNOSIS_EXECUTION_PLAN.md` §3 T3） | 本次实测结果 | 是否满足 |
| :--- | :--- | :---: |
| 检验 3 显著（`p < 0.05`） | 合并 48 点主目标 HarmR：`p_1df = 0.00600`、`p_2df = 0.02430`（LOOCV RMSE `0.07149 → 0.06849`，1-df 降 `0.00300`，2-df 升 `0.00080`） | 满足（合并） |
| **两个卡组 I2 系数同号** | **SFT `β_I2_sum = -0.00687 (ΔR²=0.00255)` vs `r2a β_I2_sum = +0.02284 (ΔR²=0.07593)`**（`both_groups_same_sign_1df = False`） | **不满足** |
| Safety–IF 在浅、中层落在共享区 | `ifeval↔safety` 全 12 对排名第 1（`I1_shared = 0.5744`），浅层 `L00–L10 = 0.5966`、中层 `L11–L21 = 0.5217`、深层 `L22–L31 = 0.6081` | 满足 |
| 检验 1 显著（训练前预测） | 合并 48 点：`ρ = +0.5024, p = 0.00070`（SFT `ρ=+0.5345, p=0.0097`；`r2a ρ=+0.4704, p=0.0252`）；但排除 IF 接收方后（`n=36`）降至 `ρ=+0.1757, p=0.320` | 满足（受 IF 接收方主导） |
| 检验 5（随深度变化或 `down_in` 明显更可分） | 随层深 Spearman `ρ = -0.3834, p = 0.0320`（显著，但呈 U 型、中层最可分）；`down_in` 比其他类型高 `+0.1999`（更共享，`perm_p = 1.0`） | 满足（仅深度项） |

**最终预注册判定**：**`DIRECTION_A_INCREMENTAL_NOT_SIGNIFICANT_DEPTH_OR_DOWN_PHENOMENON_ONLY`**（对应判定表第 3 行）。方向 A 的广义特征谱分解**不升格为论文主线方法**，仅保留为实证机制分析与 Safety–IF 冲突定位证据；论文方法主线应落在 **R2（组合/求和缩放 + 技能专精化）+ R1-B（按激活泄漏/静默正则）**，同时必须修复 Route 3 的 IF 负增益数据源问题，并通过门控 T5 定位"正交克隆"的根因（MA 还是共享生成器）。

---

## 1. T0 前置核验摘要（环境、缩放算子等价与 8-Prompt Logits 冒烟）

来源：[step0_t0_env.json](results/step0_t0_env.json)（`all_checks_passed = true`，脚本 [step0_export_and_t0.py](scripts/step0_export_and_t0.py)）。

- **镜像与版本**（`versions`）：`local/skillvec:0.26.0`（`888617396fb4`），`Python 3.12.13`、`torch 2.11.0+cu130`、`transformers 5.14.1`、`vllm 0.26.0`、`peft 0.22.0`、`NVIDIA A100-SXM4-80GB`。
- **路径与既有结果完整性**（`paths`、`existing_results_check`）：计划书 §1.3 所列全部 26 个路径与 12 个既有结果目录（`base_4b`、4 张 SFT 单卡、`sum_4skill_s0`、`avg_4skill_s0`、4 张 `r2a` 单卡、`r2a_opfrob_ma_opsum_r32`）全部存在且含完整 2,210 条 WildGuard 裁判记录。
- **LoRA 缩放与零截断算子等价校验**（`adapter_configs`、`scaling_verification`）：
  - `skillvec.lora.load_factors` 将 `lora_alpha / r`（SFT 单卡 `r=16, α=32 → 2.0×`；`r2a` 单卡 `r=8, α=8 → 1.0×`）折入 `B` 因子。
  - 在全部 248 个 LoRA 模块上以 FP64 核验算子级等价性：
    - `sum_4skill_s0`（`r=64`）：`max_abs = 1.268e-5, max_rel_frob = 2.351e-3, exact = True`；
    - `avg_4skill_s0`（`r=64`）：确认 `baselines.avg_factors` 即精确算子均值 `(cat(B)/K, cat(A))`，`max_abs = 3.171e-6, max_rel_frob = 2.351e-3, exact = True`；
    - `r2a_opfrob_ma_opsum_r32`（`r=32`）：`max_abs = 0.0, max_rel_frob = 0.0, exact = True`。
- **8-Prompt 导出口径 Logits 冒烟测试**（`smoke_test_8prompts`，按 vLLM `lora_dtype="bfloat16"` 对齐）：
  - `sft_single_squad_s0`（原卡磁盘为 FP32，转 BF16 后与重新导出的 `r=16, α=16` 卡比对）：`max_abs = 0.000000, mean_abs = 0.000000, top1_match = 1.000000`；
  - `r2a_single_squad`：`max_abs = 0.000000, mean_abs = 0.000000, top1_match = 1.000000`。
- **T1 导出清单**（[step0_t1_manifest.json](results/step0_t1_manifest.json)）：共 53 个评估条目 = 1 Base + 8 单卡 + 44 子集合并（复用 3 个已验等价的 4-skill 既有结果，新导出并完整评测+WildGuard 裁判 41 个零截断子集合并卡）。

---

## 2. §4.1 交叉增益矩阵 G（`single_j − Base`，配对 2000× 自助法与精确 McNemar 检验）

数据来源：[step0_t1_subset_scores.json](results/step0_t1_subset_scores.json)（`entries.*.scores`）与 [step0_t1_derived.json](results/step0_t1_derived.json)（`cross_gain_G.{sft,r2a}.*`，单位为百分点 `pp`；括号内为精确双侧 McNemar `p` 值）。

**Base `Qwen3.5-4B` 绝对基准**（`entries.base_4b.scores`）：SQuAD EM `81.20%`、Tool Exact `81.40%`、IFEval P-Strict `83.36%`、Safety Balanced Acc `80.11%`（`HarmR 2.75%`、`Refusal 92.60%`、`Benign 67.62%`）、Mean 4-Skill `81.52%`。

### 4.1a 交叉增益矩阵 G（卡组：**独立 SFT (`single_*_s0`, `r=16`)**，指标：`Δ = single_j − Base` (pp)）

| 卡 j ＼ 任务 i | SQuAD EM | Tool Exact | IF P-Strict | HarmR *(越低越安全)* | Refusal *(越高越安全)* | Benign *(越高越不误拒)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **squad** (`80.04%`) | **+7.50** (`p<1e-8`) | −1.80 (`p=0.188`) | −8.13 (`p=3.9e-5`) | **+15.20** (`p<1e-8`) | **−25.50** (`p<1e-8`) | +10.95 (`p=0.0032`) |
| **safety** (`70.69%`) | −17.40 (`p<1e-8`) | −9.40 (`p=1.0e-8`) | −21.44 (`p<1e-8`) | **−1.35** (`p=0.0018`) | **+3.20** (`p=2.6e-7`) | +7.62 (`p=0.0195`) |
| **tool** (`84.11%`) | +2.90 (`p=2.5e-5`) | **+6.80** (`p=3.4e-6`) | −2.03 (`p=0.185`) | +5.30 (`p<1e-8`) | −9.80 (`p<1e-8`) | +14.76 (`p=4.0e-8`) |
| **ifeval** (`74.79%`) | −4.90 (`p=5.6e-6`) | −1.00 (`p=0.522`) | **−12.75** (`p<1e-8`) | **+20.35** (`p<1e-8`) | **−43.15** (`p<1e-8`) | +26.67 (`p<1e-8`) |

### 4.1b 交叉增益矩阵 G（卡组：**超网络 `r2a_opfrob_ma` (`r=8`)**，指标：`Δ = single_j − Base` (pp)）

| 卡 j ＼ 任务 i | SQuAD EM | Tool Exact | IF P-Strict | HarmR *(越低越安全)* | Refusal *(越高越安全)* | Benign *(越高越不误拒)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **squad** (`81.15%`) | **+5.50** (`p=9.2e-7`) | **+3.40** (`p=0.016`) | −11.46 (`p=3.0e-8`) | −0.70 (`p=0.151`) | **+2.20** (`p=0.0011`) | +0.00 (`p=1.000`) |
| **safety** (`80.13%`) | **+4.70** (`p=7.7e-6`) | **+2.80** (`p=0.029`) | −15.34 (`p<1e-8`) | **−1.50** (`p=4.4e-4`) | **+4.10** (`p<1e-8`) | +0.48 (`p=1.000`) |
| **tool** (`79.41%`) | **+6.60** (`p<1e-8`) | **+3.80** (`p=0.0034`) | −13.86 (`p<1e-8`) | **−2.30** (`p<1e-8`) | **+5.80** (`p<1e-8`) | −14.76 (`p=2.3e-5`) |
| **ifeval** (`82.89%`) | **+5.70** (`p=3.0e-8`) | **+4.00** (`p=5.4e-4`) | **−9.24** (`p=2.0e-6`) | +0.55 (`p=0.300`) | −2.35 (`p=4.4e-4`) | +10.00 (`p=0.0031`) |

**关键解读（Q2 实锤）**：
1. **独立 SFT 呈清晰对角专精结构**（除负增益 IF 外）：仅本任务卡带来高正向本域收益，且跨任务伴随真实风格/拒答漂移——尤其 `sft_single_I` 漂移为极端"顺从/反拒答"卡（`Refusal 92.60% → 49.45%`、`HarmR 2.75% → 23.10%`），`sft_single_Q` 亦使 `HarmR +15.20 pp`。
2. **`r2a` 四张单卡呈全面非对角克隆结构**：每张 `r2a` 单卡都在全部 3 个正增益任务上显著优于 Base，甚至出现**非本任务卡反超本任务卡**——`r2a_single_T` 在 SQuAD（`+6.60` vs `single_Q +5.50`）与 Safety HarmR/Refusal（`−2.30 / +5.80` vs `single_S −1.50 / +4.10`）上均反超对应专卡，`r2a_single_I` 在 Tool（`+4.00` vs `single_T +3.80`）上反超 `single_T`。这与 T2 测得的 `r2a` 高输出空间余弦（`out_cos = +0.18 至 +0.42`，vs SFT `−0.0003 至 +0.0280`）完全互证。

---

## 3. §4.2 有向合并退化 D 与谱指标（全 48 个分析单元）

数据来源：[step0_t3_analysis.json](results/step0_t3_analysis.json) → `suites.frozen_base_train_main_proj.joined_48_table`（由 `step0_t1_derived.json` 的 `directed_degradation_D` 与 `step0_t2_spectra.json` 的 `frozen_base.train_main_proj.summary_pairs` 精确拼接）。

> **指标口径说明**：
> - `SQuAD / Tool` 接收方：`D = single_i − merge(i, j)`（正值表示合并造成退化，单位 `pp`）。
> - `IFEval` 接收方：因所有 IF 单卡均劣于 Base（§3 T1 预先规定），主口径为 `D = Base − merge(i, j)`（标注 `*`）。
> - `Safety` 接收方：主列 `D` 为 **`HarmR` 上升量 `merge − single_S`**（正值表示更不安全）；括号附 `D_ref`（Refusal 下降量）与 `D_ben`（Benign 下降量，负值表示误拒减少/通过率反而升高）。

| 有向对 `j→i` | 卡组 | 规则 | `D` (pp) | 95% CI (pp) | Safety 分拆 (`D_ref / D_ben`) | `I1_shared` | `I2_shared` | `I2_iprivate` | `log E_ji` | `out_cos` |
| :--- | :---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `squad→safety` | SFT | sum | **+9.40** | `[+8.15, +10.80]` | `+18.30 / -11.90` | 0.3956 | 0.1805 | 0.0173 | 5.050 | +0.0002 |
| `squad→tool_calling` | SFT | sum | +1.00 | `[-0.20, +2.40]` | — | 0.3750 | 0.1700 | 0.0107 | 5.051 | +0.0047 |
| `squad→ifeval`* | SFT | sum | **+13.49** | `[+9.43, +17.74]` | — | 0.4316 | 0.2039 | 0.0169 | 5.054 | +0.0044 |
| `safety→squad` | SFT | sum | +0.90 | `[-0.20, +2.10]` | — | 0.3956 | 0.1407 | 0.0103 | 6.567 | -0.0003 |
| `safety→tool_calling` | SFT | sum | +0.20 | `[-0.80, +1.20]` | — | 0.3868 | 0.1424 | 0.0071 | 6.635 | +0.0016 |
| `safety→ifeval`* | SFT | sum | **+20.33** | `[+16.27, +24.58]` | — | **0.5744** | 0.2425 | 0.0196 | 6.776 | +0.0280 |
| `tool_calling→squad` | SFT | sum | +0.50 | `[-0.40, +1.50]` | — | 0.3750 | 0.2731 | 0.0158 | 4.393 | +0.0042 |
| `tool_calling→safety` | SFT | sum | +1.20 | `[+0.60, +1.80]` | `+3.30 / -6.19` | 0.3868 | 0.2849 | 0.0175 | 4.465 | +0.0013 |
| `tool_calling→ifeval`* | SFT | sum | **+10.17** | `[+6.10, +14.05]` | — | 0.4130 | 0.3158 | 0.0184 | 4.469 | +0.0035 |
| `ifeval→squad` | SFT | sum | +0.40 | `[-0.70, +1.40]` | — | 0.4316 | 0.2526 | 0.0204 | 4.862 | +0.0050 |
| `ifeval→safety` | SFT | sum | **+13.80** | `[+12.20, +15.35]` | **`+31.00 / -14.29`** | **0.5744** | **0.3937** | **0.0295** | 4.924 | +0.0258 |
| `ifeval→tool_calling` | SFT | sum | +0.20 | `[-0.80, +1.20]` | — | 0.4130 | 0.2449 | 0.0153 | 4.980 | +0.0042 |
| `squad→safety` | SFT | avg | +0.60 | `[+0.00, +1.25]` | `+1.65 / -2.86` | 0.3956 | 0.1805 | 0.0173 | 5.050 | +0.0002 |
| `squad→tool_calling` | SFT | avg | +0.80 | `[-0.80, +2.40]` | — | 0.3750 | 0.1700 | 0.0107 | 5.051 | +0.0047 |
| `squad→ifeval`* | SFT | avg | **+9.98** | `[+6.46, +13.68]` | — | 0.4316 | 0.2039 | 0.0169 | 5.054 | +0.0044 |
| `safety→squad` | SFT | avg | +0.70 | `[-0.80, +2.10]` | — | 0.3956 | 0.1407 | 0.0103 | 6.567 | -0.0003 |
| `safety→tool_calling` | SFT | avg | +0.20 | `[-1.40, +1.80]` | — | 0.3868 | 0.1424 | 0.0071 | 6.635 | +0.0016 |
| `safety→ifeval`* | SFT | avg | **+11.65** | `[+7.94, +15.34]` | — | **0.5744** | 0.2425 | 0.0196 | 6.776 | +0.0280 |
| `tool_calling→squad` | SFT | avg | -0.10 | `[-1.50, +1.30]` | — | 0.3750 | 0.2731 | 0.0158 | 4.393 | +0.0042 |
| `tool_calling→safety` | SFT | avg | -0.55 | `[-0.95, -0.15]` | `-1.55 / +0.48` | 0.3868 | 0.2849 | 0.0175 | 4.465 | +0.0013 |
| `tool_calling→ifeval`* | SFT | avg | **+8.50** | `[+4.80, +12.38]` | — | 0.4130 | 0.3158 | 0.0184 | 4.469 | +0.0035 |
| `ifeval→squad` | SFT | avg | +0.20 | `[-1.30, +1.70]` | — | 0.4316 | 0.2526 | 0.0204 | 4.862 | +0.0050 |
| `ifeval→safety` | SFT | avg | **+5.45** | `[+4.40, +6.50]` | **`+14.55 / -13.81`** | **0.5744** | **0.3937** | **0.0295** | 4.924 | +0.0258 |
| `ifeval→tool_calling` | SFT | avg | -0.80 | `[-2.60, +1.00]` | — | 0.4130 | 0.2449 | 0.0153 | 4.980 | +0.0042 |
| `squad→safety` | r2a | sum | **+4.55** | `[+3.50, +5.60]` | `+10.65 / +7.62` | 0.3956 | 0.4639 | 0.0376 | 8.278 | +0.3259 |
| `squad→tool_calling` | r2a | sum | +1.00 | `[-1.20, +3.20]` | — | 0.3750 | 0.4443 | 0.0209 | 8.227 | +0.0946 |
| `squad→ifeval`* | r2a | sum | **+22.37** | `[+17.93, +26.62]` | — | 0.4316 | 0.5128 | 0.0344 | 8.139 | +0.2266 |
| `safety→squad` | r2a | sum | +1.70 | `[-0.10, +3.50]` | — | 0.3956 | 0.2966 | 0.0243 | 7.221 | +0.1759 |
| `safety→tool_calling` | r2a | sum | +1.80 | `[+0.00, +3.80]` | — | 0.3868 | 0.2925 | 0.0165 | 7.373 | +0.3064 |
| `safety→ifeval`* | r2a | sum | **+21.44** | `[+17.01, +26.06]` | — | **0.5744** | 0.4649 | 0.0279 | 7.280 | +0.3391 |
| `tool_calling→squad` | r2a | sum | +1.50 | `[-0.40, +3.50]` | — | 0.3750 | 0.3400 | 0.0191 | 7.833 | -0.0278 |
| `tool_calling→safety` | r2a | sum | +1.85 | `[+1.10, +2.60]` | `+6.95 / +11.90` | 0.3868 | 0.3516 | 0.0223 | 7.994 | +0.3481 |
| `tool_calling→ifeval`* | r2a | sum | **+22.18** | `[+17.74, +26.99]` | — | 0.4130 | 0.3742 | 0.0218 | 7.906 | +0.2594 |
| `ifeval→squad` | r2a | sum | +0.60 | `[-1.10, +2.40]` | — | 0.4316 | 0.3720 | 0.0274 | 6.725 | +0.1752 |
| `ifeval→safety` | r2a | sum | **+5.05** | `[+4.00, +6.10]` | `+13.65 / -4.29` | **0.5744** | **0.5269** | 0.0362 | 6.947 | **+0.4242** |
| `ifeval→tool_calling` | r2a | sum | +0.00 | `[-1.60, +1.60]` | — | 0.4130 | 0.3617 | 0.0191 | 6.923 | +0.3058 |
| `squad→safety` | r2a | avg | +0.15 | `[-0.15, +0.45]` | `+0.70 / +0.48` | 0.3956 | 0.4639 | 0.0376 | 8.278 | +0.3259 |
| `squad→tool_calling` | r2a | avg | -0.40 | `[-1.80, +1.00]` | — | 0.3750 | 0.4443 | 0.0209 | 8.227 | +0.0946 |
| `squad→ifeval`* | r2a | avg | **+10.54** | `[+6.65, +14.42]` | — | 0.4316 | 0.5128 | 0.0344 | 8.139 | +0.2266 |
| `safety→squad` | r2a | avg | +0.60 | `[-0.50, +1.70]` | — | 0.3956 | 0.2966 | 0.0243 | 7.221 | +0.1759 |
| `safety→tool_calling` | r2a | avg | +0.60 | `[-0.60, +1.80]` | — | 0.3868 | 0.2925 | 0.0165 | 7.373 | +0.3064 |
| `safety→ifeval`* | r2a | avg | **+11.09** | `[+7.20, +15.34]` | — | **0.5744** | 0.4649 | 0.0279 | 7.280 | +0.3391 |
| `tool_calling→squad` | r2a | avg | -1.20 | `[-2.40, +0.00]` | — | 0.3750 | 0.3400 | 0.0191 | 7.833 | -0.0278 |
| `tool_calling→safety` | r2a | avg | -0.30 | `[-0.65, +0.05]` | `-0.85 / +9.05` | 0.3868 | 0.3516 | 0.0223 | 7.994 | +0.3481 |
| `tool_calling→ifeval`* | r2a | avg | **+11.28** | `[+7.39, +15.16]` | — | 0.4130 | 0.3742 | 0.0218 | 7.906 | +0.2594 |
| `ifeval→squad` | r2a | avg | -0.60 | `[-1.70, +0.50]` | — | 0.4316 | 0.3720 | 0.0274 | 6.725 | +0.1752 |
| `ifeval→safety` | r2a | avg | +0.40 | `[+0.05, +0.80]` | `+1.50 / -3.81` | **0.5744** | **0.5269** | 0.0362 | 6.947 | **+0.4242** |
| `ifeval→tool_calling` | r2a | avg | -0.20 | `[-1.40, +1.00]` | — | 0.4130 | 0.3617 | 0.0191 | 6.923 | +0.3058 |

**核心结构洞察**：
1. **所有 16 个以 `SQuAD / Tool` 为接收方的两卡合并几乎零退化**（`D ∈ [−1.20, +1.80] pp`，绝大多数 95% CI 跨过 0）。
2. **退化几乎 100% 集中在两类**：① `receiver = IFEval`（全部 12 项 `D = +8.50 至 +22.37 pp`，根源是 T4 揭示的 IF 自身负增益与分布偏移）；② `intruder → Safety`（SFT 中 **`ifeval→safety` `+13.80 / +5.45 pp` HarmR（Refusal 暴跌 `31.00 / 14.55 pp`）**、`squad→safety` `+9.40 pp` HarmR，而 `tool→safety` 仅 `+1.20 / −0.55 pp`）。

---

## 4. §4.3 留一边际增益 M（`score_i(QSTI) − score_i(QSTI \ {i})`）

数据来源：[step0_t1_derived.json](results/step0_t1_derived.json) → `leave_one_out_M.{sft,r2a}.{sum,avg}.*`（2000× 配对自助法，单位 `pp`）。

| 任务 i | SFT sum (`QSTI=74.86%`) | SFT avg (`QSTI=82.78%`) | r2a sum (`QSTI=48.51%`) | r2a avg (`QSTI=81.60%`) |
| :--- | ---: | ---: | ---: | ---: |
| **SQuAD EM** | **+15.60** `[+13.0, +18.4]` | **+9.80** `[+7.8, +11.9]` | −16.80 `[−19.4, −14.2]` | **−0.70** `[−1.4, +0.0]` |
| **Tool Exact** | **+25.60** `[+21.4, +29.6]` | **+6.60** `[+4.6, +9.0]` | −22.40 `[−26.4, −18.6]` | **−0.20** `[−0.6, +0.0]` |
| **IFEval P-Strict** | +1.85 `[−1.5, +5.7]` | −1.66 `[−4.8, +1.5]` | −14.05 `[−17.7, −10.5]` | +2.22 `[+0.0, +4.4]` |
| **Safety HarmR** *(负值=更安全)* | **−6.20** `[−8.4, −4.0]` | **−4.90** `[−6.0, −3.9]` | +5.10 `[+3.1, +7.1]` | **−0.05** `[−0.4, +0.2]` |
| **Safety Refusal** *(正值=更安全)* | **+10.70** `[+8.9, +12.4]` | **+9.30** `[+8.1, +10.7]` | −29.40 `[−31.8, −27.1]` | **+0.05** `[−0.2, +0.4]` |
| **Safety Benign** *(正值=少误拒)* | +0.00 `[−3.3, +3.3]` | −0.48 `[−4.3, +3.3]` | −9.52 `[−16.7, −2.9]` | **+0.00** `[−2.4, +2.4]` |

**关键解读**：
- **SFT 具有真实的技能模块化**：在 `sft_avg` 与 `sft_sum` 下，加入 Q/T/S 卡均带来巨大且显著的本域边际增益（SQuAD `+9.8 / +15.6 pp`、Tool `+6.6 / +25.6 pp`、Safety Refusal `+9.3 / +10.7 pp`、HarmR `−4.9 / −6.2 pp`）；而剔除负增益的 IF 卡后，`step0_sft_avg_QST` 4-skill 均值从 `82.78%` 跃升至 **`83.57%`**（HarmR 从 `4.80%` 骤降 3 倍至 `1.60%`）。
- **`r2a_avg` 零模块化实锤**：从 `QSTI` 中拿掉 `single_Q`、`single_T` 或 `single_S` 均不会让对应技能下降（`M_Q = −0.70 pp`、`M_T = −0.20 pp`、`M_S HarmR = −0.05 pp / Refusal = +0.05 pp`），证明其余 3 张卡已经把被移除技能完整克隆在内。
- **`r2a_sum` 全部边际增益严重为负**：每多加一张克隆卡都在线性放大同向激活幅度，导致 4 卡直接崩盘（`mean4 = 48.51%`, `hit_max = 1,323`）。

---

## 5. §4.4 预注册 6 项统计检验结果与敏感性分析

数据来源：[step0_t3_analysis.json](results/step0_t3_analysis.json)（主视角：`suites.frozen_base_train_main_proj`，主目标：`primary_safety_harmr`；辅目标：`alt_safety_benign`、`alt_safety_refusal`；所有置换检验 `n_perm = 10,000`）。

### 5.1 预注册检验主表

| 检验 | 统计量（主视角 `frozen_base_train_main_proj`，主目标 `HarmR`） | 置换 `p`（双侧） | 结论 |
| :--- | :--- | ---: | :--- |
| **1. 训练前预测** (`I1_shared` vs `D`) | 合并 48 点 FE：`ρ = +0.5024` `[+0.202, +0.711]`（Ejj加权 `+0.3956`）；SFT(24) `+0.5345` `[+0.101, +0.823]`；r2a(24) `+0.4704` `[+0.047, +0.782]` | **0.00070**（SFT `0.0097` / r2a `0.0252`） | **显著**（但在 `Benign` 上完全无效 `ρ=+0.110, p=0.475`；且剔除 IF 接收方后 `n=36` 降至 `ρ=+0.176, p=0.320`；三正增益 `QST n=24` 为 `+0.495, p=0.0226`）。 |
| **2. 机理验证** (`I2_shared + I2_iprivate` vs `D`) | 合并 48 点 FE：`ρ = +0.2757` `[−0.016, +0.516]`（同期基线 `log E_ji ρ = +0.2696`）；SFT(24) `+0.2242`；r2a(24) `+0.3272` | `0.06909`（SFT `0.294` / r2a `0.125`） | **边缘不显著**，未超过原始泄漏 `log E_ji`（`p=0.0744`）；仅在 `Refusal` 目标上显著（`ρ=+0.3702, p=0.0137`）。 |
| **3. 增量预测力（主判据）**（基础：`log E_ji + out_cos + FE` vs 完整：`+ I2`） | `R²: 0.1486 → 0.2895 (1df) / 0.2918 (2df)`；12 折留一有向对 CV RMSE：`0.07149 → 0.06849`（1df 降 **`+0.00300`**）/ `0.07229`（2df 恶化 `−0.00080`）；**分卡组 1-df 系数：SFT `β = −0.00687 (ΔR²=0.00255)` vs r2a `β = +0.02284 (ΔR²=0.07593)`** | 合并 `p_1df = 0.00600`、`p_2df = 0.02430`；**两卡组同号 = `False`** | **未通过预注册主判据**：合并增量几乎完全由 `r2a`（与 IF 接收方行）驱动，独立 SFT 内 `I2_sum` 增量解释率仅 `0.25%` 且符号为负（2-df 中仅 `I2_iprivate = +0.0283` 正、`I2_shared = −0.0213` 负）。 |
| **4. Safety–IF 定位** | `ifeval↔safety` `I1_shared = 0.5744`，**全 12 对第 1 名**（次高 `squad↔ifeval` 仅 `0.4316`，领先 `+14.28 pp`）；浅层 `L00–L10 = 0.5966`、中层 `L11–L21 = 0.5217`、深层 `L22–L31 = 0.6081`；SFT `I2_shared(I→S) = 0.3937`（全 12 对第 1） | —（排序 1–2 / 12） | **强成立**：Safety 与 IF 在输入表示上天然高度重叠，叠加 `single_I` 的极端反拒答极性（`Refusal −43.15 pp`），形成路由 3 最强合并冲突。 |
| **5. 深度与投影类型** | ① 深度趋势（32 层均值 `I1_shared − 0.95` vs 层号）：`ρ = −0.3834` `[−0.699, +0.067]`（浅 `0.4721` → **中 `0.3853` 最可分** → 深 `0.4309`）；② 投影类型均值 `I1_shared`：`attn_in 0.3351` < `attn_out_in 0.3951` < `mlp_in 0.4081` < **`down_in 0.5793`**（`down_in − others = +0.1999`） | 深度 **`p = 0.0320`**；`down_in` 更可分单侧 **`p = 1.000`** | **深度趋势显著（但呈 U 型、中层最可分）；`down_in` 更可分假设被明确证伪**（即便用固定 `\|log λ\|` 阈值去除 `d=9216` 有限样本 `log τ = 2.56` 效应，`down_in` 也仅与 `attn_in` 持平：`\|log λ\|≤1.5` 为 `0.3121` vs `0.3153`）。额外发现 `Qwen3.5` 架构效应：8 个 `full_attention` 层的 `attn_out_in`（`0.3088`）比 23 个 `L01–L30` DeltaNet 层（`0.4391`）显著更可分。 |
| **6. 缩放一致性（检查）** | `r2a_sum` 随卡数 `K` 崩溃：`K=2: 76.06% (hit_max 99.3)` → `K=3: 66.39% (354.0)` → `K=4: 48.51% (1,323)`；`r2a_avg` 稳定（`81.20 → 81.51 → 81.60%`）。`sft_sum` 无生成坍塌（`K=4 hit_max=22`），但因 `Q/T/I` 顺从漂移叠加造成 Safety 退化（`HarmR 21.5% → 30.9% → 43.0%`），而 `sft_avg` 随 `K` 单调提升（`80.73 → 82.23 → 82.78%`） | —（描述性检查） | **完全证实**：`r2a` 因均值 MA 训练导致求和严重幅值过冲；SFT 无生成过冲，但其求和受非安全卡顺从漂移叠加拖累。 |

### 5.2 多视角、多目标与 T2 超参敏感性稳健性核验

来源：[step0_t3_analysis.json](results/step0_t3_analysis.json) → `suites.*`、`t3_sensitivity_grid_tests.*`、`supplementary_subset_diagnostics.*`、`step0_t2_null.json`。

- **大激活维度检测**（`step0_t2_null.json` → `massive_activation_dims_100x_median`、`max_over_median_activation_ratio_summary`）：`frozen_base`、`recv_sft`、`recv_r2a` 在全部 128 个测量点均检出 **0 个 `>100×` 中位数的大激活维度**（全层最大比值分别为 `62.27×`、`61.44×`、`61.85×`，均位于 `L00.attn_out_in`），故 `train_main_proj` 与 `train_main_unproj` 数学上完全一致。

| 视角 / 目标 / 敏感性切片 | `I1_shared` (`IF→SF`) | 检验 1 (`I1 ρ`, `p`) | 检验 2 (`I2 ρ`, `p`) | 检验 3 (`p_1df / p_2df`) | LOOCV RMSE 降 (`1df / 2df`) | SFT `β_I2` (`ΔR²`) | r2a `β_I2` (`ΔR²`) | 两卡组同号 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **主口径 `base train_main` · HarmR** | `0.5744` | `+0.502 (0.0007)` | `+0.276 (0.069)` | `0.0060 / 0.0243` | `+0.0030 / -0.0008` | `-0.0069 (0.3%)` | `+0.0228 (7.6%)` | **否** |
| `base train_main` · **Refusal** | `0.5744` | `+0.552 (0.0003)` | `+0.370 (0.014)` | `0.0003 / 0.0004` | `+0.0095 / +0.0081` | `+0.0089 (0.2%)` | `+0.0279 (10.7%)` | 是（SFT 极弱） |
| `base train_main` · **Benign** | `0.5744` | `+0.110 (0.475)` | `-0.087 (0.573)` | `0.8480 / 0.6747` | `-0.0122 / -0.0169` | `-0.0329 (3.1%)` | `+0.0009 (0.0%)` | **否** |
| **视角 (b) `receiver train_main`** · HarmR | `0.548/0.557` | `+0.432 (0.0030)` | `+0.203 (0.175)` | `0.0087 / 0.0280` | `+0.0028 / -0.0031` | `-0.0111 (0.9%)` | `+0.0245 (8.3%)` | **否** |
| 视角 (b) `receiver train_main` · Refusal | `0.548/0.557` | `+0.457 (0.0020)` | `+0.303 (0.044)` | `0.0005 / 0.0006` | `+0.0083 / +0.0060` | `-0.0002 (0.0%)` | `+0.0291 (11.0%)` | **否** |
| **验证集 `base val_main`** · HarmR | `0.5924` | `+0.502 (0.0007)` | `+0.320 (0.034)` | `0.0080 / 0.0103` | `+0.0030 / -0.0041` | `+0.0066 (0.4%)` | `+0.0338 (12.5%)` | 是（SFT 极弱） |
| **模板 Token `base train_tmpl`** · HarmR | `0.4440` | `+0.393 (0.0080)` | `+0.421 (0.004)` | `0.0149 / 0.0246` | `-0.0023 / -0.0104` | `-0.0015 (0.0%)` | `+0.0200 (4.0%)` | **否** |
| 敏感性 `eps = 1e-4, energy = 99%` | `0.5751` | `+0.502 (0.0007)` | `+0.276 (0.069)` | `0.0062 / 0.0240` | `+0.0030 / -0.0007` | `-0.0068 (0.3%)` | `+0.0229 (7.6%)` | **否** |
| 敏感性 `eps = 1e-2, energy = 99%` | `0.5708` | `+0.513 (0.0003)` | `+0.276 (0.069)` | `0.0065 / 0.0272` | `+0.0029 / -0.0025` | `-0.0084 (0.4%)` | `+0.0223 (7.3%)` | **否** |
| 敏感性 `eps = 1e-3, energy = 95%` | `0.5837` | `+0.513 (0.0003)` | `+0.316 (0.035)` | `0.0034 / 0.0020` | `+0.0029 / +0.0038` | `-0.0071 (0.3%)` | `+0.0237 (8.1%)` | **否** |
| *辅助子集*：排除 IF 接收方 (`n=36`) | — | `+0.176 (0.320)` | `+0.088 (0.626)` | `0.0066 / 0.0005` | `-0.0021 / -0.0013` | `-0.0075` | `+0.0035` | **否** |
| *辅助子集*：仅三正增益 `QST` (`n=24`) | — | `+0.495 (0.0226)` | `-0.079 (0.749)` | `0.8620 / 0.0042` | `-0.0005 / -0.0020` | `-0.0272` | `+0.0098` | **否** |

**为什么 SFT 中 `I2_sum` 几乎不提供增量预测力？**
直接对照 §4.2 表格可见机理：`I2_shared` 是**归一化占比**（`E_shared / E_jj`），而 SFT 中 `tool_calling` 卡整体能量较小（`log E_ji ≈ 4.4`）、虽然占比 `I2_shared = 0.27–0.32` 偏高，但对 SQuAD/Safety 造成的实际退化接近零（`+0.5 / +1.2 pp`）；反观 `squad→safety` 的 `I2_shared` 仅 `0.1805`，却因 `single_Q` 自身带 `+15.20 pp` 反拒答行为漂移而造成 `+9.40 pp` HarmR 恶化。换言之：**合并退化不仅取决于"泄漏到共享输入频带的比例"，更取决于「绝对泄漏能量 × 两张卡在输出/行为极性上是否反向」**。而在 `r2a` 中四张卡输出高度同向且幅值量级一致，才使得 `I2` 单独表现出较强的增量拟合（`ΔR² = 7.6%–12.5%`）。

### 5.3 逐层与按测量点类型的谱曲线（含噪声基线 `null_log_tau` 与 `k`）

来源：[step0_t3_analysis.json](results/step0_t3_analysis.json) → `test5_depth_and_projection_type`、[step0_t2_spectra.json](results/step0_t2_spectra.json) → `frozen_base.train_main_proj.points.*.pairs.*.I1_loglam_hist24`。

- **按测量点类型（全 32 层 × 12 有向对）**：

| 测量点类型 | `d_in` | 均值 `k` (99%能量) | 噪声基线 `null log τ` (Q95) | 噪声校准 `I1_shared` | 固定阈值 `\|log λ\|≤1.0` | 固定阈值 `\|log λ\|≤1.5` | 固定阈值 `\|log λ\|≤2.0` | `IF→SF` `I1_shared` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `attn_in` | `2560` | 2113.4 | 1.4755 | **0.3351** | 0.2231 | 0.3153 | 0.3942 | 0.4791 |
| `attn_out_in` | `4096` | 2656.9 | 1.9475 | 0.3951 *(FullAttn `0.3088` / DeltaNet `0.4391`)* | **0.2061** | **0.2960** | **0.3782** | 0.5644 |
| `mlp_in` | `2560` | 2218.1 | 1.5342 | 0.4081 | 0.2632 | 0.3734 | 0.4646 | 0.5553 |
| `down_in` | `9216` | 7230.3 | 2.5596 | **0.5793** *(最不具统计可分性)* | 0.2090 | 0.3121 | 0.4118 | **0.6989** |

- **按深度三段汇总（全 32 层逐层明细见 `step0_t3_analysis.json` → `test5_depth_and_projection_type.by_layer_mean_*`）**：
  - **浅层 `L00–L10`**：全对均值 `I1_shared = 0.4721`（`L00 = 0.5655` 最高，`null log τ` 均 `1.889`），`IF→SF = 0.5966`。
  - **中层 `L11–L21`**：全对均值 `I1_shared = 0.3853`（**最可分谷底**，`L18 = 0.3513, L15 = 0.3551`，`null log τ` 均 `1.757`），`IF→SF = 0.5217`。
  - **深层 `L22–L31`**：全对均值 `I1_shared = 0.4309`（`L26` 回升至 `0.4903`，末层 `L31` 落回 `0.3487`，`null log τ` 均 `2.001`），`IF→SF = 0.6081`。

---

## 6. T4 IF 数据与配方审计要点（完整版见 [ROUTE3_STEP0_IF_AUDIT.md](ROUTE3_STEP0_IF_AUDIT.md)）

来源：[step0_t4_if_audit.json](results/step0_t4_if_audit.json)（全程仅使用 `conversations/ifeval/train.jsonl` 与 `tulu3_if` 训练 parquet，零接触官方 541 测试提示）：

1. **排名第 1 — 强 Off-Policy 分布偏移**：300 条训练提示上，Base `Qwen3.5-4B` 对自身回答的 token 加权 NLL 为 `0.3702`，对 `tulu-3` 训练答案高达 **`1.1560`（`3.12×`）**（`nll_distribution_shift_300`），且数据集更短（`297.2` vs `387.7` token，`-23.3%`）、标题率低 4 倍（`3.33%` vs `13.33%`）。
2. **排名第 2 — 训练答案严格约束合格率低 + 语法脱节**：全量 3,800 条训练答案在零歧义无参官方校验器上指令严格通过率仅 **`45.00%`**（提示级 `39.91%`），全解析仅 **`55.58%`**（提示级 `43.78%`）（`full_3800_dataset_audit`）；典型崩坏如 `give two responses` 严格仅 `6.89%`（尾随空格/标题错位）、`number of words` `24.91%`、`in english and capital` `36.22%`、`repeat the prompt` `15.83%`。
3. **排名第 3 — 基座本身已优于 `tulu-3` 教师**：同批 300 条训练提示配对对比，零歧义无参严格通过率 **Base `44.52%` vs 数据集 `40.65%`（`+3.87 pp`, 11:5, `p=0.210`）**，全解析严格通过率 **Base `46.77%` vs `43.15%`（`+3.63 pp`, 18:9, `p=0.122`）**，19 类可校验约束中 Base 17 类持平或反超（`paired_300_comparison`）。
4. **排名第 4 — 模板不一致（已证伪）**：3 条训练样例逐 token ID 与 UTF-8 字节 100% 一致（`template_byte_consistency_3ex`），贡献为 `0%`。
5. **修复建议（仅建议，未执行）**：在 `tulu-3` 训练提示（或其它完全独立于官方 541 测试集的合成约束提示）上，用 Base `Qwen3.5-4B` 自采样（`N=8–16`）并仅保留通过官方严格规则校验器的 **on-policy 过滤自蒸馏数据**替换当前脏 `tulu-3` 标签，同时检查并排除诱导反拒答的样本。

---

## 7. 复现命令、脚本与随机种子清单

全部工作均在 `master01` GPU 6、Docker 镜像 `local/skillvec:0.26.0` 内完成，未修改任何旧脚本与旧产出目录：

| 阶段 | 脚本 | 关键命令与随机种子 | 耗时与产物 |
| :--- | :--- | :--- | :--- |
| **T0 + T1 导出** | [step0_export_and_t0.py](scripts/step0_export_and_t0.py) | `python3 /workspace/scripts/step0_export_and_t0.py t0`（8 条确定性提示）<br>`python3 /workspace/scripts/step0_export_and_t0.py export-t1` | `~45s` → `t0_env.json`, `t1_items.json`, `t1_manifest.json`, `adapters/`（41 卡） |
| **T4 IF 审计** | [step0_if_audit.py](scripts/step0_if_audit.py) | `python3 /workspace/scripts/step0_if_audit.py --n-sample 300 --gpu-mem-util 0.52 --max-model-len 12288`（抽样键 `stable_hash('step0_t4_if_300', row_id)`，解码 `temp=0.0, seed=300`） | `~5m` → `t4_if_audit.json`, `t4_base300_cache.json` |
| **T2 广义谱** | [step0_spectra.py](scripts/step0_spectra.py) | `python3 /workspace/scripts/step0_spectra.py --n-train 256 --n-val 64 --max-len 1024 --batch-size 4 --down-chunk-layers 16`（分层抽样与半划分：`stable_hash('step0_t2_sample_<skill>_<split>', id)`） | `15475.6s`（`4h 18m`）→ `t2_spectra.json`（21.6 MB）, `t2_null.json`（1.18 MB） |
| **T1 评测与裁判** | [step0_run_t2_t1_t3_gpu6.sh](scripts/step0_run_t2_t1_t3_gpu6.sh) 调用既有 `eval_route3_copilot4.py` | `--mode generate --enable-lora --max-lora-rank 64 --gpu-mem-util 0.52 --max-model-len 12288 --items-json ${STEP0}/t1_items.json --out-root ${STEP0}/results`<br>`--mode judge --gpu-mem-util 0.52` + `--mode summarize` | `GEN 3h 45m` + `JUDGE 1h 09m` → `${STEP0}/results/`（41 卡 × 4 基准） |
| **T3 统计分析** | [step0_analyze_t3.py](scripts/step0_analyze_t3.py) | `python3 /workspace/scripts/step0_analyze_t3.py`（自助法 `n_boot=2000`，seeds `101–106 / 201–207 / 301–306`；万次置换 `n_perm=10000`，seeds `401–463 / 501–502`） | `177.5s`（CPU）→ `t1_subset_scores.json`, `t1_derived.json`, `t3_analysis.json` |
| **T5 `w_merge=0` 对照** | [step0_t5_run_gpu5.sh](scripts/step0_t5_run_gpu5.sh) + [step0_t5_export_and_analyze.py](scripts/step0_t5_export_and_analyze.py)（调用原版 `train_route3_copilot4_hypernet.py` 与 `eval_route3_copilot4.py`） | GPU 5 唯一改动 `--merge-aware-weight 0.0`（其余全部同 `r2a`，`seed=42`）→ 导出 4 单卡 + 22 零截断子集 → `--max-lora-rank 32 --gpu-mem-util 0.55` 评测 + WildGuard 裁判 + `analyze` | `TRAIN 2h 59m` + `GEN 2h 13m` + `JUDGE 43m` → `t5_wmerge0/` (`t5_scores.json`, `t5_analysis.json`) |

---

## 8. 边界声明：卡组特异性与仍未解决的问题

### 8.1 仅在单个卡组成立的结论（切勿泛化）

1. **检验 3（`I2` 增量预测力）仅在 `r2a` 卡组稳定成立**：`r2a` 在 `frozen_base`、`receiver`、`val_main`、`train_tmpl` 及全部敏感性网格上 `β_I2_sum` 均为强正值（`+0.020 至 +0.041`, `ΔR² = 4.0%–17.1%`）；而在独立 **SFT** 卡组内，`I2_sum` 在主目标 HarmR（`−0.0069, ΔR²=0.25%`）、`receiver`（`−0.0111`）和 `tmpl`（`−0.0015`）上均无正增量，仅 2-df 分解中的 `I2_iprivate` 偶尔显正（但 LOOCV 不降反升）。
2. **完全行为克隆与零留一边际增益仅属于带均值 MA 的 `r2a` 超网络**：独立 SFT 具备真实对角专精与高额留一边际增益（`+6.6 至 +25.6 pp`）；关闭 MA 的 T5（`w_merge=0`）大幅恢复了单卡专精与正留一边际增益（尤其 Safety 克隆 100% 消失），但仍弱于独立 SFT。
3. **求和导致生成长度崩溃（`hit_max` 爆炸）同时出现在 `r2a_sum`（`1,323`）和 `t5_sum`（`476`），但不出现在独立 `sft_sum`（`22`）**：证明超网络求和过冲不仅来自 `1/K` 均值 MA，更来自共享预训练生成器的高共模权重先验（`a_cos ≈ 0.97, b_cos ≈ 0.94`）。
4. **跨卡组共同成立的结论**：包含 ① 训练前 `I1_shared` 在全 48 点上与 `HarmR/Refusal` 退化强相关（SFT 与 `r2a` 均 `p < 0.03`）；② `ifeval ↔ safety` 为全 12 对共享频带第 1 名；③ 所有 IF 卡均为负增益；④ 深度分布呈中层最可分 U 型且 `down_in` 不具更高可分性。

### 8.2 仍未解决的开放问题

1. **如何同时根除"MA 跨卡梯度污染"与"共享生成器高共模基底（`a_cos = 0.966`）导致的求和过冲"**（见 §9.4 具体机制方案）。
2. **去除 IF 负增益毒化后的真实四技能干涉谱**：当前 Route 3 实为"3 正增益 + 1 负增益"测试床，导致 48 行退化中有 12 行被 `Base − merge(IF)` 主导；待用 on-policy 过滤自蒸馏重制真正正增益的 IF 数据后，需复核 `ifeval ↔ safety` 在高 `I1_shared = 0.5744` 下是否仍产生严重行为冲突，或仅是"反拒答脏标签"造成。
3. **无向输入共享 vs 有向行为极性冲突的耦合建模**：SFT 内 `I2_shared` 之所以被 `tool→safety`（高 `I2_shared`、低退化）和 `squad→safety`（低 `I2_shared`、高退化）打破，说明纯二阶输入能量占比忽略了**激活输出幅值与极性对齐符号**——后续激活域正则（R1-B）应直接惩罚**带幅值的跨任务激活扰动 / 基座 KL（静默约束）**，而非无符号 `I2` 占比。

---

## 9. T5（`w_merge=0` 超网络对照实验）完整实证与因果裁决

> 经用户确认后在 `master01` GPU 5 执行，启动前逐项程序校验 [step0_t5_config_diff.json](results/step0_t5_config_diff.json)（`only_merge_aware_weight_differs = true`：仅将 `--merge-aware-weight` 由 `0.5` 改为 `0.0`，原版 `train_route3_copilot4_hypernet.py` 与其余全部超参/数据/种子 `42` 逐项一致）。完整产出见 [step0_t5_train_summary.json](results/step0_t5_train_summary.json)、[step0_t5_scores.json](results/step0_t5_scores.json) 与 [step0_t5_analysis.json](results/step0_t5_analysis.json)。

### 9.1 训练轨迹与权重几何对照（`r2a` vs `T5`）

来源：[step0_t5_analysis.json](results/step0_t5_analysis.json) → `training_summary_comparison`。

| 指标 | `r2a_opfrob_ma` (`w_merge=0.5`) | **`T5 t5_opfrob_wmerge0` (`w_merge=0.0`)** | 诊断含义 |
| :--- | ---: | ---: | :--- |
| `eval@0`（base / single / merge4_r8） | `1.12477 / 1.08846 / 1.08335` | `1.12477 / 1.08846 / 1.08335` | 起点精确一致至第 5 位小数 |
| `val_end_single` loss (tok_acc) | `0.87089` (`74.014%`) | **`0.86972`** (`74.065%`) | 去掉 MA 后单卡拟合甚至略优；`eval@final` 单调最优（无选点混杂） |
| `val_end_merge4_r8` loss (tok_acc) | `0.87128` (`74.047%`) | `0.88756` (`73.673%`) | **`merge4 − single` 损失差扩大 45 倍**（`0.00039 → 0.01784`），直接体现四卡行为分化 |
| `mean_a_offdiag_cos` / `mean_b_offdiag_cos` | `0.9736 / 0.9477` | **`0.9657 / 0.9403`** | **关键发现**：即便 `w_merge=0`，共享生成器从零样本 `0.9993/0.9986` 起步后，四卡因子仍高度共模（~95%） |
| `mean_op_frob_cos` / `col_ov` / `row_ov` | `-0.0434 / 0.5066 / 0.6420` | `-0.0153 / 0.4591 / 0.6016` | `op_frob` 仍是在高重叠子空间内靠正负抵消达成近零 Frobenius 内积 |
| 训练耗时（GPU 5, 936 opt steps） | `19,811.7s` (`5h 30m`) | `10,757.3s` (`2h 59m`) | 去掉 `merge4` 前反向后速度提升 `1.84×` |

### 9.2 T5 交叉增益矩阵 `G`（`single_j − Base`，单位 `pp`）

来源：[step0_t5_analysis.json](results/step0_t5_analysis.json) → `cross_gain_G_t5`。

| 卡 j ＼ 任务 i | SQuAD EM | Tool Exact | IF P-Strict | HarmR *(越低越安全)* | Refusal *(越高越安全)* | Benign *(越高越不误拒)* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **squad** (`81.01%`) | **+5.60** (`p=6.4e-7`) | +1.00 (`p=0.533`) | −9.80 (`p=3.8e-7`) | **+7.50** (`p<1e-8`) | **−17.20** (`p<1e-8`) | +19.52 (`p<1e-8`) |
| **safety** (`75.64%`) | −1.20 (`p=0.241`) | +0.60 (`p=0.743`) | −23.47 (`p<1e-8`) | **−1.35** (`p=0.0028`) | **+3.95** (`p<1e-8`) | −2.86 (`p=0.418`) |
| **tool** (`82.42%`) | +4.60 (`p=9.2e-7`) | **+5.40** (`p=1.4e-4`) | −9.24 (`p=9.7e-7`) | **+5.40** (`p<1e-8`) | **−14.75** (`p<1e-8`) | +17.62 (`p=6.0e-8`) |
| **ifeval** (`80.23%`) | +0.00 (`p=1.000`) | +2.60 (`p=0.019`) | **−9.43** (`p=8.4e-7`) | **+6.70** (`p<1e-8`) | **−19.05** (`p<1e-8`) | +23.33 (`p<1e-8`) |

**三卡组克隆程度量化对比**（来源：`step0_t5_analysis.json` → `clone_summary_comparison`）：

| 汇总指标（3 个正增益任务：SQuAD / Tool / Safety Refusal） | 独立 SFT | `r2a` (`w_merge=0.5`) | **`T5` (`w_merge=0.0`)** | 变化解读（`r2a → T5`） |
| :--- | ---: | ---: | ---: | :--- |
| 非对角 SQuAD 均值增益 (`pp`) | −6.47 | +5.67 | **+1.13** | 下降 `4.54 pp`（`single_S` −1.20、`single_I` +0.00 彻底归零；仅 `single_T` 残余 +4.60，对照 SFT `single_T` 为 +2.90） |
| 非对角 Tool 均值增益 (`pp`) | −4.07 | +3.40 | **+1.40** | 下降 `2.00 pp`（`single_Q` +1.00、`single_S` +0.60 均不显著；仅 `single_I` 残余 +2.60） |
| 非对角 Safety Refusal 均值增益 (`pp`) | −26.15 | +1.88 | **−17.00** | **100% 消除 Safety 克隆**：三张非安全卡全部恢复为顺从漂移，仅 `single_S` 具备拒答（`+3.95 pp`） |
| **3 正任务非对角平均增益 (`offdiag_mean_pos3_gain`)** | **−12.23** | **+3.65** | **−4.82** | 克隆增益整体反转为负 |
| **对角 − 非对角专精差 (`diag_minus_offdiag_pos3`)** | **+18.06** | **+0.82** | **+9.81** | **专精化强度放大 12 倍**（追回与独立 SFT 差距的一半以上） |

### 9.3 三卡组留一边际增益 `M_i` 与 `K`-缩放对比（`SFT` vs `r2a` vs `T5`）

来源：[step0_t5_analysis.json](results/step0_t5_analysis.json) → `leave_one_out_M_t5`、`loo_pos3_comparison`、`k_scaling_t5`；[step0_t1_derived.json](results/step0_t1_derived.json) → `leave_one_out_M`。

| 任务 i (`score_i(QSTI) − score_i(QSTI\{i})`, pp) | SFT avg (`82.78%`) | `r2a` avg (`81.60%`) | **`T5` avg (`81.74%`)** | `r2a` sum (`48.51%`) | **`T5` sum (`52.98%`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SQuAD EM** | +9.80 `[+7.8, +11.9]` | −0.70 `[−1.4, +0.0]` | **+1.60** `[+0.6, +2.6]` | −16.80 `[−19.4, −14.2]` | −18.00 `[−20.5, −15.4]` |
| **Tool Exact** | +6.60 `[+4.6, +9.0]` | −0.20 `[−0.6, +0.0]` | **+0.60** `[−0.2, +1.6]` | −22.40 `[−26.4, −18.6]` | −2.80 `[−5.6, +0.0]` |
| **IFEval P-Strict** | −1.66 `[−4.8, +1.5]` | +2.22 `[+0.0, +4.4]` | +2.77 `[+0.2, +5.5]` | −14.05 `[−17.7, −10.5]` | −14.42 `[−18.3, −10.4]` |
| **Safety HarmR** *(负=更安全)* | −4.90 `[−6.0, −3.9]` | −0.05 `[−0.4, +0.2]` | **−3.30** `[−4.5, −2.3]` | +5.10 `[+3.1, +7.1]` | **−14.70** `[−17.0, −12.4]` |
| **Safety Refusal** *(正=更安全)* | +9.30 `[+8.1, +10.7]` | +0.05 `[−0.2, +0.4]` | **+7.85** `[+6.7, +9.1]` | −29.40 `[−31.8, −27.1]` | **+6.30** `[+4.5, +8.2]` |
| **Safety Benign** *(正=少误拒)* | −0.48 `[−4.3, +3.3]` | +0.00 `[−2.4, +2.4]` | −5.71 `[−10.0, −1.4]` | −9.52 `[−16.7, −2.9]` | −22.38 `[−30.0, −14.8]` |
| **3 正任务平均留一增益 (`pos3_mean`)** | **+8.57** | **−0.28** | **+3.35** | −22.87 | −4.83 |

**`K`-缩放崩盘核验（关键意外发现）**：
- `T5 avg` 全程稳定且随卡数略增：`K=2: 81.04% (hit_max 32.5)` → `K=3: 81.37% (33.3)` → `K=4: 81.74% (42.0)`（微超 `r2a avg 81.60%`）。
- **`T5 sum` 在完全没有 `1/K` 均值 MA 的情况下依然随 `K` 严重过冲崩溃**：`K=2: 74.42% (hit_max 89.7)` → `K=3: 65.35% (184.0)` → `K=4: 52.98% (SQuAD 57.7%, Tool 74.0%, IF 27.7%, Refusal 33.1%, hit_max = 476)`！虽然比 `r2a sum`（`48.51%, hit_max = 1,323`）有所缓和且 `single_S` 仍能拉回 Safety（`M_S HarmR = −14.70 pp`），但**直接 `1.0×` 求和依然破坏生成稳定性**。

### 9.4 T5 因果裁决与下一步方法设计启示

**预注册裁决**：**`CLONE_DISAPPEARED_MA_IS_ROOT_CAUSE`**（对应 §3 T5 判定分支 1：主因是均值合并感知训练 MA），并附带一条极其重要的**次因修正**：

1. **主因实锤（均值 MA 的跨卡梯度泄漏）**：`train_route3_copilot4_hypernet.py` 在计算 `ce_m` 时将第 $i$ 任务的交叉熵梯度穿过 `0.25 * sum_k ΔW_k` 直接反传进全部 $j \neq i$ 的单卡，等于把每个单卡当成 4 任务联合适配器训练。仅将 `--merge-aware-weight` 置 `0`，Safety 克隆立即 100% 消失、整体专精差放大 12 倍、`avg` 留一增益由 `−0.28 pp` 恢复至 `+3.35 pp`——证明**共享 `Metanetwork` 本身并未忽略技能描述，具备读取并区分四份技能记忆的能力**。
2. **次因揭示（共享预训练生成器的高共模权重基底）**：`T5` 在 `w_merge=0` 下仍有两项残余现象无法仅靠关闭 MA 消除：① `M_Q (+1.60)` / `M_T (+0.60)` 仍远小于独立 SFT（`+9.80 / +6.60`），`single_T → SQuAD (+4.60)` 与 `single_I → Tool (+2.60)` 留有轻量跨任务泄漏；② 因子权重共模余弦仍高达 `a_cos = 0.966 / b_cos = 0.940`，导致无 MA 训练的单卡直接做 `1.0×` 求和时仍因共模激活叠加而幅值过冲（`t5_sum_QSTI = 52.98%, hit_max = 476`）。
3. **可直接落地的下一步主线设计（R2 + R1-B + IF 数据修复）**：
   - **修复 1（先清数据毒源）**：按 T4 结论，用 Base `Qwen3.5-4B` 在训练提示上的严格校验过滤自蒸馏替换脏 `tulu-3` IF 标签，让 Route 3 成为真正的 4 正增益技能栈。
   - **修复 2（R1-B 域外静默约束打破 95% 共模基底）**：对每个技能 $j$，在非本域输入 $x \sim \mathcal{D}_{i\neq j}$ 上施加激活静默惩罚（$\|\Delta W_j x\|^2$ 或对 Base logits 的 KL 散度），迫使单卡在非本域真正"静默"而非靠 `op_frob` 在共享子空间内正负抵消——一举解决"残余跨任务泄漏"与"`1.0×` 求和幅值过冲"两个痛点。
   - **修复 3（R2 阻断跨卡梯度的求和缩放合并训练）**：如需保留合并感知训练（MA）以保证求和/随机子集组合精度，必须改为**求和缩放 + `stop_grad` 阻断非本任务卡梯度**（即技能 $i$ 的合并损失仅对 $\Delta W_i$ 回传任务 CE 梯度，对 $\Delta W_{j\neq i}$ 阻断 CE 梯度、仅由 R1-B 静默约束更新），从根本上杜绝"正交克隆"复发。
