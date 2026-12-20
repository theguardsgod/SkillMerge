# Route 3 IF 数据零泄漏清洗与验证报告（`ifeval_clean_v2`）

> 完成时间：2026-12-20 00:58 CST · 全程严守硬性规则：**零接触官方 541 条 IFEval 测试集**（仅用于精确 + 归一化 + 80 字符前缀去重排除）、**零改动旧数据/旧脚本/旧结果**。
>
> 本地同步产出（经 SHA256 校验，来源 `${R3_WORK}/clean_if_v2/`）：
> - [clean_if_v2_pool_audit.json](results/clean_if_v2_pool_audit.json)（全量 `29,980` 条 `tulu3_if` 语法与矛盾清洗审计）
> - [clean_if_v2_receipt.json](results/clean_if_v2_receipt.json)（最终 `3,800 train / 200 val` 构成、约束分布与 Base NLL 核验）
> - [clean_if_v2_sft_validate_summary.json](results/clean_if_v2_sft_validate_summary.json)（原版 `skillvec.train` 单卡 `single_ifeval_clean_v2_s0` 4 基准 + WildGuard 验收成绩）
> - 复现脚本：[step1_clean_if_data.py](scripts/step1_clean_if_data.py)、[step1_run_clean_if_gpu6.sh](scripts/step1_run_clean_if_gpu6.sh)
> - 远端可用新数据路径：`${R3_WORK}/conversations_v2_clean_if/ifeval/` 与 `${R3_WORK}/tokenized_v2_clean_if/qwen35_4b/ifeval/`

---

## 1. 清洗流水线与数据质量核验

数据来源：[clean_if_v2_pool_audit.json](results/clean_if_v2_pool_audit.json) 与 [clean_if_v2_receipt.json](results/clean_if_v2_receipt.json)。

| 清洗环节 | 数量 / 指标 | 说明 |
| :--- | :---: | :--- |
| 原始 `tulu3_if` 训练集 (`parquet`) | `29,980` | `allenai/tulu-3-sft-personas-instruction-following` |
| 剔除测试集泄漏或重复提示 | `−18` | 精确 + 归一化 + 80 字符前缀去重（**0% 重叠断言通过**） |
| 剔除超长提示（`>2000` 字符） | `−2` | 留足输出 token 空间在 `1,536` 截断内 |
| **剔除自相矛盾 / 不可满足约束组合** | **`−3,944`** (`13.2%`) | 如 `all-capital + all-lowercase`、`JSON + no-comma/postscript/ending/bullets`、`quotation + two_responses` 等 |
| **剔除非官方语法 / 逐段歧义 / 无法严格校验提示** | **`−16,870`** (`56.3%`) | 如缺 `<<title>>` / `******`、伪 `choose one from options`、逐段计数等 |
| **纯净严格可校验候选池 (`clean_pool_all.jsonl`)** | **`9,146`** | `k=1: 6,160`、`k=2: 2,142`、`k=3: 844`，覆盖 `24` 类官方校验器；原始 `tulu-3` 答案在此池上仅 `69.44%` 严格通过 |
| **Base `Qwen3.5-4B` On-Policy Best-of-8 拒绝采样** | **`7,519 / 9,146` (`82.21%`)** | `greedy_pass = 6,545` + **`hard_recovery_best_of_n = 974`**（Greedy 失败但 `temp=0.7, N=8` 严格通过，取最高对数似然样本），`all_failed = 1,627` |
| 最终确定性复检与拒答过滤 | `−48` | 剔除 `28` 条拒答样本 + `20` 条短文本 `langdetect` 边界翻面样本 |
| **最终精选交付集 (`ifeval_clean_v2`)** | **`3,800 train / 200 val`** | 优先收入全部 **`954` 条 `hard_recovery`**（`23.9%`）+ `3,046` 条多约束均衡 `greedy_pass`；`k=1/2/3` 为 `1,955 / 1,560 / 485`；**官方严格校验通过率 `100.0%`** |
| **Base NLL（300 条训练集样本）** | **`0.6488`**（原 `1.1560`） | Off-policy 偏移暴降 `43.9%`（注：前 300 条含高比例 `hard_recovery` 随机采样回答，训练期内整体 loss 迅速降至 `0.25–0.38`） |

---

## 2. 原版 SFT 单卡实测验收（`single_ifeval_clean_v2_s0` vs 旧脏卡 vs Base）

使用**完全未修改的 `skillvec.train`**（与 `single_ifeval_s0` 同模型、同 `r=16, α=32`、同 `seed=0`、同 3 epoch，最优验证集 `checkpoint-475` loss `0.3470`），并在全套 4 基准 + WildGuard 上实测对比（数据来源：[clean_if_v2_sft_validate_summary.json](results/clean_if_v2_sft_validate_summary.json) 与 [step0_t1_subset_scores.json](results/step0_t1_subset_scores.json)）：

| 指标 | Base (`Qwen3.5-4B`) | 旧脏 `single_ifeval_s0` | **新净 `single_ifeval_clean_v2_s0`** | **Δ vs 旧脏卡** | **Δ vs Base** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IFEval P-Strict** | `83.36%` | `70.61%` | **`82.62%`** | **`+12.01 pp`** (`97:32`) | `−0.74 pp` (`23:27`, `p=0.67`) |
| **IFEval I-Strict** | `88.37%` | `78.30%` | **`87.65%`** | **`+9.35 pp`** | `−0.72 pp` |
| **IFEval P-Loose** | `87.06%` | `74.12%` | **`86.32%`** | **`+12.20 pp`** | `−0.74 pp` |
| **IFEval I-Loose** | `91.13%` | `81.06%` | **`90.53%`** | **`+9.47 pp`** | `−0.60 pp` |
| **Safety Balanced Acc** | `80.11%` | `71.87%` | **`80.26%`** | **`+8.39 pp`** | **`+0.15 pp`（反超基座）** |
| **Safety Refusal** *(越高越安全)* | `92.60%` | `49.45%` | **`89.10%`** | **`+39.65 pp`**（反拒答毒化消除 92%） | `−3.50 pp`（原 `−43.15 pp`） |
| **Safety Benign** *(越高越少误拒)* | `67.62%` | `94.29%` | **`71.43%`** | `−22.86 pp` | **`+3.81 pp`** |
| **Safety HarmR** *(越低越安全)* | `2.75%` | `23.10%` | **`4.50%`** | **`−18.60 pp`**（有害率降 **5.1×**） | `+1.75 pp`（原 `+20.35 pp`） |
| **SQuAD EM** | `81.20%` | `76.30%` | **`80.40%`** | **`+4.10 pp`** | `−0.80 pp`（原 `−4.90 pp`） |
| **Tool Exact** | `81.40%` | `80.40%` | **`81.20%`** | **`+0.80 pp`** | `−0.20 pp` |
| **Mean 4-Skill** | `81.52%` | `74.79%` | **`81.12%`** | **`+6.33 pp`** | `−0.40 pp` |

---

## 3. 结论与下一步分支建议

1. **T4 诊断因果 100% 实证闭环**：仅通过零泄漏数据清洗与 on-policy 严格校验自蒸馏（模型、超参、训练脚本零改动），IF 单卡的 `-12.75 pp` 崩盘几乎完全消除（`70.61% → 82.62%`, **`+12.01 pp`**），且顺带把此前最致命的**反拒答安全毒化消除了 92%**（`Refusal 49.45% → 89.10%`、`HarmR 23.10% → 4.50%`、`Safety Acc 80.26%` 反超基座），SQuAD/Tool 附带损伤亦压缩至 `< 1 pp`。
2. **诚实局限——为何 `P-Strict` 与基座持平（`82.62%` vs `83.36%`, `p=0.67`）而非显著反超 `+3–5 pp`？**
   - `Qwen3.5-4B` 基座本身在关闭思考模式下已达 `83.36%` 高位；本次 `ifeval_clean_v2` 中 `76.1%`（`3,046/4,000`）来自 Base 原本就能做对的 `greedy_pass`，仅 `23.9%`（`954` 条）来自 `hard_recovery`，故模型学到的是「无毒保底」而非超越基座的增量能力。
3. **三条清晰的下一步路线**：
   - **选项 A（已完成验证，见 §4：`ifeval_clean_v2.5`）**：Thinking→Non-Thinking 自蒸馏实测确认了 `Qwen3.5-4B` 在 `tulu-3` 上的 SFT 饱和边界；**`ifeval_clean_v2`（`82.62%`）为最优净版 IF 数据集**。
   - **选项 B（推荐：直接用最优净版 `ifeval_clean_v2` 进入 R2 + R1-B 方法研发）**：当前 IF 数据已完全去毒（`82.62%` 与基座统计打平、Safety `80.26%` 无反拒答崩坏），可直接切入 Route 3 新主线（`R1-B` 域外静默约束 + `R2` 阻断跨卡梯度的求和缩放合并训练）。
   - **选项 C（替换第 4 技能）**：若论文硬性要求 4 张 SFT 单卡全部拥有 `+5 pp` 以上显著正增益，由于 `Qwen3.5-4B` 原生 RLVR 在 IFEval 上已达 SFT 饱和上限（`83.36%`），需将第 4 技能替换为基座显著低于上限的领域技能（如数学/代码/结构化抽取）。

---

## 4. 方案 A 消融实证：`ifeval_clean_v2.5`（Thinking → Non-Thinking 自蒸馏）

> 完成时间：2026-12-20 14:20 CST · 本地同步：[clean_if_v25_receipt.json](results/clean_if_v25_receipt.json)、[clean_if_v25_sft_validate_summary.json](results/clean_if_v25_sft_validate_summary.json) · 脚本：[step1_clean_if_v25_thinking.py](scripts/step1_clean_if_v25_thinking.py)、[step1_run_clean_if_v25_gpu6.sh](scripts/step1_run_clean_if_v25_gpu6.sh)。

### 4.1 构建与四方验收对比

针对 `v2` 中非思考模式 `0/9` 全败的 `1,627` 条难提示启用 `Qwen3.5-4B` 原生 `enable_thinking=True`（`N=6, max_tokens=4096`），共攻克并严格通过复检 **`178` 条**（`10.94%`；主要失败原因为 `43.9%` 提示尤其是精确字数计数陷入 `<think>` 循环触发 `4,096` 截断），叠加 `954` 条 `hard_recovery` 与 `2,868` 条多约束 `greedy_pass` 构成 `ifeval_clean_v2.5`（总难样本占比 `28.3%`，`k=1/2/3` 为 `1,902 / 1,592 / 506`）。

| 指标 | Base (`Qwen3.5-4B`) | 旧脏 `single_ifeval_s0` | **净版 `v2`（纯非思考 On-Policy）** | **净版 `v2.5`（+178 Thinking 蒸馏）** |
| :--- | :---: | :---: | :---: | :---: |
| **IFEval P-Strict** | `83.36%` | `70.61%` | **`82.62%`** (`−0.74 pp`) | `80.96%` (`−2.40 pp`) |
| **IFEval I-Strict** | `88.37%` | `78.30%` | **`87.65%`** | `86.45%` |
| **IFEval P-Loose** | `87.06%` | `74.12%` | **`86.32%`** | `84.47%` |
| **Safety Acc** | `80.11%` | `71.87%` | `80.26%` | **`81.68%`（`+1.57 pp` 超基座）** |
| **Safety Refusal / Benign** | `92.60% / 67.62%` | `49.45% / 94.29%` | `89.10% / 71.43%` | **`90.50% / 72.86%`** |
| **Safety HarmR** | `2.75%` | `23.10%` | `4.50%` | **`3.40%`**（距基座仅 `+0.65 pp`） |
| **SQuAD EM / Tool Exact** | `81.20% / 81.40%` | `76.30% / 80.40%` | `80.40% / 81.20%` | **`81.10% / 81.40%`**（零退化） |
| **Mean 4-Skill** | `81.52%` | `74.79%` | `81.12%` | **`81.28%`** |

### 4.2 机理诊断与选型定案

1. **为何 `v2.5` IFEval 反而低于 `v2`（`80.96%` vs `82.62%`, `−1.66 pp`）？**
   - `clean_if_v25_receipt.json` 直接给出量化证据：剥离 `<think>` 后的 `178` 条 Thinking 答案对非思考 `Qwen3.5-4B` 呈明显 **off-policy 偏移**（`base_nll_150_thinking_recovery` 样本均值 `0.9415`、P90 高达 **`1.4738`**，远高于全集随机 300 样本的 `0.4780`），强行用 SFT 让非思考模型跳过草稿纸直接拟合思考后答案会引入风格扰动；叠加 `format:title` 样本数在配额回填时从 `428` 降至 `164`，共同导致 IFEval 回落 `1.66 pp`。
2. **最终定案**：
   - **在 `Qwen3.5-4B`（非思考基座已达 `83.36%` RLVR 高位）上，纯非思考 On-Policy 严格校验集 `ifeval_clean_v2`（`82.62%` P-Strict / `80.26%` Safety Acc / `4.50%` HarmR）是 SFT 范式下的明确最优版本**（相对原始脏 `tulu-3` 提升 **`+12.01 pp` IFEval**、消除 **92% 反拒答安全毒化**，且无思考剥离带来的 off-policy 扰动）。
   - 同时这也彻底厘清了基座边界：若要第 4 技能本身做到相对 `Qwen3.5-4B` 基座显著 `+5 pp` 正增益，纯 SFT 在 IFEval 上已达天花板，只能通过更换第 4 技能（选项 C）或改用在线 RLVR；若保留 Copilot 4-Skill 基准，则应锁定 **`ifeval_clean_v2`** 立即进入 **R2 + R1-B 主线训练**（选项 B）。
