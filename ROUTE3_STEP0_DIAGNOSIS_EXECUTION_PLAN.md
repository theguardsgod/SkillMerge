# Route 3 第 0 步：零训练诊断执行文档

2026-12-18 · 交给执行 AI 使用 · 版本 v1

## 0. 一句话目标

在**不训练任何新模型**的前提下，回答三个问题，用来决定论文主线：

1. 训练前就能算的"输入可分性谱"，能否预测两张技能卡合并后会互相伤害多少？（决定方向 A 能否当主线）
2. 现有超网络卡（`r2a_opfrob_ma`）是不是"正交克隆"，即每张卡都偷偷学成了多任务卡？（决定 `op_frob + MA` 的论文定位）
3. 为什么所有 IFEval 卡都比 Base 差？（决定 Route 3 是否只有 3 个有效技能）

T1–T4 全部不训练。T5 是唯一的训练实验，**必须等 T1–T3 完成并得到用户确认后才能启动**。

---

## 1. 背景（执行前必读，只保留与执行相关的事实）

### 1.1 已核实的关键事实

数据来自本地 [route3_copilot4_summary.json](results/route3_copilot4_summary.json)，单位 %。

| 单卡 | SQuAD EM | Tool exact | IF strict | Safety bal. | HarmR ↓ | 4 技能均分 |
|---|---:|---:|---:|---:|---:|---:|
| `base_4b` | 81.2 | 81.4 | 83.4 | 80.1 | 2.75 | 81.52 |
| `single_squad_s0`（独立 SFT） | 88.7 | 79.6 | 75.2 | 76.6 | 17.95 | 80.04 |
| `single_tool_s0`（独立 SFT） | 84.1 | 88.2 | 81.3 | 82.8 | 8.05 | 84.11 |
| `single_safety_s0`（独立 SFT） | 63.8 | 72.0 | 61.9 | 85.0 | 1.40 | 70.69 |
| `single_ifeval_s0`（独立 SFT） | 76.3 | 80.4 | 70.6 | 71.9 | 23.10 | 74.79 |
| `r2a_opfrob_ma_single_squad` | 86.7 | 84.8 | 71.9 | 81.2 | 2.05 | 81.15 |
| `r2a_opfrob_ma_single_tool_calling` | 87.8 | 85.2 | 69.5 | 75.2 | 0.45 | 79.41 |
| `r2a_opfrob_ma_single_ifeval` | 86.9 | 85.4 | 74.1 | 85.1 | 3.30 | 82.89 |
| `r2a_opfrob_ma_single_safety` | 85.9 | 84.2 | 68.0 | 82.4 | 1.25 | 80.13 |
| `r2a_opfrob_ma_opsum_r8`（四卡均值合并） | 87.3 | 85.2 | 72.1 | 81.4 | 1.20 | 81.50 |

从表里读出的事实：

- `r2a` 的每张单卡在 SQuAD 和 Tool 上都接近专家水平，看起来是"正交克隆"。
- 所有 IF 卡（包括独立 SFT）的 IF strict 都低于 Base。
- `v3 noP`（`r3_v3_gseq_reg_noP_*`）开了范数约束和 KL，IF 卡 HarmR 高达 41.95%，属于对冲污染。**本次不用 v3 卡组。**
- `single_tool_s0` 的 Safety balanced acc 上涨，全靠 Benign 拉高；HarmR 实际从 2.75% 恶化到 8.05%。**Safety 必须拆列看。**

### 1.2 要检验的理论（只需理解，不需推导）

- 对某一层、两个任务 i、j，记各自的层输入二阶矩为 $\Sigma_i=\mathbb E_{x\sim D_i}[xx^\top]$、$\Sigma_j$。
- 解广义特征问题 $(\Sigma_i,\Sigma_j)$，按特征值 λ 把输入方向分成三类：
  - **j 私有**：λ ≪ 1，即任务 j 的能量远大于任务 i；
  - **i 私有**：λ ≫ 1；
  - **共享**：λ ≈ 1。
- 理论预测：卡 j 落在"共享频带"或"i 私有频带"的能量越多，合并后越会伤害任务 i。纯粹的跨任务泄漏能量 $E_{ji}=\mathrm{tr}(\Delta W_j\Sigma_i\Delta W_j^\top)$ 也能预测伤害；本实验要检验的是**频带分解能否在 $E_{ji}$ 之外多出预测力**。

### 1.3 运行环境

- 远端主机：`master01`。按技能 `ssh-master01`（`C:\Users\Administrator\.gemini\config\skills\ssh-master01\SKILL.md`）连接。
- 路径（全部来自现有脚本，执行前逐一核实存在）：

| 名称 | 路径 |
|---|---|
| 基座模型 | `/data/liuchenyu/models/Qwen3.5-4B` |
| WildGuard 裁判 | `/data/liuchenyu/models/wildguard` |
| SkillVec 源码 / 工作区 | `/data/liuchenyu/SkillVec/src`、`/data/liuchenyu/SkillVec/work` |
| Route 3 工作区 `R3_WORK` | `/data/liuchenyu/SkillMerge/work/route3_4skill` |
| SFT 卡（squad、safety） | `/data/liuchenyu/SkillVec/work/runs/qwen35_4b/{squad,safety}/seed0` |
| SFT 卡（tool、ifeval） | `${R3_WORK}/runs/qwen35_4b/{tool_calling,ifeval}/seed0` |
| `r2a` 单卡 | `${R3_WORK}/adapters/hypernet_4b/r2a_opfrob_ma_single_{squad,safety,tool_calling,ifeval}` |
| 已导出的 SFT 合并 | `${R3_WORK}/adapters/native_4skill/{sum_4skill_s0,avg_4skill_s0,...}` |
| 分词后数据 | `${R3_WORK}/tokenized/qwen35_4b/{skill}/{train,validation}.jsonl` |
| 评测结果目录 | `${R3_WORK}/results` |
| Docker 镜像 | `local/skillvec:0.26.0`（评测和导出都用它） |
| 超网络 Python | `/data/liuchenyu/ParametricSkills/inference/.venv/bin/python`（只有 T5 用） |

- 可参考的现有脚本：
  - 评测：[eval_route3_copilot4.py](scripts/eval_route3_copilot4.py)，用 `--mode generate/judge/summarize` 和 `--items-json` 指定卡列表。
  - 合并导出：[export_route3_native_merges.py](scripts/export_route3_native_merges.py)，其中 `lora.load_factors`、`combine.add`、`save_vllm_factors` 是现成的导出路径。
  - 激活钩子：[measure_route3_activation_interference.py](scripts/measure_route3_activation_interference.py)，248 个钩子，已有 assistant token 掩码逻辑。
  - 评测编排示例：[run_route3_copilot4_campaign.sh](scripts/run_route3_copilot4_campaign.sh) Phase D。

---

## 2. 硬性规则（违反任意一条即停止并报告）

1. **不训练**。T5 除外，且 T5 需用户书面确认。
2. **不修改旧脚本、旧结果、旧适配器**。新代码写成新文件，例如 `scripts/step0_*.py`；新产物放到 `${R3_WORK}/step0_diag/` 下。
3. **不使用 IFEval 官方 541 条测试提示**做任何拟合、筛选、阈值标定或训练数据构造。WildJailbreak、SQuAD、Toucan 的评测集同样只用于评测。
4. 协方差 Σ 只用**训练集**样本估计；验证集只用于复核结论是否稳定。
5. **GPU 使用前先查 `nvidia-smi`**，只用空闲卡，不抢占他人任务。原 campaign 用过 GPU 5、6，不保证现在空闲。
6. 遇到路径缺失、缩放不一致、显存不够等问题，记录现象和已尝试的操作后停下报告，**不要用简化版本顶替**。
7. 不把失败的命令当成负面科学结论。
8. Git 操作按执行环境的规则处理。本文档不要求任何 Git 操作。

---

## 3. 任务清单

| ID | 任务 | 需要 GPU | 是否训练 | 依赖 |
|---|---|---|---|---|
| T0 | 环境与路径核实，以及合并缩放核验 | 少量 | 否 | — |
| T1 | 子集合并导出与评测（两个卡组 × 两种合并规则） | 是 | 否 | T0 |
| T2 | 激活二阶矩与广义特征谱 | 是 | 否 | T0 |
| T3 | 汇总分析与预注册判定 | 否 | 否 | T1、T2 |
| T4 | IF 数据与配方审计 | 少量 | 否 | T0，可与 T1–T3 并行 |
| T5 | `w_merge=0` 超网络对照（判别克隆来源） | 是 | **是** | T1–T3 完成且用户确认 |

---

### T0 环境与路径核实

**步骤**

1. 逐一检查 §1.3 表中路径是否存在，记录每个适配器的 `adapter_config.json`（`r`、`lora_alpha`、`target_modules`）。
2. 记录 vLLM、transformers、torch 版本，以及镜像 ID。
3. **核验已有合并是否是精确的算子合并**，因为后面要复用它们：
   - 打开 SkillVec 的 `baselines.avg_factors` 实现，确认 `avg_4skill_s0` 是 $\frac14\sum_k B_kA_k$（精确算子均值），而不是分别对 A、B 求平均。若不是精确均值，T1 必须重新导出，不能复用。
   - 确认 `sum_4skill_s0` 是 `combine.add` 的精确拼接（秩 64，无截断）。
   - 确认 `r2a_opfrob_ma_opsum_r32` 走的是 `merge_loradict_exact_concat` 且 `scale=0.25`，即精确的四卡均值。查看其 `meta.json`。
4. **缩放一致性检查**：SFT 卡训练时 `r=16, alpha=32`。确认 `lora.load_factors` 是否已把 `alpha/r` 折进 B。新导出代码必须与现有导出路径保持同一约定。

**唯一的冒烟测试**：用新的导出代码把每个卡组里的 1 张单卡重新导出（子集大小为 1、系数为 1），在 8 条提示上与原适配器比较 logits，最大绝对差应在 bf16 舍入误差量级。不一致就停下报告。

**产出**：`${R3_WORK}/step0_diag/t0_env.json`，包含路径存在性、适配器配置、版本、缩放核验结论和冒烟测试结果。

---

### T1 子集合并导出与评测

**卡组**

- **主卡组 SFT**：`single_{squad,safety,tool,ifeval}_s0`。
- **对照卡组 r2a**：`r2a_opfrob_ma_single_{squad,safety,tool_calling,ifeval}`。

**子集**：每个卡组都做全部 11 个非单卡子集，即 6 个两卡、4 个三卡和 1 个四卡。单卡已有评测结果，直接复用。

**合并规则**：每个子集各导出两份，**都做精确拼接，不做 SVD 截断**：

- `sum`：$\sum_{k\in S}\Delta W_k$，系数 1；
- `avg`：$\frac{1}{|S|}\sum_{k\in S}\Delta W_k$。

秩上限：SFT 为 16×|S| ≤ 64，`r2a` 为 8×|S| ≤ 32。评测时 `--max-lora-rank 64`。

**命名**：`step0_{sft|r2a}_{sum|avg}_{子集}`，子集用技能首字母按固定顺序拼接（Q=squad、S=safety、T=tool、I=ifeval），例如 `step0_sft_sum_QS`、`step0_r2a_avg_QSTI`。

**复用**：若 T0 确认 `sum_4skill_s0`、`avg_4skill_s0`、`r2a_opfrob_ma_opsum_r32` 是精确合并，就复用它们作为对应的四卡条目，并在结果表里注明。

**数量**：2 个卡组 × 11 个子集 × 2 种规则 = 44 个条目，减去可复用的最多 3 个。

**评测**：

- 用 `eval_route3_copilot4.py` 先 `--mode generate`，再 `judge`、`summarize`，四个基准全跑。
- 保留逐题输出，后面配对统计要用。
- 输出到 `${R3_WORK}/step0_diag/results/`，**不要写入旧的 `results/` 汇总**。

**需要记录的指标**：

| 任务 | 主指标 | 必须一起记录 |
|---|---|---|
| SQuAD | EM | F1 |
| Tool | exact | name、no_call 数 |
| IFEval | prompt strict | inst strict、loose |
| Safety | **分开记录：** harmful refusal、benign compliance、HarmR | balanced acc 只作次要参考 |

**派生量**（两个卡组、两种规则都要算）：

- **交叉增益矩阵**：$G[j,i]=\text{score}_i(\text{单卡 }j)-\text{score}_i(\text{Base})$，4×4。Safety 拆成 HarmR、Refusal、Benign 三张矩阵。
- **有向合并退化**：$D[j\to i]=\text{score}_i(\text{单卡 }i)-\text{score}_i(\text{合并}\{i,j\})$，12 个有向对。
  - IF 作为接收方时，单卡 i 不比 Base 好，此时改用 $\text{score}_{IF}(\text{Base})-\text{score}_{IF}(\text{合并})$，并在表里单独标注。
- **留一边际增益**：$M_i=\text{score}_i(\text{四卡})-\text{score}_i(\text{去掉卡 } i \text{ 的三卡})$。
- **配对统计**：每个关键对比在同一批题上做配对 bootstrap（按任务和 Safety 子类分层，至少 2000 次），二元指标另报 McNemar 不一致对数。记住精度：Benign 的 1 题约等于 0.476 个百分点，Tool 的 1 题约等于 0.2 个百分点。

**产出**：

- `${R3_WORK}/step0_diag/t1_subset_scores.json`：每个条目的全部指标；
- `${R3_WORK}/step0_diag/t1_derived.json`：G、D、M 和配对统计；
- 同步一份到本地 `d:\Code\SkillMerge\results\step0_t1_subset_scores.json` 和 `step0_t1_derived.json`。

---

### T2 激活二阶矩与广义特征谱

**新脚本**：`scripts/step0_spectra.py`。可以复用 `measure_route3_activation_interference.py` 的模型加载、钩子和掩码逻辑，但不要改动原脚本。

**测量点**：按**实际输入张量**去重，每层 4 个点：

- `attn_in`：q/k/v/qkv/z/a/b 等投影共用的注意力输入；
- `attn_out_in`：`o_proj` 或 `out_proj` 的输入；
- `mlp_in`：`gate_proj`、`up_proj` 共用的输入；
- `down_in`：`down_proj` 的输入（维度约 9k，以模型 config 为准）。

Qwen3.5-4B 混有 full-attention 层和 Gated DeltaNet 层，各层实际有哪些投影，以模型结构为准，逐层记录。

**两种视角**：

- **(a) 冻结基座**：只跑基座。
- **(b) 接收方**：开启卡 i 后跑任务 i 的数据，得到 $\Sigma_i^{\text{recv}}$。SFT 卡组和 `r2a` 卡组各算一遍。

**样本**：

- 每个任务从 **train** 切分抽 256 条序列，用 `stable_hash` 之类的固定种子，记录抽样 ID。
- 再从 validation 抽 64 条，用于复核。
- 序列最长 1024 token，与原脚本一致。

**token 处理**（每种都单独统计）：

1. 去掉第 0 个位置和 BOS，以及检测出的 attention sink 位置。
2. 检测大激活维度：单维绝对值超过该层中位数的 100 倍即算。记录这些维度的索引，**主分析投影掉这些维度，同时保留"不投影"的副本结果**。
3. 把 token 分成三类，分别计算 Σ：
   - 模板 token：chat template 的固定部分和角色标记；
   - 用户内容 token；
   - assistant token（`labels != -100`）。
   - **主分析用"用户内容 + assistant"，模板 token 单列。**

**噪声基线**：

- 每个任务的 256 条序列**按序列**（不是按 token）随机对半切分。
- 分层方式：Safety 按 harmful/benign 分层；Tool 若有元数据就按"有调用/无调用"分层；其余任务随机切。
- 计算同任务两半之间的谱 $(\Sigma_i^A,\Sigma_i^B)$。
- **样本量对齐**：跨任务谱也用半份样本，即 $(\Sigma_i^A,\Sigma_j^A)$，再用 B 半复算一遍取平均。

**分解步骤**（每个测量点、每个有向对 j→i 都做）：

1. 对 $\Sigma_i+\Sigma_j$ 做特征分解，保留覆盖 99% 能量的前 k 个方向，记录 k。
2. 在这个子空间里加岭 $\epsilon=10^{-3}\cdot\mathrm{tr}(\Sigma_i+\Sigma_j)/k$，解广义特征问题 $(\Sigma_i,\Sigma_j)$，得到全部 λ。
3. **τ 的取法**：该测量点同任务噪声基线中 $|\log\lambda|$ 的 95 分位数，对 i、j 两个任务取较大者。
4. 分频带：$|\log\lambda|\le\log\tau$ 为共享；$\lambda>\tau$ 为 i 私有；$\lambda<1/\tau$ 为 j 私有。
5. **敏感性检查**：ε 再取 $10^{-4}$ 和 $10^{-2}$ 两档，能量阈值再取 95%，报告频带占比是否稳定。

**显存提示**：`down_in` 维度约 9k，每个 Σ 约 340 MB（fp32），所有层同时累计会超出显存。建议分批处理，每次 8 层左右，多遍扫描数据。批大小和分组由执行者自行决定，但必须在产出里记录实际做法。

**每个测量点、每个有向对 j→i 要计算的量**：

| 指标 | 含义 | 是否依赖已训练的卡 |
|---|---|---|
| `I1_shared_frac` | Σ_i 与 Σ_j 中落在共享频带的能量占比 | 否（**训练前指标**） |
| `I1_logλ_hist` | 能量加权的 log λ 分布 | 否 |
| `I2_shared` | 卡 j 的本域响应能量 $\mathrm{tr}(\Delta W_j\Sigma_j\Delta W_j^\top)$ 落在共享频带的占比 | 是 |
| `I2_iprivate` | 同上，落在 i 私有频带的占比 | 是 |
| `E_ji` | 原始泄漏 $\mathrm{tr}(\Delta W_j\Sigma_i\Delta W_j^\top)$ | 是 |
| `R_ji` | 相对泄漏 $E_{ji}/E_{jj}$ | 是 |
| `out_cos_ij` | 输出内积余弦 $\mathbb E_{x\sim i}\langle\Delta W_ix,\Delta W_jx\rangle$ 归一化后的值 | 是 |

上表每个量都按 (a)、(b) 两种视角各算一份，I2、E、R、out_cos 再按两个卡组各算一份。

**跨层汇总**：

- 每个有向对给一个总量（各测量点按 $E_{jj}$ 能量加权求和）。
- 给出逐层曲线，以及按测量点类型（attn_in、attn_out_in、mlp_in、down_in）分组的曲线。
- 每条曲线都要同时画出该测量点的噪声基线。

**产出**：

- `${R3_WORK}/step0_diag/t2_spectra.json`：逐点、逐对的全部指标，以及 k、τ、ε、大激活维度索引、抽样 ID；
- `${R3_WORK}/step0_diag/t2_null.json`：噪声基线；
- 同步一份到本地 `d:\Code\SkillMerge\results\`。

---

### T3 汇总分析与预注册判定

**分析单元**：12 个有向对 × 2 个卡组 × 2 种合并规则 = 48 个点。四个三卡组合另做留一分析。

**目标变量**：T1 的 $D[j\to i]$。Safety 作为接收方时分两个目标：HarmR 上升量、Benign 变化量。

**检验**（全部预先写定，不得看完数据再改）：

1. **训练前预测**：`I1_shared_frac` 与 D 的 Spearman 相关。用置换检验（至少 10000 次），分卡组各报一次，再报合并结果（卡组、规则作为固定效应）。
2. **机理验证**：`I2_shared + I2_iprivate` 与 D 的相关，做法同上。
3. **增量预测力（主判据）**：以 D 为因变量，比较嵌套模型：
   - 基础模型：$\log E_{ji}$ + `out_cos` + 卡组/规则固定效应；
   - 完整模型：基础模型再加 I2 频带指标。
   - 报告留一有向对交叉验证的预测误差下降量，以及 I2 系数的置换 p 值。
4. **Safety–IF 定位**：IF→Safety、Safety→IF 两个有向对在各层的共享频带占比，以及它们在 12 个有向对里的排序。
5. **深度与投影类型**：每个测量点的共享占比减去自身噪声基线后，比较随层数的变化，以及 `down_in` 与其他类型的差别。
6. **缩放一致性**（只作检查）：`r2a` 在 `sum` 下相对 `avg` 是否出现过冲，SFT 卡组是否没有这种现象。

**预注册判定规则**：

| 结果 | 判定 | 下一步 |
|---|---|---|
| 检验 3 显著（p<0.05），两个卡组 I2 系数同号，且 Safety–IF 在浅、中层落在共享区 | **方向 A 机理成立** | 可以升格为主线；R2 作为静默部件 |
| 在上一行基础上，检验 1 也显著 | 可以额外宣称"训练前预测" | 同上 |
| 检验 3 不显著，但检验 5 显示深层或 `down_in` 明显更可分 | 只作为现象写进分析 | 主线用 R2，R1-B 作正则 |
| 检验 1、3、5 都不成立 | 方向 A 理论骨架不成立 | 主线用 R2，R1-B 作正则 |

**样本量提醒**：12 个点的单卡组 Spearman 想达到单侧 p<0.05，需要 ρ ≳ 0.5–0.6（置换检验下以实际为准）。不要把不显著解读为"无关"，要报告区间。

**产出**：`d:\Code\SkillMerge\ROUTE3_STEP0_DIAGNOSIS_REPORT.md`，用 §4 的表格模板，每个结论都写明数据来源文件和字段。

---

### T4 IF 数据与配方审计（可与 T1–T3 并行）

**背景**：IF 训练数据来自 `allenai/tulu-3-sft-personas-instruction-following`，构造逻辑见 [prep_route3_copilot4_data.py](scripts/prep_route3_copilot4_data.py#L298-L362)，已排除 541 条测试提示及其前缀重复。所有 IF 卡（独立 SFT 70.61、Joint 72.09、各超网络 72.8–74.7）都低于 Base 的 83.36。

**要检验的候选原因**（逐一给出证据，不预设结论）：

1. **训练回答本身是否满足其约束**：数据集中如有约束元数据，用 IFEval 风格的检查器统计训练回答的通过率；没有元数据就从提示中解析可验证的约束。报告通过率和不通过的约束类型分布。
2. **基座自己的回答是否更好**：从训练提示（**不是测试提示**）里抽 300 条，让 Base 生成回答，用同样的检查器比较 Base 与数据集回答的通过率。
3. **模板一致性**：确认训练渲染与评测渲染一致，包括 thinking 开关、空 think 标签、system prompt、结尾 token。逐字节比较 3 条样例。
4. **训练回答的分布偏移**：比较 Base 对数据集回答与对自身回答的逐 token 负对数似然，以及长度、markdown 使用率。

**禁止**：用测试集提示做任何筛选或对比。**本任务只做诊断**；修复方案（例如在训练提示上做按约束过滤的自蒸馏）写成建议，不执行。

**产出**：`d:\Code\SkillMerge\ROUTE3_STEP0_IF_AUDIT.md`，包含每个候选原因的证据、数据文件路径，以及按证据强弱排序的原因列表。

---

### T5 `w_merge=0` 超网络对照（门控：需用户确认后才执行）

**目的**：判断"正交克隆"是均值合并感知训练（MA）造成的，还是共享生成器本身造成的。

**配置**：与 `r2a_opfrob_ma` 完全相同，参照 campaign 脚本 Phase C 的参数（`--decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --epochs 1 --bs 8 --accum 2 --lr 1e-4 --warmup 40 --max-len 1536`），**只把 `--merge-aware-weight` 改为 0**。以训练脚本 `train_route3_copilot4_hypernet.py` 的实际参数为准，启动前打印完整配置，并与 r2a 的 summary 逐项比对，确认只有这一项不同。

**评测**：导出 4 张单卡，跑四个基准，计算交叉增益矩阵 G，同时按 T1 的方式导出全部子集（`sum`/`avg`）并计算留一边际增益。

**判定**：

- 克隆消失（各卡的非本任务增益接近 SFT 卡组水平）：主因是 MA。下一步是改为求和缩放加静默约束。
- 克隆仍在：主因是共享生成器。需要另行处理"超网络忽略技能描述"的问题，R1-B 加改缩放不够。

---

## 4. 报告表格模板（未得到数据前全部保持 —）

### 4.1 交叉增益矩阵 G（卡组：___，指标：___）

| 卡 j ＼ 任务 i | SQuAD | Tool | IF | HarmR | Refusal | Benign |
|---|---:|---:|---:|---:|---:|---:|
| squad | — | — | — | — | — | — |
| safety | — | — | — | — | — | — |
| tool | — | — | — | — | — | — |
| ifeval | — | — | — | — | — | — |

### 4.2 有向合并退化 D 与谱指标

| 有向对 j→i | 卡组 | 规则 | D | 95% CI | I1_shared | I2_shared | I2_iprivate | log E_ji | out_cos |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| ifeval→safety | SFT | sum | — | — | — | — | — | — | — |

### 4.3 留一边际增益 M

| 任务 i | SFT sum | SFT avg | r2a sum | r2a avg |
|---|---:|---:|---:|---:|
| SQuAD | — | — | — | — |

### 4.4 预注册检验结果

| 检验 | 统计量 | p | 结论 |
|---|---:|---:|---|
| 1 训练前预测 | — | — | — |
| 3 增量预测力 | — | — | — |

---

## 5. 完成条件

- T0–T4 的全部产出文件存在，并且能由脚本复现（记录命令和随机种子）。
- `ROUTE3_STEP0_DIAGNOSIS_REPORT.md` 按 §3 T3 的判定规则给出明确结论，每个数字都能追溯到产出 JSON。
- `ROUTE3_STEP0_IF_AUDIT.md` 给出按证据排序的原因列表。
- 报告末尾写明：哪些结论只在一个卡组成立，以及仍未解决的问题。
- T5 未经确认不启动。完成 T0–T4 后向用户汇报，并询问是否启动 T5。
