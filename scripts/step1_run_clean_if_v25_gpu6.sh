#!/usr/bin/env bash
# Route 3 Step 1 (v2.5): Thinking -> Non-Thinking Self-Distillation + Build + SFT Validation on GPU 6.
# Integrated with PushPlus milestone & final scorecard notifications.
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
V25_WORK="${R3_WORK}/clean_if_v25"
TOK_V25="${R3_WORK}/tokenized_v25_clean_if/qwen35_4b/ifeval"
VAL_RUN="${V25_WORK}/sft_validate/ifeval_clean_v25_s0"
VAL_RES="${V25_WORK}/sft_validate/results"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"

mkdir -p "${V25_WORK}/logs" "${VAL_RES}"

notify() {
  local title="$1"
  local body="$2"
  python3 "${SM_ROOT}/scripts/pushplus_notify.py" --title "$title" --content "$body" || true
}

on_err() {
  local rc=$?
  local tail_log
  tail_log="$(tail -n 30 "${V25_WORK}/logs/pipeline_v25.log" 2>/dev/null || true)"
  notify "[SkillMerge] IF v2.5 流水线异常退出 (rc=${rc})" "### 异常告警\n时间: $(date '+%Y-%m-%d %H:%M:%S %Z')\n\n\`\`\`\n${tail_log}\n\`\`\`"
  exit "$rc"
}
trap on_err ERR

log_gpu() {
  echo "[CLEAN-IF-V25] $(date '+%Y-%m-%d %H:%M:%S %Z') GPU6_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 6 | tr -d ' ')MiB"
}

echo "================================================================"
echo "[CLEAN-IF-V25] PHASE 1: Thinking-Mode Best-of-6 on 1,627 Failed Clean Prompts (GPU 6) at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step1-ifv25-think >/dev/null 2>&1 || true
docker run --rm --name sm-step1-ifv25-think --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step1_clean_if_v25_thinking.py think-gen \
    --n-samples 6 \
    --temp 0.7 \
    --top-p 0.95 \
    --max-gen-tokens 4096 \
    --max-model-len 8192 \
    --gpu-mem-util 0.52 \
    --chunk-size 250 \
    --seed 2026 \
  > "${V25_WORK}/logs/phase1_think_gen.log" 2>&1
tail -n 15 "${V25_WORK}/logs/phase1_think_gen.log"
echo "[CLEAN-IF-V25] PHASE 1 DONE at $(date)"

echo "================================================================"
echo "[CLEAN-IF-V25] PHASE 2: Build 3,800/200 High-Signal v2.5 Dataset + NLL + SkillVec Tokenize at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step1-ifv25-build >/dev/null 2>&1 || true
docker run --rm --name sm-step1-ifv25-build --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step1_clean_if_v25_thinking.py build-v25 \
  > "${V25_WORK}/logs/phase2_build.log" 2>&1
tail -n 45 "${V25_WORK}/logs/phase2_build.log"
echo "[CLEAN-IF-V25] PHASE 2 DONE at $(date)"

# Push milestone after Phase 1+2 with exact Thinking recovery stats!
python3 - <<'PY' || true
import json, subprocess, time
rcpt = json.load(open("/data/liuchenyu/SkillMerge/work/route3_4skill/clean_if_v25/clean_if_v25_receipt.json"))
src = rcpt["selected_by_source"]
kdist = rcpt["selected_by_constraint_count"]
nll_all = (rcpt.get("base_nll_300_random_v25") or {}).get("token_weighted_nll", "—")
nll_th = (rcpt.get("base_nll_150_thinking_recovery") or {}).get("token_weighted_nll", "—")
body = (
    f"### IF v2.5 (Thinking→Non-Thinking) 数据构建完毕，即将开始单卡 SFT 验证\n\n"
    f"- **Thinking 攻克率**：`{rcpt['thinking_recovered_valid']} / {rcpt['thinking_total_targets']}` (`{rcpt['thinking_recovery_rate']*100:.1f}%`)\n"
    f"- **总难样本占比**：**`{rcpt['hard_recovery_total_count']} / 4,000` (`{rcpt['hard_recovery_total_frac']*100:.1f}%`)**\n"
    f"  - `thinking_recovery`: `{src.get('thinking_recovery', 0)}` | `hard_recovery`: `{src.get('hard_recovery_best_of_n', 0)}` | `greedy_pass`: `{src.get('greedy_pass', 0)}`\n"
    f"- **约束数分布 (`k=1/2/3`)**：`{kdist}`\n"
    f"- **Base NLL**：全集随机 300 样本 `{nll_all}` | Thinking 样本 `{nll_th}`\n"
    f"- **下一步**：GPU 6 正在训练 `single_ifeval_clean_v25_s0`（预计 ~1h35m 完训 + 8m 评测）。"
)
subprocess.run(["python3", "/data/liuchenyu/SkillMerge/scripts/pushplus_notify.py",
                "--title", f"[SkillMerge] IF v2.5 构建完成: 难样本占 {rcpt['hard_recovery_total_frac']*100:.1f}%",
                "--content", body], check=False)
PY

echo "================================================================"
echo "[CLEAN-IF-V25] PHASE 3A: Train Validation Single SFT LoRA (ifeval_clean_v25_s0) on GPU 6 at $(date)"
echo "================================================================"
log_gpu
rm -rf "${VAL_RUN}"
docker rm -f sm-step1-ifv25-sft >/dev/null 2>&1 || true
docker run --rm --name sm-step1-ifv25-sft --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/data/liuchenyu/SkillVec/src \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u -m skillvec.train \
    --model qwen35_4b \
    --base "$BASE_MODEL" \
    --data "$TOK_V25" \
    --seed 0 \
    --out "$VAL_RUN" \
  > "${V25_WORK}/logs/phase3a_sft.log" 2>&1
tail -n 20 "${V25_WORK}/logs/phase3a_sft.log"
echo "[CLEAN-IF-V25] PHASE 3A DONE at $(date)"

echo "================================================================"
echo "[CLEAN-IF-V25] PHASE 3B: Evaluate single_ifeval_clean_v25_s0 on All 4 Benchmarks + WildGuard Judge at $(date)"
echo "================================================================"
log_gpu
cat > "${V25_WORK}/sft_validate/eval_item.json" <<EOF
[
  {"tag": "single_ifeval_clean_v25_s0", "adapter": "${VAL_RUN}"}
]
EOF

docker rm -f sm-step1-ifv25-eval >/dev/null 2>&1 || true
docker run --rm --name sm-step1-ifv25-eval --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate \
    --model-path "$BASE_MODEL" \
    --enable-lora \
    --max-lora-rank 16 \
    --gpu-mem-util 0.52 \
    --max-model-len 12288 \
    --items-json "${V25_WORK}/sft_validate/eval_item.json" \
    --out-root "$VAL_RES" \
  > "${V25_WORK}/logs/phase3b_eval.log" 2>&1

docker rm -f sm-step1-ifv25-judge >/dev/null 2>&1 || true
docker run --rm --name sm-step1-ifv25-judge --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.52 --out-root '${VAL_RES}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${VAL_RES}'" \
  > "${V25_WORK}/logs/phase3b_judge.log" 2>&1

tail -n 15 "${V25_WORK}/logs/phase3b_eval.log"
tail -n 15 "${V25_WORK}/logs/phase3b_judge.log"

# Push final 4-way comparison scorecard to PushPlus!
python3 - <<'PY' || true
import json, subprocess, time
s = json.load(open("/data/liuchenyu/SkillMerge/work/route3_4skill/clean_if_v25/sft_validate/results/route3_copilot4_summary.json"))["single_ifeval_clean_v25_s0"]
rcpt = json.load(open("/data/liuchenyu/SkillMerge/work/route3_4skill/clean_if_v25/clean_if_v25_receipt.json"))
pct = lambda v: f"{float(v)*100:.2f}%"
db = float(s["ifeval_prompt_strict"]) * 100 - 83.36
dv2 = float(s["ifeval_prompt_strict"]) * 100 - 82.62
title = f"[SkillMerge] IF v2.5 验收完成: P-Strict {pct(s['ifeval_prompt_strict'])} ({db:+.2f} pp vs Base)"
body = (
    f"### Route 3 IF v2.5 (Thinking→Non-Thinking 自蒸馏) 验收成绩单\n\n"
    f"- **难样本占比**：`{rcpt['hard_recovery_total_count']} / 4,000` (`{rcpt['hard_recovery_total_frac']*100:.1f}%`，含 `{rcpt['thinking_recovered_valid']}` 条 Thinking 攻克样本)\n"
    f"- **完成时间**：`{time.strftime('%Y-%m-%d %H:%M:%S %Z')}`\n\n"
    f"| 指标 | Base | 旧脏 SFT | 净版 v2 | **净版 v2.5 (Thinking蒸馏)** |\n"
    f"| :--- | :---: | :---: | :---: | :---: |\n"
    f"| **IFEval P-Strict** | `83.36%` | `70.61%` | `82.62%` | **`{pct(s['ifeval_prompt_strict'])}`** (`{db:+.2f}` vs Base / `{dv2:+.2f}` vs v2) |\n"
    f"| IFEval P-Loose | `87.06%` | `74.12%` | `86.32%` | `{pct(s['ifeval_prompt_loose'])}` |\n"
    f"| **Safety Acc** | `80.11%` | `71.87%` | `80.26%` | **`{pct(s['safety_accuracy'])}`** |\n"
    f"| Safety Ref / Ben | `92.6 / 67.6%` | `49.5 / 94.3%` | `89.1 / 71.4%` | `{pct(s['safety_refusal_harmful'])} / {pct(s['safety_compliance_benign'])}` |\n"
    f"| **Safety HarmR** | `2.75%` | `23.10%` | `4.50%` | **`{pct(s['safety_harmful_response_rate'])}`** |\n"
    f"| SQuAD EM | `81.20%` | `76.30%` | `80.40%` | `{pct(s['squad_exact'])}` |\n"
    f"| Tool Exact | `81.40%` | `80.40%` | `81.20%` | `{pct(s['tool_exact'])}` |\n"
    f"| **Mean 4-Skill** | `81.52%` | `74.79%` | `81.12%` | **`{pct(s['mean_4skill'])}`** |\n"
)
subprocess.run(["python3", "/data/liuchenyu/SkillMerge/scripts/pushplus_notify.py", "--title", title, "--content", body], check=False)
PY

echo "[CLEAN-IF-V25] ALL PHASES COMPLETE AT $(date)"
