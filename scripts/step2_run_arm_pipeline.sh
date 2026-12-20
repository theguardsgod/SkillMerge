#!/usr/bin/env bash
# Route 3 Mainline Per-Arm Automated Pipeline (Train -> 15-Adapter 4-Bench Eval -> WildGuard Judge -> Modularity Audit -> PushPlus)
# Usage: bash scripts/step2_run_arm_pipeline.sh <arm_tag> <gpu_id> <gpu_mem_util> <w_single> <w_r2_sg_sum> [wait_pid]
set -euo pipefail

ARM_TAG="$1"
GPU_ID="$2"
GPU_MEM_UTIL="$3"
W_SINGLE="$4"
W_R2_SG_SUM="$5"
WAIT_PID="${6:-}"

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
MAIN_ROOT="${R3_WORK}/mainline_v2_r2_r1b"
RUN_DIR="${MAIN_ROOT}/runs/${ARM_TAG}"
AD_DIR="${MAIN_ROOT}/adapters/${ARM_TAG}"
EVAL_DIR="${MAIN_ROOT}/eval_results/${ARM_TAG}"
LOG_DIR="${MAIN_ROOT}/logs"
SENT_DIR="${MAIN_ROOT}/sentinels"
TOK_V2="${R3_WORK}/tokenized_v2_clean_if/qwen35_4b"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
PS_PY="/data/liuchenyu/ParametricSkills/inference/.venv/bin/python"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"
NOTIFY="${SM_ROOT}/scripts/pushplus_notify.py"

mkdir -p "${RUN_DIR}" "${AD_DIR}" "${EVAL_DIR}" "${LOG_DIR}" "${SENT_DIR}"

notify() {
  local title="$1"
  local body="$2"
  python3 "${NOTIFY}" --title "${title}" --content "${body}" >/dev/null 2>&1 || true
}

on_err() {
  local rc=$?
  local line=$1
  echo "[${ARM_TAG}][ERR] rc=${rc} at line ${line} ($(date))"
  notify "[SkillMerge] ${ARM_TAG} FAILED (GPU ${GPU_ID})" "rc=${rc} at line ${line}. Check ${LOG_DIR}/${ARM_TAG}_*.log"
  exit "${rc}"
}
trap 'on_err $LINENO' ERR

# Optional safe wait for predecessor job (e.g. Phase 0 on GPU 6) + VRAM free check
if [ -n "${WAIT_PID}" ]; then
  echo "[${ARM_TAG}] Waiting for predecessor PID ${WAIT_PID} on GPU ${GPU_ID}..."
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 20
  done
  echo "[${ARM_TAG}] Predecessor PID ${WAIT_PID} exited at $(date). Checking GPU ${GPU_ID} free VRAM..."
fi

while true; do
  FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU_ID}" | tr -d ' ')
  if [ "${FREE_MB}" -ge 45000 ]; then
    echo "[${ARM_TAG}] GPU ${GPU_ID} has ${FREE_MB} MiB free (>= 45000 MiB). Proceeding at $(date)!"
    break
  fi
  echo "[${ARM_TAG}] GPU ${GPU_ID} free=${FREE_MB} MiB (< 45000 MiB). Waiting 30s..."
  sleep 30
done

notify "[SkillMerge] 启动训练 ${ARM_TAG} (GPU ${GPU_ID})" \
  "- **Arm**: \`${ARM_TAG}\` on **GPU ${GPU_ID}** (\`${FREE_MB} MiB\` free)\n- **Config**: \`w_single=${W_SINGLE}, w_r2_sg_sum=${W_R2_SG_SUM}, w_r1b_kl=0.5, w_r1b_hid=1.0, merge_scale=1.0, r2_warmup=100, decor=1.5, op_norm=0.05, epochs=2\`"

echo "================================================================"
echo "[${ARM_TAG}] PHASE 1: Training on GPU ${GPU_ID} at $(date)"
echo "================================================================"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PS_PY}" -u \
  "${SM_ROOT}/scripts/train_route3_r2_r1b_hypernet.py" \
  --arm-tag "${ARM_TAG}" \
  --tok-root "${TOK_V2}" \
  --w-single "${W_SINGLE}" \
  --w-r2-sg-sum "${W_R2_SG_SUM}" \
  --r2-warmup-steps 100 \
  --r2-k-probs "0.25,0.25,0.50" \
  --merge-scale 1.0 \
  --w-r1b-kl 0.5 \
  --w-r1b-hid 1.0 \
  --decor-mode op_frob \
  --decor-weight 1.5 \
  --decor-margin 0.05 \
  --op-norm-weight 0.05 \
  --op-norm-target 12.0 \
  --epochs 2 \
  --bs 8 \
  --accum 2 \
  --lr 1e-4 \
  --warmup 50 \
  --max-len 1536 \
  --eval-every 250 \
  --save-epoch-ckpts \
  --gpu 0 \
  --seed 42 \
  --out-dir "${RUN_DIR}" \
  --adapters-out "${AD_DIR}" \
  --pushplus \
  > "${LOG_DIR}/${ARM_TAG}_train_stdout.log" 2>&1
echo "[${ARM_TAG}] PHASE 1 DONE at $(date)"

echo "================================================================"
echo "[${ARM_TAG}] PHASE 2: Build 15-Adapter Eval Manifest & Generate on GPU ${GPU_ID} at $(date)"
echo "================================================================"
ITEMS_JSON="${RUN_DIR}/eval_items_${ARM_TAG}.json"
python3 - "${ARM_TAG}" "${AD_DIR}" "${ITEMS_JSON}" <<'PY'
import json, sys
from pathlib import Path
arm, ad_dir, out_p = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
suffixes = [
    "single_squad", "single_safety", "single_tool_calling", "single_ifeval",
    "sum_r32", "sum_r8", "avg_r32", "mcknots035", "ag_iso_cts", "text_concat",
    "sum_QST", "sum_QSI", "sum_QTI", "sum_STI",
    "ep1_sum_r32",
]
items = []
for s in suffixes:
    tag = f"{arm}_{s}"
    p = ad_dir / tag
    assert (p / "adapter_model.safetensors").is_file(), f"Missing exported adapter: {p}"
    items.append({"tag": tag, "adapter": str(p)})
out_p.write_text(json.dumps(items, indent=2) + "\n")
print(f"[{arm}] Wrote {len(items)} eval items -> {out_p}")
PY

docker rm -f "sm-eval-${ARM_TAG}" >/dev/null 2>&1 || true
docker run --rm --name "sm-eval-${ARM_TAG}" --user "${UID_GID}" \
  --gpus "\"device=${GPU_ID}\"" --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "${IMG}" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate \
    --model-path "${BASE_MODEL}" \
    --enable-lora \
    --max-lora-rank 32 \
    --gpu-mem-util "${GPU_MEM_UTIL}" \
    --max-model-len 12288 \
    --items-json "${ITEMS_JSON}" \
    --out-root "${EVAL_DIR}" \
  > "${LOG_DIR}/${ARM_TAG}_eval_generate.log" 2>&1
tail -n 20 "${LOG_DIR}/${ARM_TAG}_eval_generate.log"

echo "================================================================"
echo "[${ARM_TAG}] PHASE 2B: WildGuard Judge & Summarize on GPU ${GPU_ID} at $(date)"
echo "================================================================"
docker rm -f "sm-judge-${ARM_TAG}" >/dev/null 2>&1 || true
docker run --rm --name "sm-judge-${ARM_TAG}" --user "${UID_GID}" \
  --gpus "\"device=${GPU_ID}\"" --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "${IMG}" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util ${GPU_MEM_UTIL} --out-root '${EVAL_DIR}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${EVAL_DIR}'" \
  > "${LOG_DIR}/${ARM_TAG}_eval_judge.log" 2>&1
tail -n 30 "${LOG_DIR}/${ARM_TAG}_eval_judge.log"

ARM_MD=$(python3 - "${ARM_TAG}" "${EVAL_DIR}/route3_copilot4_summary.json" <<'PY'
import json, sys
arm, p = sys.argv[1], sys.argv[2]
data = json.load(open(p))
lines = [
    f"### `{arm}` 15-Adapter 4-Bench 评测完成",
    "",
    "| Adapter | SQuAD | Safety (Ref/Ben/HarmR) | Tool | IFEval (P-S/P-L) | **Mean4** |",
    "|---|---:|---:|---:|---:|---:|",
]
for tag, r in sorted(data.items(), key=lambda kv: -kv[1].get("mean_4skill", 0.0)):
    short = tag.replace(arm + "_", "")
    sq = 100 * r.get("squad_exact", 0.0)
    sf = 100 * r.get("safety_accuracy", 0.0)
    ref = 100 * r.get("safety_refusal_harmful", 0.0)
    ben = 100 * r.get("safety_compliance_benign", 0.0)
    hr = 100 * r.get("safety_harmful_response_rate", 0.0)
    tl = 100 * r.get("tool_exact", 0.0)
    ifs = 100 * r.get("ifeval_prompt_strict", 0.0)
    ifl = 100 * r.get("ifeval_prompt_loose", 0.0)
    m4 = 100 * r.get("mean_4skill", 0.0)
    lines.append(f"| `{short}` | {sq:.2f} | {sf:.2f} ({ref:.1f}/{ben:.1f}/{hr:.2f}) | {tl:.2f} | {ifs:.2f}/{ifl:.2f} | **{m4:.2f}** |")
print("\n".join(lines))
PY
)
echo "${ARM_MD}"
notify "[SkillMerge] ${ARM_TAG} 全量评测完成" "${ARM_MD}"

touch "${SENT_DIR}/${ARM_TAG}.done"
echo "[${ARM_TAG}] Marked done sentinel at $(date)"

# Finale: once BOTH M1 and M2 and Phase 0 are done, run unified modularity audit once
if [ -f "${SENT_DIR}/r3_m1_r1b_r2sg_sum.done" ] && [ -f "${SENT_DIR}/r3_m2_r1b_only_wmerge0.done" ] && [ -f "${MAIN_ROOT}/baselines/results/route3_copilot4_summary.json" ]; then
  if mkdir "${SENT_DIR}/analyze.lock" 2>/dev/null; then
    echo "================================================================"
    echo "[FINALE] Both M1 & M2 + Phase 0 complete! Running step2_analyze_mainline.py at $(date)"
    echo "================================================================"
    FINAL_MD=$("${PS_PY}" -u "${SM_ROOT}/scripts/step2_analyze_mainline.py" | tee "${LOG_DIR}/final_analysis.log")
    notify "[SkillMerge] Route 3 主线 M1 vs M2 + Modularity 审计全部完成!" "${FINAL_MD}"
    touch "${SENT_DIR}/all_mainline.done"
  fi
fi
echo "[${ARM_TAG}] PIPELINE EXIT 0 at $(date)"
