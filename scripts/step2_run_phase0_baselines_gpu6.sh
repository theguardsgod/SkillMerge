#!/usr/bin/env bash
# Route 3 Mainline Phase 0: Export & Evaluate Apples-to-Apples `ifeval_clean_v2` Native SFT & SkillVec Baselines on GPU 6.
# Strictly isolated under /data/liuchenyu/SkillMerge/work/route3_4skill/mainline_v2_r2_r1b/baselines/
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
BASE_OUT="${R3_WORK}/mainline_v2_r2_r1b/baselines"
LOG_DIR="${BASE_OUT}/logs"
RES_DIR="${BASE_OUT}/results"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"
NOTIFY="${SM_ROOT}/scripts/pushplus_notify.py"

mkdir -p "${LOG_DIR}" "${RES_DIR}"

notify() {
  local title="$1"
  local body="$2"
  python3 "${NOTIFY}" --title "${title}" --content "${body}" >/dev/null 2>&1 || true
}

on_err() {
  local rc=$?
  local line=$1
  echo "[PHASE0][ERR] rc=${rc} at line ${line} ($(date))"
  notify "[SkillMerge] Phase 0 Clean-v2 Baselines FAILED" "rc=${rc} at line ${line} on GPU 6. Check ${LOG_DIR}."
  exit "${rc}"
}
trap 'on_err $LINENO' ERR

echo "================================================================"
echo "[PHASE0] Step 1: Export clean_v2 SkillVec & SFT baselines at $(date)"
echo "================================================================"
docker rm -f sm-phase0-export >/dev/null 2>&1 || true
docker run --rm --name sm-phase0-export --user "$UID_GID" \
  --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step2_export_clean_v2_baselines.py \
  > "${LOG_DIR}/export.log" 2>&1
tail -n 30 "${LOG_DIR}/export.log"

echo "================================================================"
echo "[PHASE0] Step 2: Generate 4-Benchmark Outputs on GPU 6 at $(date)"
echo "================================================================"
docker rm -f sm-phase0-eval >/dev/null 2>&1 || true
docker run --rm --name sm-phase0-eval --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate \
    --model-path "$BASE_MODEL" \
    --enable-lora \
    --max-lora-rank 64 \
    --gpu-mem-util 0.52 \
    --max-model-len 12288 \
    --items-json "${BASE_OUT}/eval_items_phase0.json" \
    --out-root "${RES_DIR}" \
  > "${LOG_DIR}/eval_generate.log" 2>&1
tail -n 20 "${LOG_DIR}/eval_generate.log"

echo "================================================================"
echo "[PHASE0] Step 3: WildGuard Judge & Summarize on GPU 6 at $(date)"
echo "================================================================"
docker rm -f sm-phase0-judge >/dev/null 2>&1 || true
docker run --rm --name sm-phase0-judge --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.52 --out-root '${RES_DIR}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${RES_DIR}'" \
  > "${LOG_DIR}/eval_judge.log" 2>&1
tail -n 30 "${LOG_DIR}/eval_judge.log"

# Format concise PushPlus summary
SUMMARY_MD=$(python3 - "${RES_DIR}/route3_copilot4_summary.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
lines = [
    "### Phase 0: `clean_v2` Native SFT & SkillVec Baselines (GPU 6 DONE)",
    "",
    "| Model | SQuAD | Safety (Ref/Ben/HarmR) | Tool | IFEval (P-S/P-L) | Mean4 |",
    "|---|---:|---:|---:|---:|---:|",
]
for tag, r in sorted(data.items(), key=lambda kv: -kv[1].get("mean_4skill", 0.0)):
    sq = 100 * r.get("squad_exact", 0.0)
    sf = 100 * r.get("safety_accuracy", 0.0)
    ref = 100 * r.get("safety_refusal_harmful", 0.0)
    ben = 100 * r.get("safety_compliance_benign", 0.0)
    hr = 100 * r.get("safety_harmful_response_rate", 0.0)
    tl = 100 * r.get("tool_exact", 0.0)
    ifs = 100 * r.get("ifeval_prompt_strict", 0.0)
    ifl = 100 * r.get("ifeval_prompt_loose", 0.0)
    m4 = 100 * r.get("mean_4skill", 0.0)
    lines.append(f"| `{tag}` | {sq:.2f} | {sf:.2f} ({ref:.1f}/{ben:.1f}/{hr:.2f}) | {tl:.2f} | {ifs:.2f}/{ifl:.2f} | **{m4:.2f}** |")
print("\n".join(lines))
PY
)
echo "${SUMMARY_MD}"
notify "[SkillMerge] Phase 0 Clean-v2 Baselines 完成" "${SUMMARY_MD}"
echo "[PHASE0] ALL COMPLETE at $(date)"
