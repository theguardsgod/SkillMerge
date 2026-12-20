#!/usr/bin/env bash
# Route 1: Base-Ability Preservation Campaign (MGSM + Global-MMLU-Lite + MMLU-Pro = 2,050 Qs/model)
# across 12 flagship Qwen3.5-9B ALFWorld 5-in-1 models on GPU 5 & GPU 6 (~25-40 min total).
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
SM_WORK="${SM_ROOT}/work"
PS_AD="/data/liuchenyu/ParametricSkills/inference/adapters"
AD_2B="${SM_WORK}/adapters/stage2b"
AD_ABL="${SM_WORK}/adapters/stage2b_ablations"
LOG_DIR="${SM_WORK}/logs/route1"
OUT_ROOT="${SM_WORK}/results/route1"
FOLD_DIR="${SM_WORK}/folded/route1_ties_3s"
MODEL_DIR="/data/liuchenyu/models/Qwen3.5-9B"
IMG="local/skillvec:0.26.0"

mkdir -p "$LOG_DIR" "$OUT_ROOT"

cat << EOF_G5 > "${LOG_DIR}/items_g5.json"
[
  {"tag": "base_9b",          "adapter_path": "none"},
  {"tag": "ls_r2a_mcknots035","adapter_path": "${PS_AD}/latentskill-9b-r2a-arm1/alf-mcknots035-a08"},
  {"tag": "ls_r1_opsum_r40",  "adapter_path": "${PS_AD}/latentskill-9b-r1-flat/alf-opsum-r40-a08"},
  {"tag": "ps_r1_mcknots035", "adapter_path": "${PS_AD}/alfworld-9b-ma-dw1p5/alf-mcknots035-a08"},
  {"tag": "ps_r1_opsum_r8",   "adapter_path": "${PS_AD}/alfworld-9b-ma-dw1p5/alf-opsum-r8-a08"},
  {"tag": "joint_sft_s0",     "adapter_path": "${AD_2B}/joint_s0"},
  {"tag": "sv_r16_sum_svd_r8","adapter_path": "${AD_ABL}/sv_r16_sum_svd_r8"}
]
EOF_G5

cat << EOF_G6 > "${LOG_DIR}/items_g6_lora.json"
[
  {"tag": "sv_r16_sum",       "adapter_path": "${AD_2B}/sv_r16_sum"},
  {"tag": "sv_r16_qonly_sum", "adapter_path": "${AD_ABL}/sv_r16_qonly_sum"},
  {"tag": "opcm_s0",          "adapter_path": "${AD_2B}/opcm_s0"},
  {"tag": "sum_s0",           "adapter_path": "${AD_2B}/sum_s0"}
]
EOF_G6

cat << 'EOF_G6D' > "${LOG_DIR}/items_g6_ties.json"
[
  {"tag": "ties_3s", "adapter_path": "none"}
]
EOF_G6D

calc_util() {
  local gpu="$1"
  local free_mib
  free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  python3 -c "print(min(0.75, max(0.42, round((${free_mib} - 7200) / 81920.0, 2))))"
}

cleanup() {
  docker rm -f sm-r1-g5 sm-r1-g6 sm-r1-g6d >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

# GPU 5 Worker: 7 models (r<=64)
(
  u5="$(calc_util 5)"
  echo "[R1][G5] Launching 7 models (max_lora_rank=64, util=${u5}) at $(date)"
  docker rm -f sm-r1-g5 >/dev/null 2>&1 || true
  docker run --rm --name sm-r1-g5 \
    --gpus '"device=5"' --network host --ipc=host \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" \
    python3 -u scripts/run_route1_base_abilities.py \
      --model-path "$MODEL_DIR" \
      --mode lora --max-lora-rank 64 --gpu-mem-util "$u5" \
      --max-model-len 16384 --max-tokens 8192 \
      --items-json "${LOG_DIR}/items_g5.json" \
      --out-summary "${OUT_ROOT}/summary_g5.json" \
    > "${LOG_DIR}/eval_g5.log" 2>&1
  echo "[R1][G5] Finished at $(date)"
) &
PID_G5=$!

# GPU 6 Worker: 4 models (r=128) -> dense fold & eval ties_3s
(
  u6="$(calc_util 6)"
  echo "[R1][G6] Launching 4 models (max_lora_rank=128, util=${u6}) at $(date)"
  docker rm -f sm-r1-g6 >/dev/null 2>&1 || true
  docker run --rm --name sm-r1-g6 \
    --gpus '"device=6"' --network host --ipc=host \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" \
    python3 -u scripts/run_route1_base_abilities.py \
      --model-path "$MODEL_DIR" \
      --mode lora --max-lora-rank 128 --gpu-mem-util "$u6" \
      --max-model-len 16384 --max-tokens 8192 \
      --items-json "${LOG_DIR}/items_g6_lora.json" \
      --out-summary "${OUT_ROOT}/summary_g6_lora.json" \
    > "${LOG_DIR}/eval_g6_lora.log" 2>&1
  echo "[R1][G6] LoRA batch finished at $(date); folding ties_3s..."

  docker run --rm -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge \
    -e PYTHONPATH=/data/liuchenyu/SkillVec/src \
    "$IMG" \
    bash -lc "rm -rf '${FOLD_DIR}' && python3 scripts/fold_qwen35_9b_dense.py --model qwen35_9b --base '${MODEL_DIR}' --adapter '${AD_2B}/ties_3s' --out '${FOLD_DIR}'" \
    > "${LOG_DIR}/fold_ties_3s.log" 2>&1

  u6d="$(calc_util 6)"
  echo "[R1][G6] Evaluating dense folded ties_3s (util=${u6d}) at $(date)"
  docker rm -f sm-r1-g6d >/dev/null 2>&1 || true
  docker run --rm --name sm-r1-g6d \
    --gpus '"device=6"' --network host --ipc=host \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" \
    python3 -u scripts/run_route1_base_abilities.py \
      --model-path "$FOLD_DIR" \
      --mode dense --gpu-mem-util "$u6d" \
      --max-model-len 16384 --max-tokens 8192 \
      --items-json "${LOG_DIR}/items_g6_ties.json" \
      --out-summary "${OUT_ROOT}/summary_g6_ties.json" \
    > "${LOG_DIR}/eval_g6_ties.log" 2>&1

  docker run --rm -v /data/liuchenyu:/data/liuchenyu "$IMG" rm -rf "$FOLD_DIR" "${FOLD_DIR}.receipt.json"
  echo "[R1][G6] All finished & cleaned at $(date)"
) &
PID_G6=$!

RC5=0; wait "$PID_G5" || RC5=$?
RC6=0; wait "$PID_G6" || RC6=$?
echo "[ROUTE1] Worker exit codes: GPU5=${RC5} GPU6=${RC6} at $(date)"

docker run --rm -v /data/liuchenyu:/data/liuchenyu "$IMG" bash -lc "chmod -R a+rX '${OUT_ROOT}'" >/dev/null 2>&1 || true

python3 - << 'PY_AGG'
import json, datetime as dt
from pathlib import Path

root = Path("/data/liuchenyu/SkillMerge/work/results/route1")
models = {}
for fp in sorted(root.glob("summary_*.json")):
    models.update(json.loads(fp.read_text(encoding="utf-8")))
out = {
    "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
    "protocol": "Qwen3.5-9B | SkillVec Base-Ability Preservation (MGSM 250 + Global-MMLU-Lite 400 + MMLU-Pro 1400) | enable_thinking=False, greedy, seed=300",
    "models": models,
}
dst = root / "route1_base_abilities_summary.json"
dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[ROUTE1] Wrote unified summary -> {dst} ({len(models)} models)")
PY_AGG

[ "$RC5" -eq 0 ] && [ "$RC6" -eq 0 ]
echo "[ROUTE1] ALL 12 MODELS COMPLETED AT $(date)"
