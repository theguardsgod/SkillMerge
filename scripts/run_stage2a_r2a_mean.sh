#!/usr/bin/env bash
# Stage 2A Completion: Run only the 4 remaining informative R2A Mean (alpha=0.8) runs
# after confirming Plain Sum collapses to 0.00% (0/274 on both PS-R1 and LS-R1).
#   - GPU 5 (port 28615): ps_r2a_pthink_mean_a08, ps_r2a_pnothink_mean_a08
#   - GPU 6 (port 28616): ls_r2a_pthink_mean_a08, ls_r2a_pnothink_mean_a08
# Aggregates all 10 Stage-2A completed runs (6 prior + 4 R2A) into stage2a_summary.json.
set -euo pipefail

PS_ROOT="/data/liuchenyu/ParametricSkills"
PS_DIR="${PS_ROOT}/inference"
S2S_DIR="/data/liuchenyu/skill2steer"
SM_WORK="/data/liuchenyu/SkillMerge/work"
AD_ROOT="${SM_WORK}/adapters/stage2a"
LOG_DIR="${SM_WORK}/logs/stage2a"
OUT_ROOT="${SM_WORK}/results/stage2a"
MODEL_DIR="/data/liuchenyu/models/Qwen3.5-9B"
VLLM_IMG="local/vllm-nightly:0.20.2-dev338-20260515-105847"

ALF_PY="${S2S_DIR}/.venv/bin/python"
PS_PY="${PS_DIR}/.venv/bin/python"

mkdir -p "$LOG_DIR" "$OUT_ROOT"

API_KEY="$(cat "${PS_ROOT}/.staging/vllm_api_key")"
export SKILLEVAL_QWEN_API_KEY="$API_KEY"
export VLLM_USE_FLASHINFER_SAMPLER=0
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy=127.0.0.1,localhost,::1
export TOKENIZERS_PARALLELISM=false
export ALFWORLD_DATA="/data/liuchenyu/datasets/LatentSkill/alfworld_data/alfworld"

cleanup() {
  docker rm -f sm-s2a-r2a-g5 sm-s2a-r2a-g6 >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

cat << 'EOF_G5' > "${LOG_DIR}/map_r2a_g5.json"
{
  "ps_r2a_pthink_mean_a08":   ["PS-R2A SkillVec (I-P_think) Mean a=0.8 (r=40)",   "ps-r2a-pt-m"],
  "ps_r2a_pnothink_mean_a08": ["PS-R2A SkillVec (I-P_nothink) Mean a=0.8 (r=40)", "ps-r2a-pn-m"]
}
EOF_G5

cat << 'EOF_G6' > "${LOG_DIR}/map_r2a_g6.json"
{
  "ls_r2a_pthink_mean_a08":   ["LS-R2A SkillVec (I-P_think) Mean a=0.8 (r=40)",   "ls-r2a-pt-m"],
  "ls_r2a_pnothink_mean_a08": ["LS-R2A SkillVec (I-P_nothink) Mean a=0.8 (r=40)", "ls-r2a-pn-m"]
}
EOF_G6

run_batch() {
  local gpu="$1"
  local port="$2"
  local cname="$3"
  local batch="$4"
  local workers="$5"
  local map_json="$6"
  local strategies="$7"
  local summary_json="$8"
  local out_dir="$9"
  shift 9
  local lora_mods=("$@")

  local first_lora="${lora_mods[0]%%=*}"
  local srv_log="${LOG_DIR}/srv_${batch}.log"
  docker rm -f "$cname" >/dev/null 2>&1 || true

  local free_mib util max_len max_seqs
  free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  util="$("$PS_PY" -c "print(min(0.82, max(0.49, round((${free_mib} - 7200) / 81920.0, 2))))")"
  if [ "$free_mib" -ge 53000 ]; then
    max_len=24576
    max_seqs=96
  else
    max_len=20480
    max_seqs=64
  fi

  echo "[G${gpu}][${batch}] Starting ${cname} (free=${free_mib}MiB, util=${util}, port=${port}) at $(date)"
  docker run -d --name "$cname" \
    --gpus "\"device=${gpu}\"" --network host --ipc=host \
    -e VLLM_API_KEY="$API_KEY" \
    -v "/data/liuchenyu/SkillMerge:/data/liuchenyu/SkillMerge:ro" \
    -v "/data/liuchenyu/models:/data/liuchenyu/models:ro" \
    -v "/data/liuchenyu/.cache/vllm:/root/.cache/vllm" \
    "$VLLM_IMG" \
    "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 --dtype bfloat16 --lora-dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$max_len" --max-num-seqs "$max_seqs" \
    --enable-chunked-prefill --enable-prefix-caching \
    --enable-lora --max-lora-rank 64 --max-loras 2 \
    --lora-modules "${lora_mods[@]}" >/dev/null

  local ready=0
  for i in $(seq 1 240); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$cname"; then
      echo "[G${gpu}][${batch}] ERROR: container exited early"
      docker logs "$cname" > "$srv_log" 2>&1 || true
      tail -n 40 "$srv_log" || true
      break
    fi
    if curl --noproxy '*' -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:${port}/v1/models" | grep -q "\"${first_lora}\""; then
      ready=1
      echo "[G${gpu}][${batch}] READY on port ${port} after $((i*2))s at $(date)"
      break
    fi
    sleep 2
  done

  local rc=0
  if [ "$ready" -eq 1 ]; then
    "$ALF_PY" -u "${PS_DIR}/run_alfworld_p0_p1.py" \
      --split-mode full274 \
      --model-label "Qwen3.5-9B Stage-2A R2A (${batch})" \
      --base-served qwen3.5-9b \
      --ports "$port" --workers "$workers" \
      --history-length 50 --obs-max-chars 0 \
      --max-steps 50 --max-new-tokens 3072 --gen-window-start 0 \
      --strategy-map-json "$map_json" \
      --strategies "$strategies" \
      --out-dir "$out_dir" \
      --summary-json "$summary_json" \
      > "${LOG_DIR}/eval_${batch}.log" 2>&1 || rc=$?
  else
    rc=1
  fi

  docker logs "$cname" > "$srv_log" 2>&1 || true
  docker rm -f "$cname" >/dev/null 2>&1 || true
  sleep 3
  echo "[G${gpu}][${batch}] Finished rc=${rc} at $(date)"
  return "$rc"
}

(
  run_batch 5 28615 sm-s2a-r2a-g5 "ps_r2a_mean" 56 \
    "${LOG_DIR}/map_r2a_g5.json" \
    "ps_r2a_pthink_mean_a08,ps_r2a_pnothink_mean_a08" \
    "${OUT_ROOT}/stage2a_ps_r2a_summary.json" \
    "${OUT_ROOT}/ps_episodes" \
    "ps-r2a-pt-m=${AD_ROOT}/ps_r2a/pthink_mean_a08" \
    "ps-r2a-pn-m=${AD_ROOT}/ps_r2a/pnothink_mean_a08"
) &
PID_G5=$!

(
  run_batch 6 28616 sm-s2a-r2a-g6 "ls_r2a_mean" 64 \
    "${LOG_DIR}/map_r2a_g6.json" \
    "ls_r2a_pthink_mean_a08,ls_r2a_pnothink_mean_a08" \
    "${OUT_ROOT}/stage2a_ls_r2a_summary.json" \
    "${OUT_ROOT}/ls_episodes" \
    "ls-r2a-pt-m=${AD_ROOT}/ls_r2a/pthink_mean_a08" \
    "ls-r2a-pn-m=${AD_ROOT}/ls_r2a/pnothink_mean_a08"
) &
PID_G6=$!

RC5=0; wait "$PID_G5" || RC5=$?
RC6=0; wait "$PID_G6" || RC6=$?
echo "[STAGE2A_R2A] Worker exit codes: GPU5=${RC5} GPU6=${RC6} at $(date)"

"$ALF_PY" - << 'PY_AGG'
import json, datetime as dt
from pathlib import Path
root = Path("/data/liuchenyu/SkillMerge/work/results/stage2a")
out = {
    "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
    "protocol": "Qwen3.5-9B | ALFWorld Full-274 | h=50, obs=0, 3072 + thinking_closure | Stage-2A (I - P P^T)",
    "note": "Plain Sum confirmed 0.00% collapse (0/274 on PS-R1 & LS-R1 P_think; 0/135 & 0/165 on P_nothink); remaining 4 R2A Plain Sum skipped.",
    "batches": {},
}
for fn in (
    "stage2a_ps_summary.json",
    "stage2a_ls_summary.json",
    "stage2a_ps_r2a_summary.json",
    "stage2a_ls_r2a_summary.json",
):
    fp = root / fn
    if fp.is_file():
        out["batches"][fn] = json.loads(fp.read_text(encoding="utf-8"))
(root / "stage2a_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[STAGE2A] Wrote {root / 'stage2a_summary.json'}")
PY_AGG

[ "$RC5" -eq 0 ] && [ "$RC6" -eq 0 ]
echo "[STAGE2A_R2A] COMPLETED AT $(date)"
