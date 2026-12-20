#!/usr/bin/env bash
# Stage 2B Reviewer-Proofing Ablations (6 ALFWorld Full-274 runs on Qwen3.5-9B,
# h=50, obs_max_chars=0, max_new_tokens=3072 + thinking closure) across 4 A100 GPUs (~45-60 min total):
#
#   GPU 5 (port 28725, r<=16, 2 runs): sv_r16_sum_svd_r8, sv_r16_sum_svd_r16
#   GPU 6 (port 28726, r<=16, 2 runs): opcm_s0_svd_r8, opcm_s0_svd_r16
#   GPU 1 (port 28721, r=128, 1 run):  sv_r16_qonly_sum  (Q-only ablation, no P)
#   GPU 3 (port 28723, r=128, 1 run):  sv_r16_pnothink_sum (Q + P_nothink ablation)
set -euo pipefail

PS_ROOT="/data/liuchenyu/ParametricSkills"
PS_DIR="${PS_ROOT}/inference"
S2S_DIR="/data/liuchenyu/skill2steer"
SM_ROOT="/data/liuchenyu/SkillMerge"
SM_WORK="${SM_ROOT}/work"
AD_ABL="${SM_WORK}/adapters/stage2b_ablations"
LOG_DIR="${SM_WORK}/logs/stage2b_ablations"
OUT_ROOT="${SM_WORK}/results/stage2b_ablations"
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
  docker rm -f sm-abl-g1 sm-abl-g3 sm-abl-g5 sm-abl-g6 >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

cat << 'EOF_5' > "${LOG_DIR}/map_g5.json"
{
  "sv_r16_sum_svd_r16": ["SkillVec Native (r=16, P_think, Plain Sum -> SVD r=16)", "sv-svd-r16"],
  "sv_r16_sum_svd_r8":  ["SkillVec Native (r=16, P_think, Plain Sum -> SVD r=8)",  "sv-svd-r8"]
}
EOF_5

cat << 'EOF_6' > "${LOG_DIR}/map_g6.json"
{
  "opcm_s0_svd_r16": ["Native SFT OPCM (seed0, alpha=0.5 -> SVD r=16)", "opcm-svd-r16"],
  "opcm_s0_svd_r8":  ["Native SFT OPCM (seed0, alpha=0.5 -> SVD r=8)",  "opcm-svd-r8"]
}
EOF_6

cat << 'EOF_1' > "${LOG_DIR}/map_g1.json"
{
  "sv_r16_qonly_sum": ["SkillVec Native Ablation: Q-only (r=16, No P, Plain Sum, rank 80)", "sv-qonly"]
}
EOF_1

cat << 'EOF_3' > "${LOG_DIR}/map_g3.json"
{
  "sv_r16_pnothink_sum": ["SkillVec Native Ablation: Q + P_nothink (r=16, Plain Sum, rank 80)", "sv-pnothink"]
}
EOF_3

run_lora_batch() {
  local gpu="$1"
  local port="$2"
  local cname="$3"
  local batch="$4"
  local max_rank="$5"
  local max_loras="$6"
  local workers="$7"
  local map_json="$8"
  local strategies="$9"
  local summary_json="${10}"
  local out_dir="${11}"
  shift 11
  local lora_mods=("$@")

  local first_lora="${lora_mods[0]%%=*}"
  local srv_log="${LOG_DIR}/srv_${batch}.log"
  docker rm -f "$cname" >/dev/null 2>&1 || true

  local free_mib util max_len max_seqs
  free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  util="$("$PS_PY" -c "print(min(0.82, max(0.40, round((${free_mib} - 6800) / 81920.0, 2))))")"
  if [ "$free_mib" -ge 53000 ]; then
    max_len=24576
    max_seqs=96
  elif [ "$free_mib" -ge 49000 ]; then
    max_len=20480
    max_seqs=64
  else
    max_len=16384
    max_seqs=40
  fi

  echo "[G${gpu}][${batch}] Starting ${cname} (free=${free_mib}MiB, util=${util}, max_len=${max_len}, rank=${max_rank}, max_loras=${max_loras}, port=${port}) at $(date)"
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
    --enable-lora --max-lora-rank "$max_rank" --max-loras "$max_loras" \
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
      --model-label "Qwen3.5-9B Stage-2B Ablations (${batch})" \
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
  run_lora_batch 5 28725 sm-abl-g5 "g5_sv_isorank" 16 2 56 \
    "${LOG_DIR}/map_g5.json" \
    "sv_r16_sum_svd_r16,sv_r16_sum_svd_r8" \
    "${OUT_ROOT}/summary_g5_sv_isorank.json" \
    "${OUT_ROOT}/episodes_g5_sv_isorank" \
    "sv-svd-r16=${AD_ABL}/sv_r16_sum_svd_r16" \
    "sv-svd-r8=${AD_ABL}/sv_r16_sum_svd_r8"
) &
PID_G5=$!

(
  run_lora_batch 6 28726 sm-abl-g6 "g6_opcm_isorank" 16 2 60 \
    "${LOG_DIR}/map_g6.json" \
    "opcm_s0_svd_r16,opcm_s0_svd_r8" \
    "${OUT_ROOT}/summary_g6_opcm_isorank.json" \
    "${OUT_ROOT}/episodes_g6_opcm_isorank" \
    "opcm-svd-r16=${AD_ABL}/opcm_s0_svd_r16" \
    "opcm-svd-r8=${AD_ABL}/opcm_s0_svd_r8"
) &
PID_G6=$!

(
  run_lora_batch 1 28721 sm-abl-g1 "g1_sv_qonly" 128 2 32 \
    "${LOG_DIR}/map_g1.json" \
    "sv_r16_qonly_sum" \
    "${OUT_ROOT}/summary_g1_sv_qonly.json" \
    "${OUT_ROOT}/episodes_g1_sv_qonly" \
    "sv-qonly=${AD_ABL}/sv_r16_qonly_sum"
) &
PID_G1=$!

(
  run_lora_batch 3 28723 sm-abl-g3 "g3_sv_pnothink" 128 2 32 \
    "${LOG_DIR}/map_g3.json" \
    "sv_r16_pnothink_sum" \
    "${OUT_ROOT}/summary_g3_sv_pnothink.json" \
    "${OUT_ROOT}/episodes_g3_sv_pnothink" \
    "sv-pnothink=${AD_ABL}/sv_r16_pnothink_sum"
) &
PID_G3=$!

RC1=0; wait "$PID_G1" || RC1=$?
RC3=0; wait "$PID_G3" || RC3=$?
RC5=0; wait "$PID_G5" || RC5=$?
RC6=0; wait "$PID_G6" || RC6=$?
echo "[ABLATIONS] Worker exit codes: GPU1=${RC1} GPU3=${RC3} GPU5=${RC5} GPU6=${RC6} at $(date)"

"$ALF_PY" - << 'PY_AGG'
import json, datetime as dt
from pathlib import Path

root = Path("/data/liuchenyu/SkillMerge/work/results/stage2b_ablations")
out = {
    "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
    "protocol": "Qwen3.5-9B | ALFWorld Full-274 | h=50, obs=0, 3072 + thinking_closure | Stage-2B Iso-Rank & Fairness Ablations",
    "batches": {},
}
for fp in sorted(root.glob("summary_*.json")):
    out["batches"][fp.name] = json.loads(fp.read_text(encoding="utf-8"))
dst = root / "stage2b_ablations_summary.json"
dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[ABLATIONS] Wrote unified summary -> {dst}")
PY_AGG

[ "$RC1" -eq 0 ] && [ "$RC3" -eq 0 ] && [ "$RC5" -eq 0 ] && [ "$RC6" -eq 0 ]
echo "[ABLATIONS] ALL 6 RUNS COMPLETED AT $(date)"
