#!/usr/bin/env bash
# Lightweight queue watcher: waits for Round 2B (`run_round2b_weighted_opfrob_9b.sh`)
# and GPU 5 & GPU 6 free VRAM (>= 45000 MiB) to clear cleanly, then resumes Route 3
# (`run_route3_copilot4_campaign.sh`, which skips completed Phase A runs and runs B->C->D).
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_SCRIPT="${SM_ROOT}/scripts/run_route3_copilot4_campaign.sh"
LOG_ROOT="${SM_ROOT}/work/route3_4skill/logs"
RESUME_LOG="${LOG_ROOT}/master_r3_resume.log"
mkdir -p "$LOG_ROOT"

GPU_A="${GPU_A:-5}"
GPU_B="${GPU_B:-6}"
MIN_FREE_MIB="${MIN_FREE_MIB:-45000}"
POLL_SEC="${POLL_SEC:-60}"

is_ready() {
  local r2b_alive=0 train_alive=0 r3_alive=0 r2b_docker=0
  pgrep -f "run_round2b_weighted_opfrob_9b.sh" >/dev/null 2>&1 && r2b_alive=1 || true
  pgrep -f "train_stage25_parametric.py" >/dev/null 2>&1 && train_alive=1 || true
  pgrep -f "run_route3_copilot4_campaign.sh" >/dev/null 2>&1 && r3_alive=1 || true
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qE '^(ps-r2b-|sm-r3-)' && r2b_docker=1 || true

  local f_a f_b
  f_a="$(nvidia-smi -i "$GPU_A" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  f_b="$(nvidia-smi -i "$GPU_B" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"

  STATE_STR="r2b=${r2b_alive} train=${train_alive} docker=${r2b_docker} r3=${r3_alive} GPU${GPU_A}_free=${f_a}MiB GPU${GPU_B}_free=${f_b}MiB"
  if [ "$r2b_alive" -eq 0 ] && [ "$train_alive" -eq 0 ] && [ "$r2b_docker" -eq 0 ] && [ "$r3_alive" -eq 0 ] \
     && [ "$f_a" -ge "$MIN_FREE_MIB" ] && [ "$f_b" -ge "$MIN_FREE_MIB" ]; then
    return 0
  fi
  return 1
}

echo "[R3-QUEUE] Started watcher PID=$$ at $(date) (need GPU${GPU_A}/${GPU_B} >= ${MIN_FREE_MIB}MiB)"
while true; do
  if is_ready; then
    echo "[R3-QUEUE] Ready candidate at $(date): ${STATE_STR}; debouncing 15s..."
    sleep 15
    if is_ready; then
      echo "[R3-QUEUE] CONFIRMED READY at $(date): ${STATE_STR}"
      break
    fi
  fi
  echo "[R3-QUEUE] Waiting at $(date): ${STATE_STR}"
  sleep "$POLL_SEC"
done

echo "[R3-QUEUE] Launching ${R3_SCRIPT} -> ${RESUME_LOG} at $(date)"
exec bash "$R3_SCRIPT" >> "$RESUME_LOG" 2>&1
