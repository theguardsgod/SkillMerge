#!/usr/bin/env bash
# Robust per-GPU Stage-2B LoRA queue runner: launches a fresh `docker run --rm`
# container for each individual LoRA (prevents long-lived container NVML dropouts),
# skips already-completed runs (train.json exists), and retries once on transient errors.
# Usage: bash run_stage2b_queue.sh <gpu_id> <log_name> "skill:seed" "skill:seed" ...
set -euo pipefail

GPU="$1"
LOG_NAME="$2"
shift 2
ITEMS=("$@")

SM_ROOT="/data/liuchenyu/SkillMerge"
LOG_FILE="${SM_ROOT}/work/logs/stage2b/${LOG_NAME}.log"
mkdir -p "$(dirname "$LOG_FILE")"
exec >> "$LOG_FILE" 2>&1

echo "[QUEUE G${GPU} $(date)] starting ${#ITEMS[@]} runs: ${ITEMS[*]}"

for item in "${ITEMS[@]}"; do
  sk="${item%%:*}"
  sd="${item##*:}"
  out="work/runs/qwen35_9b/${sk}/seed${sd}"
  abs_out="${SM_ROOT}/${out}"
  cname="sm-s2b-g${GPU}-${sk//_/-}-s${sd}"

  if [ -f "${abs_out}/train.json" ]; then
    echo "[SKIP G${GPU} $(date)] ${sk}/seed${sd} already has train.json"
    continue
  fi

  ok=0
  for attempt in 1 2; do
    echo "[RUN G${GPU} attempt=${attempt} $(date)] ${sk}/seed${sd} -> ${out}"
    docker rm -f "$cname" >/dev/null 2>&1 || true
    # Clean partial directory before fresh start (docker owns root files)
    if [ -d "$abs_out" ] && [ ! -f "${abs_out}/train.json" ]; then
      docker run --rm -v /data/liuchenyu:/data/liuchenyu local/skillvec:0.26.0 rm -rf "$abs_out"
    fi
    if docker run --rm --name "$cname" \
      --gpus "\"device=${GPU}\"" --ipc=host --network host \
      -v /data/liuchenyu:/data/liuchenyu \
      -v /data/liuchenyu/.triton:/root/.triton \
      -w /data/liuchenyu/SkillMerge \
      -e PYTHONPATH=/data/liuchenyu/SkillVec/src \
      -e HF_HOME=/data/liuchenyu/.cache/huggingface \
      local/skillvec:0.26.0 \
      python3 scripts/train_qwen35_9b_skillvec.py \
        --model qwen35_9b \
        --base /data/liuchenyu/models/Qwen3.5-9B \
        --data "work/tokenized/qwen35_9b/${sk}" \
        --seed "${sd}" \
        --out "${out}"; then
      echo "[DONE G${GPU} $(date)] ${sk}/seed${sd}"
      ok=1
      break
    else
      echo "[WARN G${GPU} attempt=${attempt} $(date)] ${sk}/seed${sd} failed; sleeping 10s before retry"
      sleep 10
    fi
  done

  if [ "$ok" -ne 1 ]; then
    echo "[FATAL G${GPU} $(date)] ${sk}/seed${sd} failed after 2 attempts"
    exit 1
  fi
done

echo "[ALL_DONE G${GPU} $(date)] completed all ${#ITEMS[@]} runs!"
