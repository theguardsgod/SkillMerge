#!/usr/bin/env bash
# Route 3 Stage 3 Opportunistic GPU 6 Single-Arm Runner (`r3_v3_gseq_reg_noP`).
#
# Safely utilizes the ~20h idle window on GPU 6 after `aios_m4` finishes its GPU 6 Phase A queue
# (`m1/s0, m4/s0, m1/s1, m4/s1, m1/s2, m4/s2`), since `aios_m4` Phase B is CPU-only and Phase C
# runs exclusively on GPU 5.
#
# Guard conditions (with 30s debounce):
#   1. `/data/liuchenyu/SkillMerge/work/aios_m4/runs/qwen35_9b/m4/seed2/adapter_model.safetensors` exists
#   2. No `aios-sft-g6-*` or `sm-r3-*` container is running
#   3. No `train_route3_copilot4_hypernet` is running
#   4. GPU 6 free VRAM >= 48000 MiB
#
# Runs `r3_v3_gseq_reg_noP` (2 epochs, global_skill_equal + Op-Norm 15 + IFEval KL 0.20, noP) ->
# 11-model 4-benchmark vLLM eval (GPU 6, util=0.52) -> WildGuard Judge (GPU 6, util=0.52) -> Summarize.
# When full Stage 3 (`run_route3_stage3_campaign.sh`) later wakes up after `aios_m4`, it automatically
# skips completed Arm 1 and runs Arm 2 (`r3_v3_gseq_reg_inloopP`).
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
PS_PY="/data/liuchenyu/ParametricSkills/inference/.venv/bin/python"
IMG="local/skillvec:0.26.0"

AIOS_G6_DONE="/data/liuchenyu/SkillMerge/work/aios_m4/runs/qwen35_9b/m4/seed2/adapter_model.safetensors"
HN_RUN_ROOT="${R3_WORK}/runs/hypernet_4b_v3"
HN_AD_ROOT="${R3_WORK}/adapters/hypernet_4b_v3"
RES_ROOT="${R3_WORK}/results"
LOG_ROOT="${R3_WORK}/logs/stage3_v3"
mkdir -p "$HN_RUN_ROOT" "$HN_AD_ROOT" "$RES_ROOT" "$LOG_ROOT"
UID_GID="$(id -u):$(id -g)"

ARM1="r3_v3_gseq_reg_noP"

is_gpu6_ready() {
  local m4s2_done=0 g6_docker=0 hn_alive=0
  [ -f "$AIOS_G6_DONE" ] && m4s2_done=1 || true
  docker ps --format '{{.Names}}' 2>/dev/null | grep -qE '^(aios-sft-g6-|aios-eval-g6-|sm-r3-)' && g6_docker=1 || true
  pgrep -f "train_route3_copilot4_hypernet" >/dev/null 2>&1 && hn_alive=1 || true

  local f6
  f6="$(nvidia-smi -i 6 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"

  STATE_STR="m4s2_done=${m4s2_done} g6_docker=${g6_docker} hn=${hn_alive} GPU6_free=${f6}MiB"
  if [ "$m4s2_done" -eq 1 ] && [ "$g6_docker" -eq 0 ] && [ "$hn_alive" -eq 0 ] && [ "$f6" -ge 48000 ]; then
    return 0
  fi
  return 1
}

echo "[STAGE3-G6] Started GPU6 single-arm watcher PID=$$ at $(date) (waiting for m4/seed2 + GPU6 >= 48000 MiB)"
while true; do
  if is_gpu6_ready; then
    echo "[STAGE3-G6] Candidate ready at $(date): ${STATE_STR}; debouncing 30s..."
    sleep 30
    if is_gpu6_ready; then
      echo "[STAGE3-G6] CONFIRMED READY at $(date): ${STATE_STR}"
      break
    fi
  fi
  echo "[STAGE3-G6] Waiting at $(date): ${STATE_STR}"
  sleep 60
done

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "================================================================"
echo "[STAGE3-G6] PHASE 1: Training ${ARM1} on GPU 6 (2 epochs) at $(date)"
echo "================================================================"
if [ -f "${HN_RUN_ROOT}/${ARM1}/summary_${ARM1}.json" ]; then
  echo "[STAGE3-G6] SKIP ${ARM1} already finished"
else
  CUDA_VISIBLE_DEVICES=6 "$PS_PY" -u "${SM_ROOT}/scripts/train_route3_copilot4_hypernet_v2.py" \
    --arm-tag "$ARM1" \
    --decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
    --merge-rank 8 --merge-scale 0.25 \
    --sampler-mode balanced --ce-balance global_skill_equal --val-select skill_equal \
    --op-norm-weight 0.15 --op-norm-target 15.0 \
    --kl-weight 0.20 --kl-skills ifeval \
    --epochs 2 --bs 8 --accum 2 --lr 1e-4 --warmup 50 --max-len 1536 --eval-every 250 \
    --save-epoch-ckpts --gpu 0 --seed 42 \
    --out-dir "${HN_RUN_ROOT}/${ARM1}" \
    --adapters-out "$HN_AD_ROOT" \
    > "${LOG_ROOT}/train_${ARM1}.log" 2>&1
fi
echo "[STAGE3-G6] PHASE 1 DONE at $(date)"

echo "================================================================"
echo "[STAGE3-G6] PHASE 2: 11-Model 4-Benchmark vLLM Eval on GPU 6 at $(date)"
echo "================================================================"
cat > "${LOG_ROOT}/items_${ARM1}.json" <<EOF
[
  {"tag": "${ARM1}_ep1_opsum_r8", "adapter": "${HN_AD_ROOT}/${ARM1}_ep1_opsum_r8"},
  {"tag": "${ARM1}_ep1_mcknots035", "adapter": "${HN_AD_ROOT}/${ARM1}_ep1_mcknots035"},
  {"tag": "${ARM1}_opsum_r8", "adapter": "${HN_AD_ROOT}/${ARM1}_opsum_r8"},
  {"tag": "${ARM1}_opsum_r32", "adapter": "${HN_AD_ROOT}/${ARM1}_opsum_r32"},
  {"tag": "${ARM1}_mcknots035", "adapter": "${HN_AD_ROOT}/${ARM1}_mcknots035"},
  {"tag": "${ARM1}_ag_iso_cts", "adapter": "${HN_AD_ROOT}/${ARM1}_ag_iso_cts"},
  {"tag": "${ARM1}_text_concat", "adapter": "${HN_AD_ROOT}/${ARM1}_text_concat"},
  {"tag": "${ARM1}_single_squad", "adapter": "${HN_AD_ROOT}/${ARM1}_single_squad"},
  {"tag": "${ARM1}_single_safety", "adapter": "${HN_AD_ROOT}/${ARM1}_single_safety"},
  {"tag": "${ARM1}_single_tool_calling", "adapter": "${HN_AD_ROOT}/${ARM1}_single_tool_calling"},
  {"tag": "${ARM1}_single_ifeval", "adapter": "${HN_AD_ROOT}/${ARM1}_single_ifeval"}
]
EOF

docker rm -f sm-r3-st3-arm1-eval >/dev/null 2>&1 || true
docker run --rm --name sm-r3-st3-arm1-eval --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 32 \
    --gpu-mem-util 0.52 --max-model-len 12288 \
    --items-json "${LOG_ROOT}/items_${ARM1}.json" --out-root "$RES_ROOT" \
  > "${LOG_ROOT}/eval_g6_${ARM1}.log" 2>&1
echo "[STAGE3-G6] PHASE 2 DONE at $(date)"

echo "================================================================"
echo "[STAGE3-G6] PHASE 3: WildGuard Judge (GPU 6) + Summarize at $(date)"
echo "================================================================"
docker rm -f sm-r3-st3-arm1-judge >/dev/null 2>&1 || true
docker run --rm --name sm-r3-st3-arm1-judge --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.52 --out-root '${RES_ROOT}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${RES_ROOT}'" \
  > "${LOG_ROOT}/eval_judge_${ARM1}.log" 2>&1

echo "[STAGE3-G6] ALL PHASES FOR ${ARM1} COMPLETE AT $(date)"
