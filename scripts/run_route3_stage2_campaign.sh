#!/usr/bin/env bash
# Route 3 Stage 2: Disciplined 2-Arm Hypernetwork Upgrade Campaign (Qwen3.5-4B, 4-Skill Enterprise Copilot).
#
# Both arms share exact bug-fixed training infrastructure:
#   - BalancedFourSkillBatchSampler (exact 2/2/2/2 per batch -> 950 exact opt steps/epoch, 100% of 15,200 rows)
#   - Skill-Equal CE (25/25/25/25 exact per skill, curing v1's 1.57%/42.5%/9.47%/46.47% imbalance & 70.2 norm blowup)
#   - Skill-Equal 4-Skill Validation Checkpoint Selection (per-skill loss & acc logged every 250 steps + each epoch)
#   - Differentiable In-Loop Common-Input Projection (A <- A - P P^T A), directly motivated by Stage 1 (+9.6..+10.5 pp IFEval!)
#   - 2 epochs (1,900 opt steps), exporting BOTH epoch-1 snapshot and final best checkpoint
#
# Controlled 2-Arm Comparison:
#   - GPU 5 (`r3_v2_skeq_inloopP`):     Skill-Equal CE + In-Loop P + op_frob 1.5 + MA 0.5 (clean baseline)
#   - GPU 6 (`r3_v2_skeq_inloopP_reg`): Identical + Op-Norm Hinge (target=15.0, w=0.15) + Targeted IFEval Base KL (w=0.20)
#
# Automatically waits for Stage 1 to finish and GPU 5 & GPU 6 >= 45 GiB free, trains both arms in parallel,
# evaluates all exported merged & single adapters in parallel across GPU 5 & 6, and runs WildGuard Judge + Summarize.
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
PS_PY="/data/liuchenyu/ParametricSkills/inference/.venv/bin/python"
IMG="local/skillvec:0.26.0"

HN_RUN_ROOT="${R3_WORK}/runs/hypernet_4b_v2"
HN_AD_ROOT="${R3_WORK}/adapters/hypernet_4b_v2"
RES_ROOT="${R3_WORK}/results"
LOG_ROOT="${R3_WORK}/logs/stage2_v2"
mkdir -p "$HN_RUN_ROOT" "$HN_AD_ROOT" "$RES_ROOT" "$LOG_ROOT"
UID_GID="$(id -u):$(id -g)"

wait_stage1_clear() {
  echo "[STAGE2] Checking Stage 1 completion and GPU 5/6 free VRAM (>= 45000 MiB) at $(date)"
  while true; do
    local st1_alive=0 st1_docker=0
    pgrep -f "run_route3_stage1_diag.sh" >/dev/null 2>&1 && st1_alive=1 || true
    docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^sm-r3-st1-' && st1_docker=1 || true
    local f5 f6
    f5="$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    f6="$(nvidia-smi -i 6 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    if [ "$st1_alive" -eq 0 ] && [ "$st1_docker" -eq 0 ] && [ "$f5" -ge 45000 ] && [ "$f6" -ge 45000 ]; then
      echo "[STAGE2] READY at $(date): GPU5_free=${f5}MiB GPU6_free=${f6}MiB"
      break
    fi
    echo "[STAGE2] Waiting ($(date)): st1=${st1_alive} docker=${st1_docker} GPU5_free=${f5}MiB GPU6_free=${f6}MiB"
    sleep 20
  done
}

wait_stage1_clear

echo "================================================================"
echo "[STAGE2] PHASE 1: Parallel 2-Epoch Training (GPU 5 & GPU 6) at $(date)"
echo "================================================================"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ARM1="r3_v2_skeq_inloopP"
ARM2="r3_v2_skeq_inloopP_reg"

(
  if [ -f "${HN_RUN_ROOT}/${ARM1}/summary_${ARM1}.json" ]; then
    echo "[STAGE2][GPU5] SKIP ${ARM1} already finished"
  else
    CUDA_VISIBLE_DEVICES=5 "$PS_PY" -u "${SM_ROOT}/scripts/train_route3_copilot4_hypernet_v2.py" \
      --arm-tag "$ARM1" \
      --decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
      --merge-rank 8 --merge-scale 0.25 \
      --sampler-mode balanced --ce-balance skill_equal --val-select skill_equal \
      --in-loop-p \
      --op-norm-weight 0.0 --kl-weight 0.0 \
      --epochs 2 --bs 8 --accum 2 --lr 1e-4 --warmup 50 --max-len 1536 --eval-every 250 \
      --save-epoch-ckpts --gpu 0 --seed 42 \
      --out-dir "${HN_RUN_ROOT}/${ARM1}" \
      --adapters-out "$HN_AD_ROOT"
  fi
) > "${LOG_ROOT}/train_${ARM1}.log" 2>&1 &
PID_5=$!

(
  if [ -f "${HN_RUN_ROOT}/${ARM2}/summary_${ARM2}.json" ]; then
    echo "[STAGE2][GPU6] SKIP ${ARM2} already finished"
  else
    CUDA_VISIBLE_DEVICES=6 "$PS_PY" -u "${SM_ROOT}/scripts/train_route3_copilot4_hypernet_v2.py" \
      --arm-tag "$ARM2" \
      --decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
      --merge-rank 8 --merge-scale 0.25 \
      --sampler-mode balanced --ce-balance skill_equal --val-select skill_equal \
      --in-loop-p \
      --op-norm-weight 0.15 --op-norm-target 15.0 \
      --kl-weight 0.20 --kl-skills ifeval \
      --epochs 2 --bs 8 --accum 2 --lr 1e-4 --warmup 50 --max-len 1536 --eval-every 250 \
      --save-epoch-ckpts --gpu 0 --seed 42 \
      --out-dir "${HN_RUN_ROOT}/${ARM2}" \
      --adapters-out "$HN_AD_ROOT"
  fi
) > "${LOG_ROOT}/train_${ARM2}.log" 2>&1 &
PID_6=$!

RC5=0; wait "$PID_5" || RC5=$?
RC6=0; wait "$PID_6" || RC6=$?
echo "[STAGE2] PHASE 1 Training Exit Codes: GPU5(${ARM1})=${RC5} GPU6(${ARM2})=${RC6} at $(date)"
if [ "$RC5" -ne 0 ] || [ "$RC6" -ne 0 ]; then
  echo "[STAGE2] WARNING: At least one training arm failed (RC5=${RC5}, RC6=${RC6}); checking completed arm(s)..."
  if [ "$RC5" -ne 0 ] && [ "$RC6" -ne 0 ]; then
    echo "[STAGE2] FATAL: Both arms failed!"
    exit 1
  fi
fi

echo "================================================================"
echo "[STAGE2] PHASE 2: Parallel 4-Benchmark vLLM Eval (GPU 5=${ARM1}, GPU 6=${ARM2}) at $(date)"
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

cat > "${LOG_ROOT}/items_${ARM2}.json" <<EOF
[
  {"tag": "${ARM2}_ep1_opsum_r8", "adapter": "${HN_AD_ROOT}/${ARM2}_ep1_opsum_r8"},
  {"tag": "${ARM2}_ep1_mcknots035", "adapter": "${HN_AD_ROOT}/${ARM2}_ep1_mcknots035"},
  {"tag": "${ARM2}_opsum_r8", "adapter": "${HN_AD_ROOT}/${ARM2}_opsum_r8"},
  {"tag": "${ARM2}_opsum_r32", "adapter": "${HN_AD_ROOT}/${ARM2}_opsum_r32"},
  {"tag": "${ARM2}_mcknots035", "adapter": "${HN_AD_ROOT}/${ARM2}_mcknots035"},
  {"tag": "${ARM2}_ag_iso_cts", "adapter": "${HN_AD_ROOT}/${ARM2}_ag_iso_cts"},
  {"tag": "${ARM2}_text_concat", "adapter": "${HN_AD_ROOT}/${ARM2}_text_concat"},
  {"tag": "${ARM2}_single_squad", "adapter": "${HN_AD_ROOT}/${ARM2}_single_squad"},
  {"tag": "${ARM2}_single_safety", "adapter": "${HN_AD_ROOT}/${ARM2}_single_safety"},
  {"tag": "${ARM2}_single_tool_calling", "adapter": "${HN_AD_ROOT}/${ARM2}_single_tool_calling"},
  {"tag": "${ARM2}_single_ifeval", "adapter": "${HN_AD_ROOT}/${ARM2}_single_ifeval"}
]
EOF

PID_E5=""; PID_E6=""
if [ "$RC5" -eq 0 ]; then
  (
    docker rm -f sm-r3-st2-eval-g5 >/dev/null 2>&1 || true
    docker run --rm --name sm-r3-st2-eval-g5 --user "$UID_GID" \
      --gpus '"device=5"' --network host --ipc=host \
      -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
      -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
      python3 -u scripts/eval_route3_copilot4.py \
        --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 32 \
        --gpu-mem-util 0.65 --max-model-len 12288 \
        --items-json "${LOG_ROOT}/items_${ARM1}.json" --out-root "$RES_ROOT"
  ) > "${LOG_ROOT}/eval_g5_${ARM1}.log" 2>&1 &
  PID_E5=$!
fi

if [ "$RC6" -eq 0 ]; then
  (
    docker rm -f sm-r3-st2-eval-g6 >/dev/null 2>&1 || true
    docker run --rm --name sm-r3-st2-eval-g6 --user "$UID_GID" \
      --gpus '"device=6"' --network host --ipc=host \
      -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
      -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
      python3 -u scripts/eval_route3_copilot4.py \
        --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 32 \
        --gpu-mem-util 0.52 --max-model-len 12288 \
        --items-json "${LOG_ROOT}/items_${ARM2}.json" --out-root "$RES_ROOT"
  ) > "${LOG_ROOT}/eval_g6_${ARM2}.log" 2>&1 &
  PID_E6=$!
fi

RCE5=0; [ -n "$PID_E5" ] && { wait "$PID_E5" || RCE5=$?; }
RCE6=0; [ -n "$PID_E6" ] && { wait "$PID_E6" || RCE6=$?; }
echo "[STAGE2] PHASE 2 Gen Exit Codes: GPU5=${RCE5} GPU6=${RCE6} at $(date)"

echo "================================================================"
echo "[STAGE2] PHASE 3: WildGuard Judge (GPU 5) + Summarize at $(date)"
echo "================================================================"
docker rm -f sm-r3-st2-judge >/dev/null 2>&1 || true
docker run --rm --name sm-r3-st2-judge --user "$UID_GID" \
  --gpus '"device=5"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.72 --out-root '${RES_ROOT}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${RES_ROOT}'" \
  > "${LOG_ROOT}/eval_judge_summary.log" 2>&1

echo "[STAGE2] ALL PHASES COMPLETE AT $(date)"
