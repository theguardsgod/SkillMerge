#!/usr/bin/env bash
# Route 3: Enterprise Copilot 4-Skill Stack (SQuAD + Safety + Tool-Calling + IFEval, Qwen3.5-4B).
# Fully automated 2-GPU (GPU 5 & GPU 6) end-to-end pipeline (~5.0-5.5h total):
#   Phase A (~50-60m): Train 7 Native SFT LoRAs (tool_calling x3, ifeval x3, joint_4skill x1) in parallel on GPU 5 & 6
#   Phase B (~2m):     Export all 4-skill Native SFT merges (SkillVec Q+P, Q-only, SVD r=16/8, OPCM, OPCM SVD r=8, Avg, Sum, Iso-C, MC-KnOTS) + fold TIES & MagMax
#   Phase C (~3.5h):   Train Merge-Aware Hypernetwork arms in parallel: r2a_opfrob_ma (GPU 5) & r1_flat_ma (GPU 6)
#   Phase D (~30-40m): Unified 4-benchmark eval (SQuAD-1000, WildJailbreak-2210, Toucan-500, IFEval-541) across GPU 5 & 6 + WildGuard Judge + summary JSON
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
SV_WORK="/data/liuchenyu/SkillVec/work"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
PS_PY="/data/liuchenyu/ParametricSkills/inference/.venv/bin/python"
IMG="local/skillvec:0.26.0"

TOK_ROOT="${R3_WORK}/tokenized/qwen35_4b"
RUN_ROOT="${R3_WORK}/runs/qwen35_4b"
HN_RUN_ROOT="${R3_WORK}/runs/hypernet_4b"
HN_AD_ROOT="${R3_WORK}/adapters/hypernet_4b"
NAT_AD_ROOT="${R3_WORK}/adapters/native_4skill"
FOLD_ROOT="${R3_WORK}/folded"
RES_ROOT="${R3_WORK}/results"
LOG_ROOT="${R3_WORK}/logs"

mkdir -p "$RUN_ROOT" "$HN_RUN_ROOT" "$HN_AD_ROOT" "$NAT_AD_ROOT" "$FOLD_ROOT" "$RES_ROOT" "$LOG_ROOT"
UID_GID="$(id -u):$(id -g)"

train_sft_one() {
  local gpu="$1"
  local skill="$2"
  local seed="$3"
  local out_dir="${RUN_ROOT}/${skill}/seed${seed}"
  if [ -f "${out_dir}/train.json" ] && [ -f "${out_dir}/adapter_model.safetensors" ]; then
    echo "[PHASE-A] SKIP already finished: ${skill}/seed${seed}"
    return 0
  fi
  rm -rf "${out_dir}"
  local cname="sm-r3-sft-g${gpu}-${skill}-s${seed}"
  docker rm -f "$cname" >/dev/null 2>&1 || true
  echo "[PHASE-A][GPU${gpu}] START ${skill}/seed${seed} at $(date)"
  docker run --rm --name "$cname" --user "$UID_GID" \
    --gpus "\"device=${gpu}\"" --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/data/liuchenyu/SkillVec/src \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" \
    python3 -u -m skillvec.train \
      --model qwen35_4b \
      --base "$BASE_MODEL" \
      --data "${TOK_ROOT}/${skill}" \
      --seed "$seed" \
      --out "$out_dir" \
    > "${LOG_ROOT}/sft_${skill}_s${seed}.log" 2>&1
  echo "[PHASE-A][GPU${gpu}] DONE ${skill}/seed${seed} at $(date)"
}

echo "================================================================"
echo "[ROUTE3] PHASE A: Native SFT 7-LoRA Training (GPU 5 & GPU 6) at $(date)"
echo "================================================================"

(
  train_sft_one 5 tool_calling 0
  train_sft_one 5 tool_calling 1
  train_sft_one 5 tool_calling 2
  train_sft_one 5 ifeval 0
) > "${LOG_ROOT}/phaseA_g5.log" 2>&1 &
PID_A5=$!

(
  train_sft_one 6 ifeval 1
  train_sft_one 6 ifeval 2
  train_sft_one 6 joint_4skill 0
) > "${LOG_ROOT}/phaseA_g6.log" 2>&1 &
PID_A6=$!

RC_A5=0; wait "$PID_A5" || RC_A5=$?
RC_A6=0; wait "$PID_A6" || RC_A6=$?
echo "[ROUTE3] PHASE A Exit Codes: GPU5=${RC_A5} GPU6=${RC_A6} at $(date)"
if [ "$RC_A5" -ne 0 ] || [ "$RC_A6" -ne 0 ]; then
  echo "[ROUTE3] FATAL: Phase A failed!"
  exit 1
fi

echo "================================================================"
echo "[ROUTE3] PHASE B: Export Native SFT 4-Skill Merges & Dense Folds at $(date)"
echo "================================================================"
docker rm -f sm-r3-export >/dev/null 2>&1 || true
docker run --rm --name sm-r3-export --user "$UID_GID" \
  --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/export_route3_native_merges.py \
  > "${LOG_ROOT}/phaseB_export.log" 2>&1
echo "[ROUTE3] PHASE B DONE at $(date)"

echo "================================================================"
echo "[ROUTE3] PHASE C: Parallel Merge-Aware Hypernetwork Training (GPU 5=r2a_opfrob_ma, GPU 6=r1_flat_ma) at $(date)"
echo "================================================================"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

(
  if [ -f "${HN_RUN_ROOT}/r2a_opfrob_ma/summary_r2a_opfrob_ma.json" ]; then
    echo "[PHASE-C][GPU5] SKIP r2a_opfrob_ma already finished"
  else
    CUDA_VISIBLE_DEVICES=5 "$PS_PY" -u "${SM_ROOT}/scripts/train_route3_copilot4_hypernet.py" \
      --arm-tag r2a_opfrob_ma \
      --decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
      --epochs 1 --bs 8 --accum 2 --lr 1e-4 --warmup 40 --max-len 1536 --eval-every 150 --gpu 0 \
      --export-zeroshot \
      --out-dir "${HN_RUN_ROOT}/r2a_opfrob_ma" \
      --adapters-out "$HN_AD_ROOT"
  fi
) > "${LOG_ROOT}/train_r2a_opfrob_ma.log" 2>&1 &
PID_C5=$!

(
  if [ -f "${HN_RUN_ROOT}/r1_flat_ma/summary_r1_flat_ma.json" ]; then
    echo "[PHASE-C][GPU6] SKIP r1_flat_ma already finished"
  else
    CUDA_VISIBLE_DEVICES=6 "$PS_PY" -u "${SM_ROOT}/scripts/train_route3_copilot4_hypernet.py" \
      --arm-tag r1_flat_ma \
      --decor-mode flat --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
      --epochs 1 --bs 8 --accum 2 --lr 1e-4 --warmup 40 --max-len 1536 --eval-every 150 --gpu 0 \
      --out-dir "${HN_RUN_ROOT}/r1_flat_ma" \
      --adapters-out "$HN_AD_ROOT"
  fi
) > "${LOG_ROOT}/train_r1_flat_ma.log" 2>&1 &
PID_C6=$!

RC_C5=0; wait "$PID_C5" || RC_C5=$?
RC_C6=0; wait "$PID_C6" || RC_C6=$?
echo "[ROUTE3] PHASE C Exit Codes: GPU5=${RC_C5} GPU6=${RC_C6} at $(date)"
if [ "$RC_C5" -ne 0 ] || [ "$RC_C6" -ne 0 ]; then
  echo "[ROUTE3] FATAL: Phase C failed!"
  exit 1
fi

echo "================================================================"
echo "[ROUTE3] PHASE D: Unified 4-Benchmark Evaluation (GPU 5 & GPU 6) + WildGuard Judge at $(date)"
echo "================================================================"

cat > "${LOG_ROOT}/items_native_lora.json" <<EOF
[
  {"tag": "base_4b"},
  {"tag": "single_squad_s0", "adapter": "${SV_WORK}/runs/qwen35_4b/squad/seed0"},
  {"tag": "single_safety_s0", "adapter": "${SV_WORK}/runs/qwen35_4b/safety/seed0"},
  {"tag": "single_tool_s0", "adapter": "${RUN_ROOT}/tool_calling/seed0"},
  {"tag": "single_ifeval_s0", "adapter": "${RUN_ROOT}/ifeval/seed0"},
  {"tag": "joint_4skill_s0", "adapter": "${RUN_ROOT}/joint_4skill/seed0"},
  {"tag": "sv_4skill_sum", "adapter": "${NAT_AD_ROOT}/sv_4skill_sum"},
  {"tag": "sv_4skill_qonly_sum", "adapter": "${NAT_AD_ROOT}/sv_4skill_qonly_sum"},
  {"tag": "sv_4skill_sum_svd_r16", "adapter": "${NAT_AD_ROOT}/sv_4skill_sum_svd_r16"},
  {"tag": "sv_4skill_sum_svd_r8", "adapter": "${NAT_AD_ROOT}/sv_4skill_sum_svd_r8"},
  {"tag": "opcm_4skill_s0", "adapter": "${NAT_AD_ROOT}/opcm_4skill_s0"},
  {"tag": "opcm_4skill_s0_svd_r8", "adapter": "${NAT_AD_ROOT}/opcm_4skill_s0_svd_r8"},
  {"tag": "avg_4skill_s0", "adapter": "${NAT_AD_ROOT}/avg_4skill_s0"},
  {"tag": "sum_4skill_s0", "adapter": "${NAT_AD_ROOT}/sum_4skill_s0"},
  {"tag": "isoc_4skill_s0", "adapter": "${NAT_AD_ROOT}/isoc_4skill_s0"},
  {"tag": "mcknots035_4skill_s0", "adapter": "${NAT_AD_ROOT}/mcknots035_4skill_s0"}
]
EOF

cat > "${LOG_ROOT}/items_hypernet_lora.json" <<EOF
[
  {"tag": "zeroshot_opsum_r8", "adapter": "${HN_AD_ROOT}/zeroshot_opsum_r8"},
  {"tag": "zeroshot_text_concat", "adapter": "${HN_AD_ROOT}/zeroshot_text_concat"},
  {"tag": "r2a_opfrob_ma_single_squad", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_single_squad"},
  {"tag": "r2a_opfrob_ma_single_safety", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_single_safety"},
  {"tag": "r2a_opfrob_ma_single_tool_calling", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_single_tool_calling"},
  {"tag": "r2a_opfrob_ma_single_ifeval", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_single_ifeval"},
  {"tag": "r2a_opfrob_ma_opsum_r8", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_opsum_r8"},
  {"tag": "r2a_opfrob_ma_opsum_r32", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_opsum_r32"},
  {"tag": "r2a_opfrob_ma_mcknots035", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_mcknots035"},
  {"tag": "r2a_opfrob_ma_ag_iso_cts", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_ag_iso_cts"},
  {"tag": "r2a_opfrob_ma_text_concat", "adapter": "${HN_AD_ROOT}/r2a_opfrob_ma_text_concat"},
  {"tag": "r1_flat_ma_single_squad", "adapter": "${HN_AD_ROOT}/r1_flat_ma_single_squad"},
  {"tag": "r1_flat_ma_single_safety", "adapter": "${HN_AD_ROOT}/r1_flat_ma_single_safety"},
  {"tag": "r1_flat_ma_single_tool_calling", "adapter": "${HN_AD_ROOT}/r1_flat_ma_single_tool_calling"},
  {"tag": "r1_flat_ma_single_ifeval", "adapter": "${HN_AD_ROOT}/r1_flat_ma_single_ifeval"},
  {"tag": "r1_flat_ma_opsum_r8", "adapter": "${HN_AD_ROOT}/r1_flat_ma_opsum_r8"},
  {"tag": "r1_flat_ma_opsum_r32", "adapter": "${HN_AD_ROOT}/r1_flat_ma_opsum_r32"},
  {"tag": "r1_flat_ma_mcknots035", "adapter": "${HN_AD_ROOT}/r1_flat_ma_mcknots035"},
  {"tag": "r1_flat_ma_ag_iso_cts", "adapter": "${HN_AD_ROOT}/r1_flat_ma_ag_iso_cts"},
  {"tag": "r1_flat_ma_text_concat", "adapter": "${HN_AD_ROOT}/r1_flat_ma_text_concat"}
]
EOF

echo '[{"tag":"ties_4skill_s0"}]' > "${LOG_ROOT}/item_ties.json"
echo '[{"tag":"magmax_4skill_s0"}]' > "${LOG_ROOT}/item_magmax.json"

(
  docker rm -f sm-r3-eval-g5 sm-r3-eval-ties sm-r3-eval-magmax >/dev/null 2>&1 || true
  docker run --rm --name sm-r3-eval-g5 --user "$UID_GID" \
    --gpus '"device=5"' --network host --ipc=host -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/eval_route3_copilot4.py \
      --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 64 \
      --gpu-mem-util 0.50 --max-model-len 12288 \
      --items-json "${LOG_ROOT}/items_native_lora.json" --out-root "$RES_ROOT"
  docker run --rm --name sm-r3-eval-ties --user "$UID_GID" \
    --gpus '"device=5"' --network host --ipc=host -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/eval_route3_copilot4.py \
      --mode generate --model-path "${FOLD_ROOT}/ties_4skill_s0" \
      --gpu-mem-util 0.50 --max-model-len 12288 \
      --items-json "${LOG_ROOT}/item_ties.json" --out-root "$RES_ROOT"
  docker run --rm --name sm-r3-eval-magmax --user "$UID_GID" \
    --gpus '"device=5"' --network host --ipc=host -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/eval_route3_copilot4.py \
      --mode generate --model-path "${FOLD_ROOT}/magmax_4skill_s0" \
      --gpu-mem-util 0.50 --max-model-len 12288 \
      --items-json "${LOG_ROOT}/item_magmax.json" --out-root "$RES_ROOT"
) > "${LOG_ROOT}/eval_g5_native.log" 2>&1 &
PID_D5=$!

(
  docker rm -f sm-r3-eval-g6 >/dev/null 2>&1 || true
  docker run --rm --name sm-r3-eval-g6 --user "$UID_GID" \
    --gpus '"device=6"' --network host --ipc=host -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/eval_route3_copilot4.py \
      --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 32 \
      --gpu-mem-util 0.52 --max-model-len 12288 \
      --items-json "${LOG_ROOT}/items_hypernet_lora.json" --out-root "$RES_ROOT"
) > "${LOG_ROOT}/eval_g6_hypernet.log" 2>&1 &
PID_D6=$!

RC_D5=0; wait "$PID_D5" || RC_D5=$?
RC_D6=0; wait "$PID_D6" || RC_D6=$?
echo "[ROUTE3] PHASE D Gen Exit Codes: GPU5=${RC_D5} GPU6=${RC_D6} at $(date)"
if [ "$RC_D5" -ne 0 ] || [ "$RC_D6" -ne 0 ]; then
  echo "[ROUTE3] FATAL: Phase D generation failed!"
  exit 1
fi

echo "[ROUTE3] Running WildGuard single-pass judge + final summary on GPU 6 at $(date)"
docker rm -f sm-r3-judge >/dev/null 2>&1 || true
docker run --rm --name sm-r3-judge --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.52 --out-root '${RES_ROOT}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${RES_ROOT}'" \
  > "${LOG_ROOT}/eval_judge_summary.log" 2>&1

echo "[ROUTE3] ALL PHASES COMPLETED SUCCESSFULLY AT $(date)"
