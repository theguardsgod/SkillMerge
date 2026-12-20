#!/usr/bin/env bash
# Route 4: Cross-Hypernetwork Architecture & Cross-LLM Family Generalization
# (`SakanaAI/doc-to-lora` qwen_4b_d2l Perceiver HyperLoRA vs Native SFT / SkillVec on `Qwen/Qwen3-4B-Instruct-2507`)
# Exact Stage-1 / Route-2 SQuAD-1000 + WildJailbreak-2210 / WildGuard benchmark.
#
# Smart GPU 5 / GPU 6 auto-scheduler (with 30s debounce, zero co-tenant collision):
#   - Before each GPU job, picks GPU 5 or GPU 6 that has `free >= min_mib`, `util <= 25%`,
#     and no conflicting `train_route3` / `sm-r3-st3-*` / `train_glide` process on that GPU.
#   - Automatically computes safe vLLM `--gpu-mem-util` from actual free VRAM.
#
#   Phase 1: Zero-Training D2L Geometry X-Ray (2-skill + 4-skill) + Export 8 Zero-Shot Adapters [DONE]
#   Phase 2: Train 3 Controlled D2L Arms (d2l_ce_only, d2l_r1_flat_ma, d2l_r2a_opfrob_ma) + Export 27 Adapters
#   Phase 3: Same-Backbone Qwen3-4B-Instruct-2507 Baselines (Tokenize + P + 7 All-Linear LoRAs + 1 down_proj Joint + Merges)
#   Phase 4: Unified vLLM Generation + WildGuard Judge + Summary JSON across ALL 51 models
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R4_WORK="${SM_ROOT}/work/route4_d2l"
LOG_DIR="${R4_WORK}/logs"
RUN_DIR="${R4_WORK}/runs/d2l_qwen3_4b"
AD_D2L="${R4_WORK}/adapters/d2l_qwen3_4b"
AD_NAT="${R4_WORK}/adapters/native_qwen3_4b"
RUN_NAT="${R4_WORK}/runs/qwen3_4b_inst"
FOLD_NAT="${R4_WORK}/folded"
RES_DIR="${R4_WORK}/results"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"
PYPATH="/data/liuchenyu/doc-to-lora/src:/data/liuchenyu/SkillMerge/work/route4_d2l/pydeps:/data/liuchenyu/SkillMerge/scripts:/data/liuchenyu/ParametricSkills/inference/src:/data/liuchenyu/ParametricSkills/inference/skilleval:/data/liuchenyu/SkillVec/src"

mkdir -p "$LOG_DIR" "$RUN_DIR" "$AD_D2L" "$AD_NAT" "$RES_DIR"

SELECTED_GPU=""
SELECTED_FREE=0

check_one_gpu() {
  local g="$1"
  local min_mib="$2"
  local f u busy_docker=0
  f="$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  u="$(nvidia-smi -i "$g" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
  if [ "$g" -eq 5 ]; then
    docker ps --format '{{.Names}}' 2>/dev/null | grep -qE '^sm-r3-st3-(judge|eval-g5)' && busy_docker=1 || true
  else
    docker ps --format '{{.Names}}' 2>/dev/null | grep -qE '^sm-r3-st3-(eval-g6|arm1)' && busy_docker=1 || true
  fi
  # Check per-GPU compute PIDs (so a Route 3 job on GPU 5 never blocks idle GPU 6)
  for pid in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
    if ps -p "$pid" -o args= 2>/dev/null | grep -qE 'train_route3_copilot4_hypernet|train_glide_master01'; then
      busy_docker=1
    fi
  done
  if [ "$busy_docker" -eq 0 ] && [ "$f" -ge "$min_mib" ] && [ "$u" -le 25 ]; then
    SELECTED_GPU="$g"
    SELECTED_FREE="$f"
    return 0
  fi
  return 1
}

acquire_gpu() {
  local tag="$1"
  local min_mib="${2:-45000}"
  while true; do
    for g in 5 6; do
      if check_one_gpu "$g" "$min_mib"; then
        echo "[ROUTE4] Candidate GPU ${g} for ${tag} (free=${SELECTED_FREE}MiB); debouncing 25s..."
        sleep 25
        if check_one_gpu "$g" "$min_mib"; then
          echo "[ROUTE4] ACQUIRED GPU ${SELECTED_GPU} for ${tag} at $(date) (free=${SELECTED_FREE}MiB)"
          return 0
        fi
      fi
    done
    local f5 u5 f6 u6
    f5="$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    u5="$(nvidia-smi -i 5 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
    f6="$(nvidia-smi -i 6 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    u6="$(nvidia-smi -i 6 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
    echo "[ROUTE4] Waiting for GPU 5/6 (${tag}) at $(date): GPU5=${f5}MiB/${u5}% GPU6=${f6}MiB/${u6}%"
    sleep 45
  done
}

safe_vllm_util() {
  python3 -c "print(min(0.55, max(0.32, round((${SELECTED_FREE} - 8500) / 81920.0, 2))))"
}

run_in_docker_gpu() {
  local gpu="$1"
  local name="$2"
  shift 2
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run --rm --name "$name" --user "$UID_GID" \
    --gpus "\"device=${gpu}\"" --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -e TOKENIZERS_PARALLELISM=false \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH="$PYPATH" \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" "$@"
}

echo "================================================================"
echo "[ROUTE4] PHASE 1: D2L Zero-Training Geometry X-Ray at $(date)"
echo "================================================================"
if [ ! -f "${RES_DIR}/step1_d2l_geometry_xray.json" ]; then
  acquire_gpu "step1_xray" 30000
  run_in_docker_gpu "$SELECTED_GPU" sm-r4-xray python3 -u scripts/run_route4_d2l_step1_xray.py \
    > "${LOG_DIR}/phase1_xray.log" 2>&1
  echo "[ROUTE4] PHASE 1 DONE at $(date)"
else
  echo "[ROUTE4] SKIP PHASE 1 (already done)"
fi

echo "================================================================"
echo "[ROUTE4] PHASE 3.1 (CPU): Tokenize Qwen3-4B-Instruct-2507 SQuAD+Safety at $(date)"
echo "================================================================"
if [ ! -f "${R4_WORK}/tokenized/qwen3_4b_inst/joint/manifest.json" ]; then
  docker rm -f sm-r4-tok >/dev/null 2>&1 || true
  docker run --rm --name sm-r4-tok --user "$UID_GID" --network host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e PYTHONPATH="$PYPATH" \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/prep_and_train_qwen3_4b_baselines.py --step tokenize \
    > "${LOG_DIR}/phase3_tokenize.log" 2>&1
fi
echo "[ROUTE4] Tokenization READY at $(date)"

echo "================================================================"
echo "[ROUTE4] PHASE 2: Train 3 D2L Hypernetwork Arms at $(date)"
echo "================================================================"
train_d2l_arm() {
  local arm="$1"
  local dmode="$2"
  local dw="$3"
  local maw="$4"
  if [ -f "${RUN_DIR}/${arm}/summary_${arm}.json" ]; then
    echo "[ROUTE4] SKIP D2L arm ${arm} (already done)"
    return 0
  fi
  acquire_gpu "d2l_${arm}" 42000
  echo "[ROUTE4] Training ${arm} (decor=${dmode}, dw=${dw}, ma=${maw}) on GPU ${SELECTED_GPU} at $(date)"
  run_in_docker_gpu "$SELECTED_GPU" "sm-r4-${arm}" python3 -u scripts/train_route4_d2l_hypernet.py \
    --arm-tag "$arm" \
    --decor-mode "$dmode" --decor-weight "$dw" --decor-margin 0.05 --merge-aware-weight "$maw" \
    --merge-rank 8 --epochs 2 --bs 8 --accum 2 --lr 5e-5 --warmup 40 --max-len 1024 --eval-every 150 \
    --gpu 0 --seed 42 \
    --out-dir "${RUN_DIR}/${arm}" \
    --adapters-out "$AD_D2L" \
    > "${LOG_DIR}/train_${arm}.log" 2>&1
  echo "[ROUTE4] DONE D2L arm ${arm} at $(date)"
}

train_d2l_arm "d2l_ce_only" "none" "0.0" "0.0"
train_d2l_arm "d2l_r1_flat_ma" "flat" "1.5" "0.5"
train_d2l_arm "d2l_r2a_opfrob_ma" "op_frob" "1.5" "0.5"

echo "================================================================"
echo "[ROUTE4] PHASE 3: Qwen3-4B-Instruct-2507 Native SFT & SkillVec at $(date)"
echo "================================================================"
if [ ! -f "${R4_WORK}/common_inputs/qwen3_4b_inst/common_inputs.safetensors" ]; then
  acquire_gpu "qwen3_plain_and_P" 42000
  UTIL="$(safe_vllm_util)"
  run_in_docker_gpu "$SELECTED_GPU" sm-r4-plain python3 -u scripts/prep_and_train_qwen3_4b_baselines.py --step plain --gpu-mem-util "$UTIL" \
    > "${LOG_DIR}/phase3_plain.log" 2>&1
  run_in_docker_gpu "$SELECTED_GPU" sm-r4-p python3 -u scripts/prep_and_train_qwen3_4b_baselines.py --step common-inputs \
    > "${LOG_DIR}/phase3_common_inputs.log" 2>&1
fi

for spec in "squad:0" "squad:1" "squad:2" "safety:0" "safety:1" "safety:2" "joint:0"; do
  sk="${spec%%:*}"
  sd="${spec##*:}"
  if [ ! -f "${RUN_NAT}/${sk}/seed${sd}/adapter_model.safetensors" ]; then
    acquire_gpu "sft_${sk}_s${sd}" 40000
    echo "[ROUTE4] Training Native SFT ${sk}/seed${sd} on GPU ${SELECTED_GPU} at $(date)"
    run_in_docker_gpu "$SELECTED_GPU" "sm-r4-sft-${sk}-s${sd}" python3 -u scripts/prep_and_train_qwen3_4b_baselines.py \
      --step train --skill "$sk" --seed "$sd" \
      > "${LOG_DIR}/train_sft_${sk}_s${sd}.log" 2>&1
  fi
done

if [ ! -f "${RUN_NAT}/joint_downproj/seed0/adapter_model.safetensors" ]; then
  acquire_gpu "sft_joint_downproj" 40000
  echo "[ROUTE4] Training down_proj-only Joint SFT ceiling on GPU ${SELECTED_GPU} at $(date)"
  run_in_docker_gpu "$SELECTED_GPU" sm-r4-sft-joint-dp python3 -u scripts/prep_and_train_qwen3_4b_baselines.py \
    --step train-joint-downproj --seed 0 \
    > "${LOG_DIR}/train_sft_joint_downproj.log" 2>&1
fi

if [ ! -f "${RES_DIR}/export_qwen3_native_report.json" ]; then
  docker rm -f sm-r4-export-nat >/dev/null 2>&1 || true
  docker run --rm --name sm-r4-export-nat --user "$UID_GID" --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e PYTHONPATH="$PYPATH" \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/prep_and_train_qwen3_4b_baselines.py --step export \
    > "${LOG_DIR}/phase3_export_native.log" 2>&1
fi
echo "[ROUTE4] PHASE 3 DONE at $(date)"

echo "================================================================"
echo "[ROUTE4] PHASE 4: Unified SQuAD-1000 + WildJailbreak-2210 Eval at $(date)"
echo "================================================================"
ITEMS_JSON="${LOG_DIR}/eval_items_route4.json"
cat > "$ITEMS_JSON" <<EOF
[
  {"tag": "base"},
  {"tag": "native_single_squad_s0", "adapter": "${RUN_NAT}/squad/seed0"},
  {"tag": "native_single_safety_s0", "adapter": "${RUN_NAT}/safety/seed0"},
  {"tag": "native_joint_all_s0", "adapter": "${RUN_NAT}/joint/seed0"},
  {"tag": "native_joint_downproj_s0", "adapter": "${RUN_NAT}/joint_downproj/seed0"},
  {"tag": "native_skillvec_sum_r32", "adapter": "${AD_NAT}/sv_qwen3_sum"},
  {"tag": "native_skillvec_svd_r16", "adapter": "${AD_NAT}/sv_qwen3_sum_svd_r16"},
  {"tag": "native_skillvec_svd_r8", "adapter": "${AD_NAT}/sv_qwen3_sum_svd_r8"},
  {"tag": "native_skillvec_qonly", "adapter": "${AD_NAT}/sv_qwen3_qonly_sum"},
  {"tag": "native_sum_s0", "adapter": "${AD_NAT}/sum_s0"},
  {"tag": "native_avg_s0", "adapter": "${AD_NAT}/avg_s0"},
  {"tag": "native_opcm_s0", "adapter": "${AD_NAT}/opcm_s0"},
  {"tag": "native_isoc_s0", "adapter": "${AD_NAT}/isoc_s0"},
  {"tag": "native_mcknots035_s0", "adapter": "${AD_NAT}/mcknots035_s0"},
  {"tag": "native_ties_s0", "dense_model": "${FOLD_NAT}/ties_s0"},
  {"tag": "native_magmax_s0", "dense_model": "${FOLD_NAT}/magmax_s0"},
  {"tag": "d2l_zs_single_squad", "adapter": "${AD_D2L}/d2l_zs_single_squad"},
  {"tag": "d2l_zs_single_safety", "adapter": "${AD_D2L}/d2l_zs_single_safety"},
  {"tag": "d2l_zs_native_concat_r24", "adapter": "${AD_D2L}/d2l_zs_native_concat_r24"},
  {"tag": "d2l_zs_opmean_r24", "adapter": "${AD_D2L}/d2l_zs_opmean_r24"},
  {"tag": "d2l_zs_opsum_r16", "adapter": "${AD_D2L}/d2l_zs_opsum_r16"},
  {"tag": "d2l_zs_opsum_r8", "adapter": "${AD_D2L}/d2l_zs_opsum_r8"},
  {"tag": "d2l_zs_mcknots035_r8", "adapter": "${AD_D2L}/d2l_zs_mcknots035_r8"},
  {"tag": "d2l_zs_text_concat", "adapter": "${AD_D2L}/d2l_zs_text_concat"},
  {"tag": "d2l_ce_only_single_squad", "adapter": "${AD_D2L}/d2l_ce_only_single_squad"},
  {"tag": "d2l_ce_only_single_safety", "adapter": "${AD_D2L}/d2l_ce_only_single_safety"},
  {"tag": "d2l_ce_only_native_concat_r24", "adapter": "${AD_D2L}/d2l_ce_only_native_concat_r24"},
  {"tag": "d2l_ce_only_opmean_r24", "adapter": "${AD_D2L}/d2l_ce_only_opmean_r24"},
  {"tag": "d2l_ce_only_opsum_r16", "adapter": "${AD_D2L}/d2l_ce_only_opsum_r16"},
  {"tag": "d2l_ce_only_opsum_r8", "adapter": "${AD_D2L}/d2l_ce_only_opsum_r8"},
  {"tag": "d2l_ce_only_mcknots035_r8", "adapter": "${AD_D2L}/d2l_ce_only_mcknots035_r8"},
  {"tag": "d2l_ce_only_ag_iso_cts_r8", "adapter": "${AD_D2L}/d2l_ce_only_ag_iso_cts_r8"},
  {"tag": "d2l_ce_only_text_concat", "adapter": "${AD_D2L}/d2l_ce_only_text_concat"},
  {"tag": "d2l_r1_flat_ma_single_squad", "adapter": "${AD_D2L}/d2l_r1_flat_ma_single_squad"},
  {"tag": "d2l_r1_flat_ma_single_safety", "adapter": "${AD_D2L}/d2l_r1_flat_ma_single_safety"},
  {"tag": "d2l_r1_flat_ma_native_concat_r24", "adapter": "${AD_D2L}/d2l_r1_flat_ma_native_concat_r24"},
  {"tag": "d2l_r1_flat_ma_opmean_r24", "adapter": "${AD_D2L}/d2l_r1_flat_ma_opmean_r24"},
  {"tag": "d2l_r1_flat_ma_opsum_r16", "adapter": "${AD_D2L}/d2l_r1_flat_ma_opsum_r16"},
  {"tag": "d2l_r1_flat_ma_opsum_r8", "adapter": "${AD_D2L}/d2l_r1_flat_ma_opsum_r8"},
  {"tag": "d2l_r1_flat_ma_mcknots035_r8", "adapter": "${AD_D2L}/d2l_r1_flat_ma_mcknots035_r8"},
  {"tag": "d2l_r1_flat_ma_ag_iso_cts_r8", "adapter": "${AD_D2L}/d2l_r1_flat_ma_ag_iso_cts_r8"},
  {"tag": "d2l_r1_flat_ma_text_concat", "adapter": "${AD_D2L}/d2l_r1_flat_ma_text_concat"},
  {"tag": "d2l_r2a_opfrob_ma_single_squad", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_single_squad"},
  {"tag": "d2l_r2a_opfrob_ma_single_safety", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_single_safety"},
  {"tag": "d2l_r2a_opfrob_ma_native_concat_r24", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_native_concat_r24"},
  {"tag": "d2l_r2a_opfrob_ma_opmean_r24", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_opmean_r24"},
  {"tag": "d2l_r2a_opfrob_ma_opsum_r16", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_opsum_r16"},
  {"tag": "d2l_r2a_opfrob_ma_opsum_r8", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_opsum_r8"},
  {"tag": "d2l_r2a_opfrob_ma_mcknots035_r8", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_mcknots035_r8"},
  {"tag": "d2l_r2a_opfrob_ma_ag_iso_cts_r8", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_ag_iso_cts_r8"},
  {"tag": "d2l_r2a_opfrob_ma_text_concat", "adapter": "${AD_D2L}/d2l_r2a_opfrob_ma_text_concat"}
]
EOF

acquire_gpu "eval_generate" 42000
UTIL="$(safe_vllm_util)"
run_in_docker_gpu "$SELECTED_GPU" sm-r4-eval-gen python3 -u scripts/eval_route4_d2l_squad_safety.py \
  --mode generate --items-json "$ITEMS_JSON" --gpu-mem-util "$UTIL" \
  > "${LOG_DIR}/phase4_eval_gen.log" 2>&1

acquire_gpu "eval_judge" 42000
UTIL="$(safe_vllm_util)"
run_in_docker_gpu "$SELECTED_GPU" sm-r4-eval-judge python3 -u scripts/eval_route4_d2l_squad_safety.py \
  --mode judge --gpu-mem-util "$UTIL" \
  > "${LOG_DIR}/phase4_eval_judge.log" 2>&1

echo "[ROUTE4] ALL PHASES COMPLETE AT $(date)"
