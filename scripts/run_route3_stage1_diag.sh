#!/usr/bin/env bash
# Route 3 Stage 1: Geometry X-Ray + Data-Conditioned Activation Interference E_ij
# + 9 Zero-Training Diagnostic Adapters (A1-A7 + sv_4skill_sum_svd_r32) Eval + WildGuard Judge.
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
IMG="local/skillvec:0.26.0"

ST1_AD="${R3_WORK}/adapters/stage1_diag"
RES_ROOT="${R3_WORK}/results"
LOG_ROOT="${R3_WORK}/logs/stage1_diag"
mkdir -p "$ST1_AD" "$RES_ROOT" "$LOG_ROOT"
UID_GID="$(id -u):$(id -g)"

echo "================================================================"
echo "[STAGE1] STEP 1: Geometry X-Ray & Export 9 Zero-Training Adapters at $(date)"
echo "================================================================"
docker rm -f sm-r3-st1-export >/dev/null 2>&1 || true
docker run --rm --name sm-r3-st1-export --user "$UID_GID" \
  --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e OMP_NUM_THREADS=16 -e MKL_NUM_THREADS=16 \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  python3 -u scripts/export_route3_stage1_diag.py \
  | tee "${LOG_ROOT}/step1_export_xray.log"

echo "================================================================"
echo "[STAGE1] STEP 2: Data-Conditioned Activation Interference E_ij (GPU 5) at $(date)"
echo "================================================================"
docker rm -f sm-r3-st1-eij >/dev/null 2>&1 || true
docker run --rm --name sm-r3-st1-eij --user "$UID_GID" \
  --gpus '"device=5"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  python3 -u scripts/measure_route3_activation_interference.py \
  | tee "${LOG_ROOT}/step2_activation_eij.log"

echo "================================================================"
echo "[STAGE1] STEP 3: Parallel 4-Benchmark vLLM Eval (GPU 5=5 models, GPU 6=4 models) at $(date)"
echo "================================================================"
cat > "${LOG_ROOT}/items_st1_g5.json" <<EOF
[
  {"tag": "sv_4skill_sum_svd_r32", "adapter": "${ST1_AD}/sv_4skill_sum_svd_r32"},
  {"tag": "r2a_postP_opsum_r8", "adapter": "${ST1_AD}/r2a_postP_opsum_r8"},
  {"tag": "r2a_postP_opsum_r32", "adapter": "${ST1_AD}/r2a_postP_opsum_r32"},
  {"tag": "r2a_postP_mcknots035", "adapter": "${ST1_AD}/r2a_postP_mcknots035"},
  {"tag": "r2a_postP_single_ifeval", "adapter": "${ST1_AD}/r2a_postP_single_ifeval"}
]
EOF

cat > "${LOG_ROOT}/items_st1_g6.json" <<EOF
[
  {"tag": "r2a_scale0375_opsum_r8", "adapter": "${ST1_AD}/r2a_scale0375_opsum_r8"},
  {"tag": "r2a_scale050_opsum_r8", "adapter": "${ST1_AD}/r2a_scale050_opsum_r8"},
  {"tag": "r2a_postP_scale050_opsum_r8", "adapter": "${ST1_AD}/r2a_postP_scale050_opsum_r8"},
  {"tag": "r2a_postP_scale100_opsum_r8", "adapter": "${ST1_AD}/r2a_postP_scale100_opsum_r8"}
]
EOF

(
  docker rm -f sm-r3-st1-eval-g5 >/dev/null 2>&1 || true
  docker run --rm --name sm-r3-st1-eval-g5 --user "$UID_GID" \
    --gpus '"device=5"' --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/eval_route3_copilot4.py \
      --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 32 \
      --gpu-mem-util 0.65 --max-model-len 12288 \
      --items-json "${LOG_ROOT}/items_st1_g5.json" --out-root "$RES_ROOT"
) > "${LOG_ROOT}/step3_eval_g5.log" 2>&1 &
PID_5=$!

(
  docker rm -f sm-r3-st1-eval-g6 >/dev/null 2>&1 || true
  docker run --rm --name sm-r3-st1-eval-g6 --user "$UID_GID" \
    --gpus '"device=6"' --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/eval_route3_copilot4.py \
      --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 8 \
      --gpu-mem-util 0.52 --max-model-len 12288 \
      --items-json "${LOG_ROOT}/items_st1_g6.json" --out-root "$RES_ROOT"
) > "${LOG_ROOT}/step3_eval_g6.log" 2>&1 &
PID_6=$!

RC5=0; wait "$PID_5" || RC5=$?
RC6=0; wait "$PID_6" || RC6=$?
echo "[STAGE1] STEP 3 Exit Codes: GPU5=${RC5} GPU6=${RC6} at $(date)"
if [ "$RC5" -ne 0 ] || [ "$RC6" -ne 0 ]; then
  echo "[STAGE1] FATAL: Step 3 generation failed!"
  exit 1
fi

echo "================================================================"
echo "[STAGE1] STEP 4: WildGuard Judge (9 new models on GPU 5) + Summarize at $(date)"
echo "================================================================"
docker rm -f sm-r3-st1-judge >/dev/null 2>&1 || true
docker run --rm --name sm-r3-st1-judge --user "$UID_GID" \
  --gpus '"device=5"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.72 --out-root '${RES_ROOT}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${RES_ROOT}'" \
  | tee "${LOG_ROOT}/step4_judge.log"

echo "[STAGE1] ALL COMPLETE AT $(date)"
