#!/usr/bin/env bash
# Route 3 Step 0 (T5: w_merge=0 Hypernetwork Control) — End-to-End Automated Pipeline on GPU 5.
# Strictly isolated under ${R3_WORK}/step0_diag/t5_wmerge0/; ZERO edits to old scripts/results/adapters.
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
T5_DIR="${R3_WORK}/step0_diag/t5_wmerge0"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
PS_PY="/data/liuchenyu/ParametricSkills/inference/.venv/bin/python"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"

mkdir -p "${T5_DIR}/run" "${T5_DIR}/adapters" "${T5_DIR}/subset_adapters" "${T5_DIR}/results" "${T5_DIR}/logs"

log_gpu() {
  echo "[STEP0-T5] $(date '+%Y-%m-%d %H:%M:%S %Z') GPU5_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5 | tr -d ' ')MiB"
}

echo "================================================================"
echo "[STEP0-T5] PHASE 0: Exact Config Diff Check vs r2a_opfrob_ma at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step0-t5-cfg >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t5-cfg --user "$UID_GID" \
  --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step0_t5_export_and_analyze.py verify-config \
  > "${T5_DIR}/logs/t5_verify_config.log" 2>&1
cat "${T5_DIR}/logs/t5_verify_config.log"

echo "================================================================"
echo "[STEP0-T5] PHASE 1: Train w_merge=0 Hypernetwork (GPU 5, exact r2a params except merge-aware-weight=0) at $(date)"
echo "================================================================"
log_gpu
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f "${T5_DIR}/run/summary_t5_opfrob_wmerge0.json" ]; then
  echo "[STEP0-T5] SKIP training (already finished)"
else
  CUDA_VISIBLE_DEVICES=5 "$PS_PY" -u "${SM_ROOT}/scripts/train_route3_copilot4_hypernet.py" \
    --arm-tag t5_opfrob_wmerge0 \
    --decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.0 \
    --epochs 1 --bs 8 --accum 2 --lr 1e-4 --warmup 40 --max-len 1536 --eval-every 150 --gpu 0 \
    --out-dir "${T5_DIR}/run" \
    --adapters-out "${T5_DIR}/adapters" \
    > "${T5_DIR}/logs/t5_train_stdout.log" 2>&1
fi
echo "[STEP0-T5] PHASE 1 DONE at $(date)"

echo "================================================================"
echo "[STEP0-T5] PHASE 2: Export 4 Singles + 22 Exact Zero-Truncation Subsets at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step0-t5-export >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t5-export --user "$UID_GID" \
  --gpus '"device=5"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step0_t5_export_and_analyze.py export \
  > "${T5_DIR}/logs/t5_export.log" 2>&1
cat "${T5_DIR}/logs/t5_export.log"
echo "[STEP0-T5] PHASE 2 DONE at $(date)"

echo "================================================================"
echo "[STEP0-T5] PHASE 3: Evaluate 26 T5 Adapters x 4 Benchmarks (GPU 5, max_lora_rank=32) at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step0-t5-gen >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t5-gen --user "$UID_GID" \
  --gpus '"device=5"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate \
    --model-path "$BASE_MODEL" \
    --enable-lora \
    --max-lora-rank 32 \
    --gpu-mem-util 0.55 \
    --max-model-len 12288 \
    --items-json "${T5_DIR}/t5_eval_items.json" \
    --out-root "${T5_DIR}/results" \
  > "${T5_DIR}/logs/t5_generate.log" 2>&1
echo "[STEP0-T5] PHASE 3 DONE at $(date)"

echo "================================================================"
echo "[STEP0-T5] PHASE 4: WildGuard Judge + Summarize (GPU 5) at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step0-t5-judge >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t5-judge --user "$UID_GID" \
  --gpus '"device=5"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.55 --out-root '${T5_DIR}/results' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${T5_DIR}/results'" \
  > "${T5_DIR}/logs/t5_judge.log" 2>&1
echo "[STEP0-T5] PHASE 4 DONE at $(date)"

echo "================================================================"
echo "[STEP0-T5] PHASE 5: T5 G / D / M & Clone Verdict Analysis (CPU) at $(date)"
echo "================================================================"
docker rm -f sm-step0-t5-analyze >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t5-analyze --user "$UID_GID" \
  --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step0_t5_export_and_analyze.py analyze \
  > "${T5_DIR}/logs/t5_analyze.log" 2>&1
cat "${T5_DIR}/logs/t5_analyze.log"
echo "[STEP0-T5] ALL T5 PHASES COMPLETE AT $(date)"
