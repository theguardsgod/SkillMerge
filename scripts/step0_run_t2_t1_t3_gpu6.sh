#!/usr/bin/env bash
# Route 3 Step 0 Zero-Training Pipeline on GPU 6: T2 (Spectra) -> T1 (41 Subsets Eval + Judge) -> T3 (Pre-Registered Analysis).
# Strict compliance: NO training (T5 gated), NO edits to old scripts/results/adapters, all outputs under step0_diag/.
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
STEP0="${R3_WORK}/step0_diag"
LOG_DIR="${STEP0}/logs"
RES_DIR="${STEP0}/results"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"

mkdir -p "$LOG_DIR" "$RES_DIR"

check_gpu6() {
  local f6
  f6=$(nvidia-smi -i 6 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  echo "[STEP0-G6] $(date '+%Y-%m-%d %H:%M:%S %Z') GPU6_FREE=${f6}MiB"
  if [ "$f6" -lt 45000 ]; then
    echo "[STEP0-G6] ERROR: GPU6 free VRAM ${f6}MiB < 45000MiB; aborting to avoid collision!"
    exit 1
  fi
}

echo "================================================================"
echo "[STEP0-G6] PHASE T2: Generalized Eigenspectra (Fast Exact) at $(date)"
echo "================================================================"
if [ -f "${STEP0}/t2_spectra.json" ] && [ -f "${STEP0}/t2_null.json" ]; then
  echo "[STEP0-G6] SKIP T2 (t2_spectra.json & t2_null.json already exist)"
else
  check_gpu6
  docker rm -f sm-step0-t2 >/dev/null 2>&1 || true
  docker run --rm --name sm-step0-t2 --user "$UID_GID" \
    --gpus '"device=6"' --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
    python3 -u scripts/step0_spectra.py --n-train 256 --n-val 64 --max-len 1024 --batch-size 4 --down-chunk-layers 16 \
    > "${LOG_DIR}/t2_spectra.log" 2>&1
fi
echo "[STEP0-G6] PHASE T2 DONE at $(date)"

echo "================================================================"
echo "[STEP0-G6] PHASE T1-GEN: 41 Subset Merges x 4 Benchmarks (max_lora_rank=64) at $(date)"
echo "================================================================"
check_gpu6
docker rm -f sm-step0-t1-gen >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t1-gen --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate --model-path "$BASE_MODEL" --enable-lora --max-lora-rank 64 \
    --gpu-mem-util 0.52 --max-model-len 12288 \
    --items-json "${STEP0}/t1_items.json" --out-root "$RES_DIR" \
  > "${LOG_DIR}/t1_generate.log" 2>&1
echo "[STEP0-G6] PHASE T1-GEN DONE at $(date)"

echo "================================================================"
echo "[STEP0-G6] PHASE T1-JUDGE: WildGuard Judge + Summarize at $(date)"
echo "================================================================"
check_gpu6
docker rm -f sm-step0-t1-judge >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t1-judge --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.52 --out-root '${RES_DIR}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${RES_DIR}'" \
  > "${LOG_DIR}/t1_judge.log" 2>&1
echo "[STEP0-G6] PHASE T1-JUDGE DONE at $(date)"

echo "================================================================"
echo "[STEP0-G6] PHASE T3: Pre-Registered Statistical Analysis (CPU) at $(date)"
echo "================================================================"
docker rm -f sm-step0-t3 >/dev/null 2>&1 || true
docker run --rm --name sm-step0-t3 --user "$UID_GID" \
  --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge "$IMG" \
  python3 -u scripts/step0_analyze_t3.py \
  > "${LOG_DIR}/t3_analysis.log" 2>&1
echo "[STEP0-G6] ALL PHASES (T2 + T1 + T3) COMPLETE AT $(date)"
