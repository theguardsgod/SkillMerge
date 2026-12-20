#!/usr/bin/env bash
# Route 3 Step 1: Leak-Free IF Data Cleaning + On-Policy Best-of-N Self-Distillation + SFT Validation on GPU 6.
# Strictly isolated: ZERO modifications to old conversations/tokenized/results/adapters.
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
R3_WORK="${SM_ROOT}/work/route3_4skill"
CLEAN_WORK="${R3_WORK}/clean_if_v2"
TOK_V2="${R3_WORK}/tokenized_v2_clean_if/qwen35_4b/ifeval"
VAL_RUN="${CLEAN_WORK}/sft_validate/ifeval_clean_v2_s0"
VAL_RES="${CLEAN_WORK}/sft_validate/results"
BASE_MODEL="/data/liuchenyu/models/Qwen3.5-4B"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"

mkdir -p "${CLEAN_WORK}/logs" "${VAL_RES}"

log_gpu() {
  echo "[CLEAN-IF] $(date '+%Y-%m-%d %H:%M:%S %Z') GPU6_FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 6 | tr -d ' ')MiB"
}

echo "================================================================"
echo "[CLEAN-IF] PHASE 1: Audit 29,980 tulu3_if Pool (Strict Official Syntax) at $(date)"
echo "================================================================"
log_gpu
if [ -f "${CLEAN_WORK}/clean_pool_all.jsonl" ] && [ -f "${CLEAN_WORK}/pool_audit.json" ]; then
  echo "[CLEAN-IF] SKIP PHASE 1 (clean_pool_all.jsonl already present)"
else
  docker rm -f sm-step1-if-audit >/dev/null 2>&1 || true
  docker run --rm --name sm-step1-if-audit --user "$UID_GID" \
    --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" \
    python3 -u scripts/step1_clean_if_data.py audit-pool \
    > "${CLEAN_WORK}/logs/phase1_audit.log" 2>&1
  head -n 35 "${CLEAN_WORK}/logs/phase1_audit.log"
fi
echo "[CLEAN-IF] PHASE 1 DONE at $(date)"

echo "================================================================"
echo "[CLEAN-IF] PHASE 2: Base Qwen3.5-4B On-Policy Best-of-N (greedy + N=8) on GPU 6 at $(date)"
echo "================================================================"
log_gpu
POOL_N=$(wc -l < "${CLEAN_WORK}/clean_pool_all.jsonl" | tr -d ' ')
VER_N=$( [ -f "${CLEAN_WORK}/verified_rollouts.jsonl" ] && wc -l < "${CLEAN_WORK}/verified_rollouts.jsonl" | tr -d ' ' || echo 0 )
if [ "$VER_N" -ge "$POOL_N" ] && [ "$POOL_N" -gt 0 ]; then
  echo "[CLEAN-IF] SKIP PHASE 2 (verified_rollouts.jsonl already complete: ${VER_N}/${POOL_N})"
else
  docker rm -f sm-step1-if-gen >/dev/null 2>&1 || true
  docker run --rm --name sm-step1-if-gen --user "$UID_GID" \
    --gpus '"device=6"' --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" \
    python3 -u scripts/step1_clean_if_data.py generate \
      --max-prompts 10000 \
      --n-samples 8 \
      --temp 0.7 \
      --top-p 0.95 \
      --max-gen-tokens 1280 \
      --max-model-len 8192 \
      --gpu-mem-util 0.52 \
      --chunk-size 500 \
      --seed 2026 \
    > "${CLEAN_WORK}/logs/phase2_generate.log" 2>&1
  tail -n 15 "${CLEAN_WORK}/logs/phase2_generate.log"
fi
echo "[CLEAN-IF] PHASE 2 DONE at $(date)"

echo "================================================================"
echo "[CLEAN-IF] PHASE 3: Build 3,800/200 Clean Dataset + Base NLL Check + SkillVec Tokenize at $(date)"
echo "================================================================"
log_gpu
docker rm -f sm-step1-if-build >/dev/null 2>&1 || true
docker run --rm --name sm-step1-if-build --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/step1_clean_if_data.py build \
  > "${CLEAN_WORK}/logs/phase3_build.log" 2>&1
tail -n 45 "${CLEAN_WORK}/logs/phase3_build.log"
echo "[CLEAN-IF] PHASE 3 DONE at $(date)"

echo "================================================================"
echo "[CLEAN-IF] PHASE 4A: Train Validation Single SFT LoRA (ifeval_clean_v2_s0) on GPU 6 at $(date)"
echo "================================================================"
log_gpu
rm -rf "${VAL_RUN}"
docker rm -f sm-step1-if-sft >/dev/null 2>&1 || true
docker run --rm --name sm-step1-if-sft --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -e TOKENIZERS_PARALLELISM=false -e PYTHONPATH=/data/liuchenyu/SkillVec/src \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u -m skillvec.train \
    --model qwen35_4b \
    --base "$BASE_MODEL" \
    --data "$TOK_V2" \
    --seed 0 \
    --out "$VAL_RUN" \
  > "${CLEAN_WORK}/logs/phase4a_sft.log" 2>&1
tail -n 20 "${CLEAN_WORK}/logs/phase4a_sft.log"
echo "[CLEAN-IF] PHASE 4A DONE at $(date)"

echo "================================================================"
echo "[CLEAN-IF] PHASE 4B: Evaluate single_ifeval_clean_v2_s0 on All 4 Benchmarks + WildGuard Judge at $(date)"
echo "================================================================"
log_gpu
cat > "${CLEAN_WORK}/sft_validate/eval_item.json" <<EOF
[
  {"tag": "single_ifeval_clean_v2_s0", "adapter": "${VAL_RUN}"}
]
EOF

docker rm -f sm-step1-if-eval >/dev/null 2>&1 || true
docker run --rm --name sm-step1-if-eval --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  python3 -u scripts/eval_route3_copilot4.py \
    --mode generate \
    --model-path "$BASE_MODEL" \
    --enable-lora \
    --max-lora-rank 16 \
    --gpu-mem-util 0.52 \
    --max-model-len 12288 \
    --items-json "${CLEAN_WORK}/sft_validate/eval_item.json" \
    --out-root "$VAL_RES" \
  > "${CLEAN_WORK}/logs/phase4b_eval.log" 2>&1

docker rm -f sm-step1-if-judge >/dev/null 2>&1 || true
docker run --rm --name sm-step1-if-judge --user "$UID_GID" \
  --gpus '"device=6"' --network host --ipc=host \
  -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  bash -lc "python3 -u scripts/eval_route3_copilot4.py --mode judge --gpu-mem-util 0.52 --out-root '${VAL_RES}' && python3 -u scripts/eval_route3_copilot4.py --mode summarize --out-root '${VAL_RES}'" \
  > "${CLEAN_WORK}/logs/phase4b_judge.log" 2>&1

tail -n 20 "${CLEAN_WORK}/logs/phase4b_eval.log"
tail -n 20 "${CLEAN_WORK}/logs/phase4b_judge.log"
echo "[CLEAN-IF] ALL PHASES COMPLETE AT $(date)"
