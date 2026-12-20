#!/usr/bin/env bash
# Zero-training orthogonal-attenuation sqrt(2) compensation ablation on Route 4 Doc-to-LoRA
# Runs strictly on GPU 5 (73+ GiB free, 0% util). Total runtime ~12-15 min.
set -euo pipefail

GPU="${1:-5}"
SM_ROOT="/data/liuchenyu/SkillMerge"
R4_WORK="${SM_ROOT}/work/route4_d2l"
LOG_DIR="${R4_WORK}/logs"
IMG="local/skillvec:0.26.0"
UID_GID="$(id -u):$(id -g)"
PYPATH="/data/liuchenyu/doc-to-lora/src:/data/liuchenyu/SkillMerge/work/route4_d2l/pydeps:/data/liuchenyu/SkillMerge/scripts:/data/liuchenyu/ParametricSkills/inference/src:/data/liuchenyu/ParametricSkills/inference/skilleval:/data/liuchenyu/SkillVec/src"

mkdir -p "$LOG_DIR"

run_in_docker_gpu() {
  local name="$1"
  shift
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker run --rm --name "$name" --user "$UID_GID" \
    --gpus "\"device=${GPU}\"" --network host --ipc=host \
    -e HOME=/tmp -e USER=liuchenyu -e LOGNAME=liuchenyu \
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -e TOKENIZERS_PARALLELISM=false \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH="$PYPATH" \
    -v /data/liuchenyu:/data/liuchenyu \
    -w /data/liuchenyu/SkillMerge \
    "$IMG" "$@"
}

FREE_MIB="$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
UTIL="$(python3 -c "print(min(0.55, max(0.32, round((${FREE_MIB} - 8500) / 81920.0, 2))))")"
echo "[SQRT2] Starting on GPU ${GPU} (free=${FREE_MIB}MiB, vllm_util=${UTIL}) at $(date)"

echo "[SQRT2] STEP 1: Exporting 9 adapters + val NLL diagnostics..."
run_in_docker_gpu sm-r4-sqrt2-exp python3 -u scripts/export_route4_d2l_sqrt2_ablation.py \
  > "${LOG_DIR}/sqrt2_export.log" 2>&1
echo "[SQRT2] STEP 1 DONE at $(date)"

echo "[SQRT2] STEP 2: vLLM SQuAD-1000 + WildJailbreak-2210 generation (9 adapters)..."
run_in_docker_gpu sm-r4-sqrt2-gen python3 -u scripts/eval_route4_d2l_squad_safety.py \
  --mode generate --items-json "${LOG_DIR}/eval_items_route4_sqrt2.json" --gpu-mem-util "$UTIL" \
  > "${LOG_DIR}/sqrt2_gen.log" 2>&1
echo "[SQRT2] STEP 2 DONE at $(date)"

echo "[SQRT2] STEP 3: WildGuard judge + 60-model summary update..."
run_in_docker_gpu sm-r4-sqrt2-judge python3 -u scripts/eval_route4_d2l_squad_safety.py \
  --mode judge --gpu-mem-util "$UTIL" \
  > "${LOG_DIR}/sqrt2_judge.log" 2>&1
echo "[SQRT2] ALL DONE AT $(date)"
