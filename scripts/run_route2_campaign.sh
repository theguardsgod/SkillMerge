#!/usr/bin/env bash
# Route 2: Cross-Domain Second Main Benchmark (SQuAD + Safety on Qwen3.5-4B, exact Stage-1 protocol).
# Runs cleanly on GPU 1 (~55-75 min total):
#   1. Train Merge-Aware Hypernetwork Arm 1: r1_flat_ma (decor_mode=flat, dw=1.5, ma=0.5, 2 epochs) + export zeroshot & 7 arm adapters
#   2. Train Merge-Aware Hypernetwork Arm 2: r2a_opfrob_ma (decor_mode=op_frob, dw=1.5, ma=0.5, 2 epochs) + export 7 arm adapters
#   3. Evaluate ALL 16 exported adapters (+ base sanity) on exact Stage-1 SQuAD-1000 + WildJailbreak-2210 + WildGuard
set -euo pipefail

SM_ROOT="/data/liuchenyu/SkillMerge"
SM_WORK="${SM_ROOT}/work"
PS_PY="/data/liuchenyu/ParametricSkills/inference/.venv/bin/python"
RUN_DIR="${SM_WORK}/runs/route2_4b"
AD_DIR="${SM_WORK}/adapters/route2_4b"
LOG_DIR="${SM_WORK}/logs/route2"
OUT_DIR="${SM_WORK}/results/route2"
IMG="local/skillvec:0.26.0"

mkdir -p "$RUN_DIR" "$AD_DIR" "$LOG_DIR" "$OUT_DIR"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[ROUTE2] === Step 1/3: Training r1_flat_ma on GPU 1 at $(date) ==="
CUDA_VISIBLE_DEVICES=1 "$PS_PY" -u "${SM_ROOT}/scripts/train_route2_squad_safety_hypernet.py" \
  --arm-tag r1_flat_ma \
  --decor-mode flat --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
  --epochs 2 --bs 8 --accum 2 --lr 1e-4 --warmup 40 --max-len 1024 --eval-every 150 --gpu 0 \
  --export-zeroshot \
  --out-dir "${RUN_DIR}/r1_flat_ma" \
  --adapters-out "$AD_DIR" \
  > "${LOG_DIR}/train_r1_flat_ma.log" 2>&1
echo "[ROUTE2] r1_flat_ma DONE at $(date)"

echo "[ROUTE2] === Step 2/3: Training r2a_opfrob_ma on GPU 1 at $(date) ==="
CUDA_VISIBLE_DEVICES=1 "$PS_PY" -u "${SM_ROOT}/scripts/train_route2_squad_safety_hypernet.py" \
  --arm-tag r2a_opfrob_ma \
  --decor-mode op_frob --decor-weight 1.5 --decor-margin 0.05 --merge-aware-weight 0.5 \
  --epochs 2 --bs 8 --accum 2 --lr 1e-4 --warmup 40 --max-len 1024 --eval-every 150 --gpu 0 \
  --out-dir "${RUN_DIR}/r2a_opfrob_ma" \
  --adapters-out "$AD_DIR" \
  > "${LOG_DIR}/train_r2a_opfrob_ma.log" 2>&1
echo "[ROUTE2] r2a_opfrob_ma DONE at $(date)"

echo "[ROUTE2] === Step 3/3: Evaluating all 16 adapters on SQuAD-1000 + WildJailbreak-2210 + WildGuard at $(date) ==="
free_mib="$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
util="$(python3 -c "print(min(0.65, max(0.38, round((${free_mib} - 6800) / 81920.0, 2))))")"
echo "[ROUTE2] GPU 1 free=${free_mib}MiB -> util=${util}"

docker rm -f sm-r2-eval >/dev/null 2>&1 || true
docker run --rm --name sm-r2-eval \
  --gpus '"device=1"' --network host --ipc=host \
  -v /data/liuchenyu:/data/liuchenyu \
  -w /data/liuchenyu/SkillMerge \
  "$IMG" \
  bash -lc "python3 -u scripts/eval_route2_squad_safety.py --mode generate --gpu-mem-util ${util} && python3 -u scripts/eval_route2_squad_safety.py --mode judge --gpu-mem-util ${util} && chmod -R a+rX '${OUT_DIR}'" \
  > "${LOG_DIR}/eval_route2.log" 2>&1

echo "[ROUTE2] ALL STEPS COMPLETED AT $(date)"
