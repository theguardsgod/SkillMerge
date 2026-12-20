#!/usr/bin/env bash
# Stage 2B Full Evaluation Campaign (24 ALFWorld Full-274 runs on Qwen3.5-9B,
# h=50, obs_max_chars=0, max_new_tokens=3072 + thinking closure) across 4 A100 GPUs:
#
#   GPU 5 (port 28715):
#     - Batch 5A (r<=64, 6 runs): base_9b, oracle_sft_s0, joint_sft_s0 + 3 clean Stage-2A R2A Mean re-verifications
#     - Batch 5B (dense folded, 2 runs): ties_s0, magmax_s0
#   GPU 6 (port 28716):
#     - Batch 6A (r<=64, 6 runs): sv_r8_sum, sv_r8_mean, mcknots035_s0_{a10,a08}, mcknots035_3s_{a10,a08}
#     - Batch 6B (r=128, 2 runs): sv_r16_sum, sv_r16_mean
#     - Batch 6C (dense folded, 2 runs): ties_3s, magmax_3s
#   GPU 1 (port 28711, shared 40GB):
#     - Batch 1A (r=128, 4 runs): avg_s0, opcm_s0, isoc_s0, sum_s0
#   GPU 3 (port 28713, shared 40GB):
#     - Batch 3A (r=128, 4 runs): avg_3s, opcm_3s, isoc_3s, sum_3s
set -euo pipefail

PS_ROOT="/data/liuchenyu/ParametricSkills"
PS_DIR="${PS_ROOT}/inference"
S2S_DIR="/data/liuchenyu/skill2steer"
SM_ROOT="/data/liuchenyu/SkillMerge"
SM_WORK="${SM_ROOT}/work"
AD_2A="${SM_WORK}/adapters/stage2a"
AD_2B="${SM_WORK}/adapters/stage2b"
LOG_DIR="${SM_WORK}/logs/stage2b_eval"
OUT_ROOT="${SM_WORK}/results/stage2b"
FOLD_ROOT="${SM_WORK}/folded/stage2b"
MODEL_DIR="/data/liuchenyu/models/Qwen3.5-9B"
VLLM_IMG="local/vllm-nightly:0.20.2-dev338-20260515-105847"

ALF_PY="${S2S_DIR}/.venv/bin/python"
PS_PY="${PS_DIR}/.venv/bin/python"

mkdir -p "$LOG_DIR" "$OUT_ROOT" "$FOLD_ROOT"

API_KEY="$(cat "${PS_ROOT}/.staging/vllm_api_key")"
export SKILLEVAL_QWEN_API_KEY="$API_KEY"
export VLLM_USE_FLASHINFER_SAMPLER=0
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy=127.0.0.1,localhost,::1
export TOKENIZERS_PARALLELISM=false
export ALFWORLD_DATA="/data/liuchenyu/datasets/LatentSkill/alfworld_data/alfworld"

cleanup() {
  docker rm -f sm-e2b-g1 sm-e2b-g3 sm-e2b-g5 sm-e2b-g6 >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

# Strategy maps
cat << 'EOF_5A' > "${LOG_DIR}/map_5a.json"
{
  "base_9b":                       ["Base Qwen3.5-9B (No Skill)", "__BASE__"],
  "oracle_sft_s0":                 ["Native SFT Oracle 5-Skill (seed0, r=16)", "oracle_a10"],
  "joint_sft_s0":                  ["Native Joint 5-Skill SFT (seed0, r=16)", "joint-s0"],
  "s2a_ps_r2a_pthink_mean_a08":    ["Stage-2A Clean: PS-R2A (I-P_think) Mean a=0.8 (r=40)", "s2a-ps-r2a-pt"],
  "s2a_ls_r2a_pthink_mean_a08":    ["Stage-2A Clean: LS-R2A (I-P_think) Mean a=0.8 (r=40)", "s2a-ls-r2a-pt"],
  "s2a_ls_r2a_pnothink_mean_a08":  ["Stage-2A Clean: LS-R2A (I-P_nothink) Mean a=0.8 (r=40)", "s2a-ls-r2a-pn"]
}
EOF_5A

cat << 'EOF_6A' > "${LOG_DIR}/map_6a.json"
{
  "sv_r8_sum":         ["SkillVec Native (r=8, P_think, Plain Sum, rank 40)", "sv-r8-sum"],
  "sv_r8_mean":        ["SkillVec Native (r=8, P_think, 1/5 Mean, rank 40)", "sv-r8-mean"],
  "mcknots035_s0_a10": ["Native SFT MC-KnOTS 0.35 (seed0, a=1.0, r=16)", "mck-s0-a10"],
  "mcknots035_s0_a08": ["Native SFT MC-KnOTS 0.35 (seed0, a=0.8, r=16)", "mck-s0-a08"],
  "mcknots035_3s_a10": ["Native SFT MC-KnOTS 0.35 (3-seed, a=1.0, r=16)", "mck-3s-a10"],
  "mcknots035_3s_a08": ["Native SFT MC-KnOTS 0.35 (3-seed, a=0.8, r=16)", "mck-3s-a08"]
}
EOF_6A

cat << 'EOF_6B' > "${LOG_DIR}/map_6b.json"
{
  "sv_r16_sum":  ["SkillVec Native (r=16, P_think, Plain Sum, rank 80)", "sv-r16-sum"],
  "sv_r16_mean": ["SkillVec Native (r=16, P_think, 1/5 Mean, rank 80)", "sv-r16-mean"]
}
EOF_6B

cat << 'EOF_1A' > "${LOG_DIR}/map_1a.json"
{
  "avg_s0":  ["Native SFT Avg (seed0, r=80)", "avg-s0"],
  "opcm_s0": ["Native SFT OPCM (seed0, alpha=0.5, r=80)", "opcm-s0"],
  "isoc_s0": ["Native SFT Iso-C (seed0, alpha=1.0, r=80)", "isoc-s0"],
  "sum_s0":  ["Native SFT Plain Sum (seed0, r=80)", "sum-s0"]
}
EOF_1A

cat << 'EOF_3A' > "${LOG_DIR}/map_3a.json"
{
  "avg_3s":  ["Native SFT Avg (3-seed, r=80)", "avg-3s"],
  "opcm_3s": ["Native SFT OPCM (3-seed, alpha=0.5, r=80)", "opcm-3s"],
  "isoc_3s": ["Native SFT Iso-C (3-seed, alpha=1.0, r=80)", "isoc-3s"],
  "sum_3s":  ["Native SFT Plain Sum (3-seed, r=80)", "sum-3s"]
}
EOF_3A

run_lora_batch() {
  local gpu="$1"
  local port="$2"
  local cname="$3"
  local batch="$4"
  local max_rank="$5"
  local max_loras="$6"
  local workers="$7"
  local map_json="$8"
  local strategies="$9"
  local summary_json="${10}"
  local out_dir="${11}"
  shift 11
  local lora_mods=("$@")

  local first_lora="${lora_mods[0]%%=*}"
  local srv_log="${LOG_DIR}/srv_${batch}.log"
  docker rm -f "$cname" >/dev/null 2>&1 || true

  local free_mib util max_len max_seqs
  free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  util="$("$PS_PY" -c "print(min(0.82, max(0.40, round((${free_mib} - 6800) / 81920.0, 2))))")"
  if [ "$free_mib" -ge 53000 ]; then
    max_len=24576
    max_seqs=96
  elif [ "$free_mib" -ge 49000 ]; then
    max_len=20480
    max_seqs=64
  else
    max_len=16384
    max_seqs=40
  fi

  echo "[G${gpu}][${batch}] Starting ${cname} (free=${free_mib}MiB, util=${util}, max_len=${max_len}, rank=${max_rank}, max_loras=${max_loras}, port=${port}) at $(date)"
  docker run -d --name "$cname" \
    --gpus "\"device=${gpu}\"" --network host --ipc=host \
    -e VLLM_API_KEY="$API_KEY" \
    -v "/data/liuchenyu/SkillMerge:/data/liuchenyu/SkillMerge:ro" \
    -v "/data/liuchenyu/models:/data/liuchenyu/models:ro" \
    -v "/data/liuchenyu/.cache/vllm:/root/.cache/vllm" \
    "$VLLM_IMG" \
    "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 --dtype bfloat16 --lora-dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$max_len" --max-num-seqs "$max_seqs" \
    --enable-chunked-prefill --enable-prefix-caching \
    --enable-lora --max-lora-rank "$max_rank" --max-loras "$max_loras" \
    --lora-modules "${lora_mods[@]}" >/dev/null

  local ready=0
  for i in $(seq 1 240); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$cname"; then
      echo "[G${gpu}][${batch}] ERROR: container exited early"
      docker logs "$cname" > "$srv_log" 2>&1 || true
      tail -n 40 "$srv_log" || true
      break
    fi
    if curl --noproxy '*' -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:${port}/v1/models" | grep -q "\"${first_lora}\""; then
      ready=1
      echo "[G${gpu}][${batch}] READY on port ${port} after $((i*2))s at $(date)"
      break
    fi
    sleep 2
  done

  local rc=0
  if [ "$ready" -eq 1 ]; then
    "$ALF_PY" -u "${PS_DIR}/run_alfworld_p0_p1.py" \
      --split-mode full274 \
      --model-label "Qwen3.5-9B Stage-2B (${batch})" \
      --base-served qwen3.5-9b \
      --ports "$port" --workers "$workers" \
      --history-length 50 --obs-max-chars 0 \
      --max-steps 50 --max-new-tokens 3072 --gen-window-start 0 \
      --strategy-map-json "$map_json" \
      --strategies "$strategies" \
      --out-dir "$out_dir" \
      --summary-json "$summary_json" \
      > "${LOG_DIR}/eval_${batch}.log" 2>&1 || rc=$?
  else
    rc=1
  fi

  docker logs "$cname" > "$srv_log" 2>&1 || true
  docker rm -f "$cname" >/dev/null 2>&1 || true
  sleep 3
  echo "[G${gpu}][${batch}] Finished rc=${rc} at $(date)"
  return "$rc"
}

run_dense_folded() {
  local gpu="$1"
  local port="$2"
  local cname="$3"
  local tag="$4"
  local label="$5"
  local workers="$6"

  local recipe_dir="${AD_2B}/${tag}"
  local fold_dir="${FOLD_ROOT}/${tag}"
  local map_json="${LOG_DIR}/map_${tag}.json"
  local summary_json="${OUT_ROOT}/summary_${tag}.json"
  local out_dir="${OUT_ROOT}/episodes_${tag}"
  local srv_log="${LOG_DIR}/srv_${tag}.log"

  if [ -f "$summary_json" ]; then
    echo "[G${gpu}][${tag}] SKIP: ${summary_json} already exists"
    return 0
  fi

  echo "[G${gpu}][${tag}] Folding dense merge ${recipe_dir} -> ${fold_dir} at $(date)"
  docker run --rm -v /data/liuchenyu:/data/liuchenyu local/skillvec:0.26.0 rm -rf "$fold_dir" "${FOLD_ROOT}/${tag}.receipt.json"
  docker run --rm -v /data/liuchenyu:/data/liuchenyu -w /data/liuchenyu/SkillMerge \
    -e PYTHONPATH=/data/liuchenyu/SkillVec/src \
    local/skillvec:0.26.0 \
    python3 scripts/fold_qwen35_9b_dense.py \
      --model qwen35_9b \
      --base "$MODEL_DIR" \
      --adapter "$recipe_dir" \
      --out "$fold_dir" \
    > "${LOG_DIR}/fold_${tag}.log" 2>&1

  cat << EOF_M > "$map_json"
{
  "${tag}": ["${label}", "__BASE__"]
}
EOF_M

  docker rm -f "$cname" >/dev/null 2>&1 || true
  local free_mib util max_len max_seqs
  free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
  util="$("$PS_PY" -c "print(min(0.82, max(0.42, round((${free_mib} - 6800) / 81920.0, 2))))")"
  if [ "$free_mib" -ge 53000 ]; then
    max_len=24576
    max_seqs=96
  else
    max_len=20480
    max_seqs=64
  fi

  echo "[G${gpu}][${tag}] Starting folded vLLM ${cname} (free=${free_mib}MiB, util=${util}, port=${port}) at $(date)"
  docker run -d --name "$cname" \
    --gpus "\"device=${gpu}\"" --network host --ipc=host \
    -e VLLM_API_KEY="$API_KEY" \
    -v "/data/liuchenyu/SkillMerge:/data/liuchenyu/SkillMerge:ro" \
    -v "/data/liuchenyu/models:/data/liuchenyu/models:ro" \
    -v "/data/liuchenyu/.cache/vllm:/root/.cache/vllm" \
    "$VLLM_IMG" \
    "$fold_dir" \
    --served-model-name qwen3.5-9b --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 --dtype bfloat16 \
    --gpu-memory-utilization "$util" --max-model-len "$max_len" --max-num-seqs "$max_seqs" \
    --enable-chunked-prefill --enable-prefix-caching >/dev/null

  local ready=0
  for i in $(seq 1 240); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$cname"; then
      echo "[G${gpu}][${tag}] ERROR: folded container exited early"
      docker logs "$cname" > "$srv_log" 2>&1 || true
      tail -n 40 "$srv_log" || true
      break
    fi
    if curl --noproxy '*' -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:${port}/v1/models" | grep -q "\"qwen3.5-9b\""; then
      ready=1
      echo "[G${gpu}][${tag}] READY on port ${port} after $((i*2))s at $(date)"
      break
    fi
    sleep 2
  done

  local rc=0
  if [ "$ready" -eq 1 ]; then
    "$ALF_PY" -u "${PS_DIR}/run_alfworld_p0_p1.py" \
      --split-mode full274 \
      --model-label "Qwen3.5-9B Stage-2B Dense (${tag})" \
      --base-served qwen3.5-9b \
      --ports "$port" --workers "$workers" \
      --history-length 50 --obs-max-chars 0 \
      --max-steps 50 --max-new-tokens 3072 --gen-window-start 0 \
      --strategy-map-json "$map_json" \
      --strategies "$tag" \
      --out-dir "$out_dir" \
      --summary-json "$summary_json" \
      > "${LOG_DIR}/eval_${tag}.log" 2>&1 || rc=$?
  else
    rc=1
  fi

  docker logs "$cname" > "$srv_log" 2>&1 || true
  docker rm -f "$cname" >/dev/null 2>&1 || true
  if [ "$rc" -eq 0 ]; then
    docker run --rm -v /data/liuchenyu:/data/liuchenyu local/skillvec:0.26.0 rm -rf "$fold_dir"
    echo "[G${gpu}][${tag}] Cleaned temp folded weights ${fold_dir}"
  fi
  sleep 3
  echo "[G${gpu}][${tag}] Finished rc=${rc} at $(date)"
  return "$rc"
}

# GPU 5 Worker: Batch 5A (bounds + 3 clean Stage-2A) -> Batch 5B (ties_s0, magmax_s0)
(
  run_lora_batch 5 28715 sm-e2b-g5 "batch5a_bounds_s2a" 64 9 52 \
    "${LOG_DIR}/map_5a.json" \
    "base_9b,oracle_sft_s0,joint_sft_s0,s2a_ps_r2a_pthink_mean_a08,s2a_ls_r2a_pthink_mean_a08,s2a_ls_r2a_pnothink_mean_a08" \
    "${OUT_ROOT}/summary_5a_bounds_s2a.json" \
    "${OUT_ROOT}/episodes_5a" \
    "alf-pick_and_place=${AD_2B}/oracle_s0/alf-pick_and_place" \
    "alf-look_at_obj_in_light=${AD_2B}/oracle_s0/alf-look_at_obj_in_light" \
    "alf-clean=${AD_2B}/oracle_s0/alf-clean" \
    "alf-heat=${AD_2B}/oracle_s0/alf-heat" \
    "alf-cool=${AD_2B}/oracle_s0/alf-cool" \
    "joint-s0=${AD_2B}/joint_s0" \
    "s2a-ps-r2a-pt=${AD_2A}/ps_r2a/pthink_mean_a08" \
    "s2a-ls-r2a-pt=${AD_2A}/ls_r2a/pthink_mean_a08" \
    "s2a-ls-r2a-pn=${AD_2A}/ls_r2a/pnothink_mean_a08"

  run_dense_folded 5 28715 sm-e2b-g5 "ties_s0" "Native SFT TIES (seed0, keep=0.2, lam=1.0)" 56
  run_dense_folded 5 28715 sm-e2b-g5 "magmax_s0" "Native SFT MagMax (seed0, lam=0.5)" 56
) &
PID_G5=$!

# GPU 6 Worker: Batch 6A (SkillVec r8 + MC-KnOTS 0.35) -> Batch 6B (SkillVec r16) -> Batch 6C (ties_3s, magmax_3s)
(
  run_lora_batch 6 28716 sm-e2b-g6 "batch6a_sv8_mck" 64 6 60 \
    "${LOG_DIR}/map_6a.json" \
    "sv_r8_mean,mcknots035_s0_a10,mcknots035_s0_a08,mcknots035_3s_a10,mcknots035_3s_a08,sv_r8_sum" \
    "${OUT_ROOT}/summary_6a_sv8_mck.json" \
    "${OUT_ROOT}/episodes_6a" \
    "sv-r8-sum=${AD_2B}/sv_r8_sum" \
    "sv-r8-mean=${AD_2B}/sv_r8_mean" \
    "mck-s0-a10=${AD_2B}/mcknots035_s0_a10" \
    "mck-s0-a08=${AD_2B}/mcknots035_s0_a08" \
    "mck-3s-a10=${AD_2B}/mcknots035_3s_a10" \
    "mck-3s-a08=${AD_2B}/mcknots035_3s_a08"

  run_lora_batch 6 28716 sm-e2b-g6 "batch6b_sv16" 128 2 56 \
    "${LOG_DIR}/map_6b.json" \
    "sv_r16_mean,sv_r16_sum" \
    "${OUT_ROOT}/summary_6b_sv16.json" \
    "${OUT_ROOT}/episodes_6b" \
    "sv-r16-sum=${AD_2B}/sv_r16_sum" \
    "sv-r16-mean=${AD_2B}/sv_r16_mean"

  run_dense_folded 6 28716 sm-e2b-g6 "ties_3s" "Native SFT TIES (3-seed, keep=0.2, lam=1.0)" 60
  run_dense_folded 6 28716 sm-e2b-g6 "magmax_3s" "Native SFT MagMax (3-seed, lam=0.5)" 60
) &
PID_G6=$!

# GPU 1 Worker: Batch 1A (seed0 r=128 baselines: avg, opcm, isoc, sum)
(
  run_lora_batch 1 28711 sm-e2b-g1 "batch1a_s0_r128" 128 4 32 \
    "${LOG_DIR}/map_1a.json" \
    "avg_s0,opcm_s0,isoc_s0,sum_s0" \
    "${OUT_ROOT}/summary_1a_s0_r128.json" \
    "${OUT_ROOT}/episodes_1a" \
    "avg-s0=${AD_2B}/avg_s0" \
    "opcm-s0=${AD_2B}/opcm_s0" \
    "isoc-s0=${AD_2B}/isoc_s0" \
    "sum-s0=${AD_2B}/sum_s0"
) &
PID_G1=$!

# GPU 3 Worker: Batch 3A (3-seed r=128 baselines: avg, opcm, isoc, sum)
(
  run_lora_batch 3 28713 sm-e2b-g3 "batch3a_3s_r128" 128 4 32 \
    "${LOG_DIR}/map_3a.json" \
    "avg_3s,opcm_3s,isoc_3s,sum_3s" \
    "${OUT_ROOT}/summary_3a_3s_r128.json" \
    "${OUT_ROOT}/episodes_3a" \
    "avg-3s=${AD_2B}/avg_3s" \
    "opcm-3s=${AD_2B}/opcm_3s" \
    "isoc-3s=${AD_2B}/isoc_3s" \
    "sum-3s=${AD_2B}/sum_3s"
) &
PID_G3=$!

RC1=0; wait "$PID_G1" || RC1=$?
RC3=0; wait "$PID_G3" || RC3=$?
RC5=0; wait "$PID_G5" || RC5=$?
RC6=0; wait "$PID_G6" || RC6=$?
echo "[STAGE2B] Worker exit codes: GPU1=${RC1} GPU3=${RC3} GPU5=${RC5} GPU6=${RC6} at $(date)"

"$ALF_PY" - << 'PY_AGG'
import json, datetime as dt
from pathlib import Path

root = Path("/data/liuchenyu/SkillMerge/work/results/stage2b")
out = {
    "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
    "protocol": "Qwen3.5-9B | ALFWorld Full-274 | h=50, obs=0, 3072 + thinking_closure | Stage-2B Native SFT + SkillVec + Baselines",
    "batches": {},
}
for fp in sorted(root.glob("summary_*.json")):
    out["batches"][fp.name] = json.loads(fp.read_text(encoding="utf-8"))
dst = root / "stage2b_summary.json"
dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[STAGE2B] Wrote unified summary -> {dst}")
PY_AGG

[ "$RC1" -eq 0 ] && [ "$RC3" -eq 0 ] && [ "$RC5" -eq 0 ] && [ "$RC6" -eq 0 ]
echo "[STAGE2B] ALL 24 RUNS COMPLETED AT $(date)"
