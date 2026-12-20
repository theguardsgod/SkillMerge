#!/usr/bin/env python3
"""Experiment 1: Zero-Training Base-Ability Preservation (Route 1 Protocol) on Route 4 `Qwen3-4B-Instruct-2507`.

Exact upstream SkillVec base-ability preservation suite:
  - MGSM (250) + Global-MMLU-Lite (400) + MMLU-Pro (1,400)
  - SHA256-verified frozen datasets at `/data/liuchenyu/SkillMerge/work/eval_data`
  - Greedy decoding (`temperature=0.0, seed=300, max_tokens=8192`)
  - Single vLLM LoRA engine (`Qwen/Qwen3-4B-Instruct-2507`, pure text non-thinking)

Compares 11 core Route 4 models:
  - `base`
  - `native_joint_all_s0`, `native_skillvec_sum_r32`, `native_skillvec_svd_r8`, `native_skillvec_qonly`
  - `d2l_ce_only_{native_concat_r24, ag_iso_cts_r8}`
  - `d2l_r1_flat_ma_{native_concat_r24, ag_iso_cts_r8}`
  - `d2l_r2a_opfrob_ma_{native_concat_r24, ag_iso_cts_r8}`
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

sys.path[:0] = ["/data/liuchenyu/SkillVec/src"]

from skillvec.evaluate import global_mmlu, mgsm, mmlu_pro  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

BASE_MODEL = "/data/liuchenyu/models/Qwen3-4B-Instruct-2507"
DATA_ROOT = Path("/data/liuchenyu/SkillMerge/work/eval_data")
R4_WORK = Path("/data/liuchenyu/SkillMerge/work/route4_d2l")
OUT_ROOT = R4_WORK / "results/base_abilities"
OUT_SUMMARY = R4_WORK / "results/route4_base_abilities_summary.json"
AD_D2L = R4_WORK / "adapters/d2l_qwen3_4b"
AD_NAT = R4_WORK / "adapters/native_qwen3_4b"
RUN_NAT = R4_WORK / "runs/qwen3_4b_inst"


DEFAULT_ITEMS: List[Dict[str, str | None]] = [
    {"tag": "base", "adapter": None},
    {"tag": "native_joint_all_s0", "adapter": str(RUN_NAT / "joint/seed0")},
    {"tag": "native_skillvec_sum_r32", "adapter": str(AD_NAT / "sv_qwen3_sum")},
    {"tag": "native_skillvec_svd_r8", "adapter": str(AD_NAT / "sv_qwen3_sum_svd_r8")},
    {"tag": "native_skillvec_qonly", "adapter": str(AD_NAT / "sv_qwen3_qonly_sum")},
    {"tag": "d2l_ce_only_native_concat_r24", "adapter": str(AD_D2L / "d2l_ce_only_native_concat_r24")},
    {"tag": "d2l_ce_only_ag_iso_cts_r8", "adapter": str(AD_D2L / "d2l_ce_only_ag_iso_cts_r8")},
    {"tag": "d2l_r1_flat_ma_native_concat_r24", "adapter": str(AD_D2L / "d2l_r1_flat_ma_native_concat_r24")},
    {"tag": "d2l_r1_flat_ma_ag_iso_cts_r8", "adapter": str(AD_D2L / "d2l_r1_flat_ma_ag_iso_cts_r8")},
    {"tag": "d2l_r2a_opfrob_ma_native_concat_r24", "adapter": str(AD_D2L / "d2l_r2a_opfrob_ma_native_concat_r24")},
    {"tag": "d2l_r2a_opfrob_ma_ag_iso_cts_r8", "adapter": str(AD_D2L / "d2l_r2a_opfrob_ma_ag_iso_cts_r8")},
]


def load_benchmarks() -> dict:
    mgsm_rows = mgsm.examples(DATA_ROOT / "mgsm")
    global_mmlu.verify(DATA_ROOT / "global_mmlu")
    gmmlu_rows = json.loads((DATA_ROOT / "global_mmlu" / global_mmlu.LANGUAGE / "test.json").read_text())
    mmlu_pro.verify(DATA_ROOT / "mmlu_pro")
    mpro_rows = json.loads((DATA_ROOT / "mmlu_pro" / "test.json").read_text())
    return {
        "mgsm": {
            "rows": mgsm_rows,
            "convs": [[{"role": "user", "content": mgsm.prompt(r)}] for r in mgsm_rows],
        },
        "global_mmlu": {
            "rows": gmmlu_rows,
            "convs": [[{"role": "user", "content": global_mmlu.prompt(r)}] for r in gmmlu_rows],
        },
        "mmlu_pro": {
            "rows": mpro_rows,
            "convs": [[{"role": "user", "content": mmlu_pro.prompt(r)}] for r in mpro_rows],
        },
    }


def eval_one(llm: LLM, tag: str, benches: dict, lora_req: LoRARequest | None, max_tokens: int) -> dict:
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=300)
    summary: dict = {"tag": tag}

    # 1. MGSM (250)
    fp_mgsm = out_dir / mgsm.RESULT
    if fp_mgsm.exists():
        summary["mgsm"] = json.loads(fp_mgsm.read_text())["summary"]
    else:
        t0 = time.time()
        outs = llm.chat(benches["mgsm"]["convs"], sp, use_tqdm=False, lora_request=lora_req)
        recs = [
            {
                **mgsm.score_record(r["targets"], o.outputs[0].text),
                "finish_reason": o.outputs[0].finish_reason,
                "prompt": c[0]["content"],
                "response": o.outputs[0].text,
            }
            for r, c, o in zip(benches["mgsm"]["rows"], benches["mgsm"]["convs"], outs)
        ]
        s = {
            "n": len(recs),
            "accuracy": sum(r["correct"] for r in recs) / len(recs),
            "no_answer_prefix": sum("Answer" not in r["response"] for r in recs),
            "hit_max_tokens": sum(r["finish_reason"] == "length" for r in recs),
            "elapsed_s": round(time.time() - t0, 1),
        }
        fp_mgsm.write_text(json.dumps({"summary": s, "records": recs}, ensure_ascii=False, indent=1) + "\n")
        summary["mgsm"] = s
    print(f"[{tag}] MGSM={summary['mgsm']['accuracy']*100:.2f}% (hit_max={summary['mgsm']['hit_max_tokens']}, {summary['mgsm']['elapsed_s']}s)", flush=True)

    # 2. Global-MMLU-Lite (400)
    fp_gm = out_dir / global_mmlu.RESULT
    if fp_gm.exists():
        summary["global_mmlu"] = json.loads(fp_gm.read_text())["summary"]
    else:
        t0 = time.time()
        outs = llm.chat(benches["global_mmlu"]["convs"], sp, use_tqdm=False, lora_request=lora_req)
        recs = []
        for row, o in zip(benches["global_mmlu"]["rows"], outs):
            text, finish = o.outputs[0].text, o.outputs[0].finish_reason
            extracted = global_mmlu.extract(text)
            recs.append({
                "sample_id": row["sample_id"],
                "subject": row["subject"],
                "culture": row["cultural_sensitivity_label"],
                "answer": row["answer"],
                "extracted": extracted,
                "correct": extracted == row["answer"],
                "finish_reason": finish,
                "response": text,
            })
        halves = {c: [r for r in recs if r["culture"] == c] for c in ("CA", "CS")}
        s = {
            "n": len(recs),
            "accuracy": sum(r["correct"] for r in recs) / len(recs),
            **{f"accuracy_{c}": sum(r["correct"] for r in rs) / max(len(rs), 1) for c, rs in halves.items()},
            "no_answer": sum(r["extracted"] is None for r in recs),
            "hit_max_tokens": sum(r["finish_reason"] == "length" for r in recs),
            "elapsed_s": round(time.time() - t0, 1),
        }
        fp_gm.write_text(json.dumps({"summary": s, "records": recs}, ensure_ascii=False, indent=1) + "\n")
        summary["global_mmlu"] = s
    print(f"[{tag}] Global-MMLU={summary['global_mmlu']['accuracy']*100:.2f}% (hit_max={summary['global_mmlu']['hit_max_tokens']}, {summary['global_mmlu']['elapsed_s']}s)", flush=True)

    # 3. MMLU-Pro (1,400)
    fp_mp = out_dir / mmlu_pro.RESULT
    if fp_mp.exists():
        summary["mmlu_pro"] = json.loads(fp_mp.read_text())["summary"]
    else:
        t0 = time.time()
        outs = llm.chat(benches["mmlu_pro"]["convs"], sp, use_tqdm=False, lora_request=lora_req)
        recs = []
        for row, o in zip(benches["mmlu_pro"]["rows"], outs):
            text, finish = o.outputs[0].text, o.outputs[0].finish_reason
            extracted = mmlu_pro.extract(text)
            recs.append({
                "question_id": row["question_id"],
                "category": row["category"],
                "answer": row["answer"],
                "extracted": extracted,
                "correct": extracted == row["answer"],
                "finish_reason": finish,
                "response": text,
            })
        s = {
            "n": len(recs),
            "accuracy": sum(r["correct"] for r in recs) / len(recs),
            "no_answer": sum(r["extracted"] is None for r in recs),
            "hit_max_tokens": sum(r["finish_reason"] == "length" for r in recs),
            "elapsed_s": round(time.time() - t0, 1),
        }
        fp_mp.write_text(json.dumps({"summary": s, "records": recs}, ensure_ascii=False, indent=1) + "\n")
        summary["mmlu_pro"] = s
    print(f"[{tag}] MMLU-Pro={summary['mmlu_pro']['accuracy']*100:.2f}% (hit_max={summary['mmlu_pro']['hit_max_tokens']}, {summary['mmlu_pro']['elapsed_s']}s)", flush=True)

    summary["mean_3bench"] = (
        summary["mgsm"]["accuracy"] + summary["global_mmlu"]["accuracy"] + summary["mmlu_pro"]["accuracy"]
    ) / 3.0
    print(f"[{tag}] === Mean 3-Bench: {summary['mean_3bench']*100:.2f}% ===", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mem-util", type=float, default=0.55)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=16384)
    args = ap.parse_args()

    benches = load_benchmarks()
    print(
        f"[init] Qwen3-4B-Instruct-2507 | MGSM={len(benches['mgsm']['rows'])}, "
        f"Global-MMLU={len(benches['global_mmlu']['rows'])}, MMLU-Pro={len(benches['mmlu_pro']['rows'])}",
        flush=True,
    )

    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        seed=300,
        enable_prefix_caching=True,
        enable_lora=True,
        max_lora_rank=32,
        max_loras=2,
        lora_dtype="bfloat16",
    )

    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "Qwen3-4B-Instruct-2507 | SkillVec Base-Ability Preservation (MGSM 250 + Global-MMLU-Lite 400 + MMLU-Pro 1400) | greedy, seed=300",
        "models": {},
    }
    for idx, it in enumerate(DEFAULT_ITEMS, start=1):
        tag = str(it["tag"])
        ad = it["adapter"]
        lora_req = LoRARequest(tag, idx, str(ad)) if ad else None
        payload["models"][tag] = eval_one(llm, tag, benches, lora_req, args.max_tokens)
        payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        OUT_SUMMARY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    print(f"[DONE] Route 4 Base Abilities ({len(payload['models'])} models) -> {OUT_SUMMARY}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
