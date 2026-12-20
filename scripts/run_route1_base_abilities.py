#!/usr/bin/env python3
"""Route 1: Zero-retraining Base-Ability Preservation Evaluation on Qwen3.5-9B ALFWorld 5-in-1 models.

Strictly reuses upstream `skillvec.evaluate.{mgsm, global_mmlu, mmlu_pro}` prompts, frozen datasets
(SHA256-verified), exact answer parsers/scorers, greedy decoding (temperature=0.0, seed=300), and
non-thinking chat template (`enable_thinking=False`), while serving multiple LoRA adapters inside
one `vllm.LLM(..., enable_lora=True)` engine per GPU to avoid 10x dense weight folding.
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

DATA_ROOT = Path("/data/liuchenyu/SkillMerge/work/eval_data")
OUT_ROOT = Path("/data/liuchenyu/SkillMerge/work/results/route1")

CHAT_KWARGS = {"chat_template_kwargs": {"enable_thinking": False}}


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


def eval_benchmarks_on_llm(
    llm: LLM,
    tag: str,
    benches: dict,
    lora_req: LoRARequest | None,
    max_tokens: int,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=300)
    summary: dict = {"tag": tag}

    # 1. MGSM (250)
    fp_mgsm = out_dir / mgsm.RESULT
    if fp_mgsm.exists():
        summary["mgsm"] = json.loads(fp_mgsm.read_text())["summary"]
    else:
        t0 = time.time()
        outs = llm.chat(
            benches["mgsm"]["convs"],
            sp,
            use_tqdm=False,
            lora_request=lora_req,
            **CHAT_KWARGS,
        )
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
    print(f"[{tag}] MGSM: {summary['mgsm']['accuracy']*100:.2f}% (hit_max={summary['mgsm']['hit_max_tokens']})", flush=True)

    # 2. Global-MMLU-Lite (400)
    fp_gm = out_dir / global_mmlu.RESULT
    if fp_gm.exists():
        summary["global_mmlu"] = json.loads(fp_gm.read_text())["summary"]
    else:
        t0 = time.time()
        outs = llm.chat(
            benches["global_mmlu"]["convs"],
            sp,
            use_tqdm=False,
            lora_request=lora_req,
            **CHAT_KWARGS,
        )
        recs = []
        for row, conv, o in zip(benches["global_mmlu"]["rows"], benches["global_mmlu"]["convs"], outs):
            text, finish = o.outputs[0].text, o.outputs[0].finish_reason
            extracted = global_mmlu.extract(text)
            recs.append(
                {
                    "sample_id": row["sample_id"],
                    "subject": row["subject"],
                    "culture": row["cultural_sensitivity_label"],
                    "answer": row["answer"],
                    "extracted": extracted,
                    "correct": extracted == row["answer"],
                    "finish_reason": finish,
                    "response": text,
                }
            )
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
    print(f"[{tag}] Global-MMLU: {summary['global_mmlu']['accuracy']*100:.2f}% (hit_max={summary['global_mmlu']['hit_max_tokens']})", flush=True)

    # 3. MMLU-Pro (1,400)
    fp_mp = out_dir / mmlu_pro.RESULT
    if fp_mp.exists():
        summary["mmlu_pro"] = json.loads(fp_mp.read_text())["summary"]
    else:
        t0 = time.time()
        outs = llm.chat(
            benches["mmlu_pro"]["convs"],
            sp,
            use_tqdm=False,
            lora_request=lora_req,
            **CHAT_KWARGS,
        )
        recs = []
        for row, o in zip(benches["mmlu_pro"]["rows"], outs):
            text, finish = o.outputs[0].text, o.outputs[0].finish_reason
            extracted = mmlu_pro.extract(text)
            recs.append(
                {
                    "question_id": row["question_id"],
                    "category": row["category"],
                    "answer": row["answer"],
                    "extracted": extracted,
                    "correct": extracted == row["answer"],
                    "finish_reason": finish,
                    "response": text,
                }
            )
        s = {
            "n": len(recs),
            "accuracy": sum(r["correct"] for r in recs) / len(recs),
            "no_answer": sum(r["extracted"] is None for r in recs),
            "hit_max_tokens": sum(r["finish_reason"] == "length" for r in recs),
            "elapsed_s": round(time.time() - t0, 1),
        }
        fp_mp.write_text(json.dumps({"summary": s, "records": recs}, ensure_ascii=False, indent=1) + "\n")
        summary["mmlu_pro"] = s
    print(f"[{tag}] MMLU-Pro: {summary['mmlu_pro']['accuracy']*100:.2f}% (hit_max={summary['mmlu_pro']['hit_max_tokens']})", flush=True)

    summary["mean_3bench"] = (
        summary["mgsm"]["accuracy"] + summary["global_mmlu"]["accuracy"] + summary["mmlu_pro"]["accuracy"]
    ) / 3.0
    print(f"[{tag}] === Mean 3-Bench: {summary['mean_3bench']*100:.2f}% ===", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--mode", choices=["lora", "dense"], required=True)
    ap.add_argument("--items-json", required=True, help="JSON list of {tag, adapter_path} (adapter_path='none' for base)")
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.50)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    args = ap.parse_args()

    items: List[Dict[str, str]] = json.loads(Path(args.items_json).read_text(encoding="utf-8"))
    benches = load_benchmarks()
    print(
        f"Loaded benchmarks: MGSM={len(benches['mgsm']['rows'])}, "
        f"Global-MMLU={len(benches['global_mmlu']['rows'])}, MMLU-Pro={len(benches['mmlu_pro']['rows'])}",
        flush=True,
    )

    llm_kwargs = dict(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        seed=300,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=True,
    )
    if args.mode == "lora":
        llm_kwargs.update(
            enable_lora=True,
            max_lora_rank=args.max_lora_rank,
            max_loras=2,
            lora_dtype="bfloat16",
        )

    llm = LLM(**llm_kwargs)
    results: Dict[str, dict] = {}
    for idx, it in enumerate(items, start=1):
        tag = it["tag"]
        ap_str = it.get("adapter_path", "none")
        lora_req = None if (args.mode == "dense" or ap_str == "none") else LoRARequest(tag, idx, ap_str)
        results[tag] = eval_benchmarks_on_llm(llm, tag, benches, lora_req, args.max_tokens, OUT_ROOT / tag)

    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"ROUTE1_BATCH_OK -> {args.out_summary}", flush=True)
    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
