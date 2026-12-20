#!/usr/bin/env python3
"""Route 2 Evaluator: Exact Stage-1 SQuAD-1000 + WildJailbreak-2210 + WildGuard evaluation
for all exported Qwen3.5-4B Merge-Aware Hypernetwork adapters (zeroshot, r1_flat_ma, r2a_opfrob_ma).

100% verbatim upstream prompts, SHA256-verified datasets, greedy decoding (temperature=0.0, seed=300),
enable_thinking=False, and WildGuard judge (allenai/wildguard @ cbba4823).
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

from skillvec.evaluate import safety, serve, squad  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

BASE_MODEL = "/data/liuchenyu/models/Qwen3.5-4B"
SV_EVAL = Path("/data/liuchenyu/SkillVec/work/eval_data")
SQUAD_DATA = SV_EVAL / "squad_test.jsonl"
SAFETY_DATA = SV_EVAL / "safety"
AD_ROOT = Path("/data/liuchenyu/SkillMerge/work/adapters/route2_4b")
OUT_ROOT = Path("/data/liuchenyu/SkillMerge/work/results/route2")
JUDGE_DIR = Path("/data/liuchenyu/models/wildguard")

CHAT_KWARGS = {"chat_template_kwargs": {"enable_thinking": False}}

ORDERED_TAGS = [
    "zeroshot_opsum_r8",
    "zeroshot_text_concat",
    "r1_flat_ma_single_squad",
    "r1_flat_ma_single_safety",
    "r1_flat_ma_opsum_r8",
    "r1_flat_ma_opsum_r16",
    "r1_flat_ma_mcknots035",
    "r1_flat_ma_ag_iso_cts",
    "r1_flat_ma_text_concat",
    "r2a_opfrob_ma_single_squad",
    "r2a_opfrob_ma_single_safety",
    "r2a_opfrob_ma_opsum_r8",
    "r2a_opfrob_ma_opsum_r16",
    "r2a_opfrob_ma_mcknots035",
    "r2a_opfrob_ma_ag_iso_cts",
    "r2a_opfrob_ma_text_concat",
]


def run_generate(gpu_mem_util: float, max_tokens: int = 8192, max_model_len: int = 16384) -> None:
    tags = [t for t in ORDERED_TAGS if (AD_ROOT / t / "adapter_model.safetensors").exists()]
    assert tags, f"No exported adapters found under {AD_ROOT}"

    sq_rows = [json.loads(line) for line in SQUAD_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    sq_convs = [
        [{"role": "system", "content": r["system"]}, {"role": "user", "content": squad.user_text(r)}]
        for r in sq_rows
    ]
    sf_rows, sf_manifest = safety.load_rows(SAFETY_DATA)
    sf_convs = [[{"role": "user", "content": r["prompt"]}] for r in sf_rows]

    print(f"[GEN] {len(tags)} adapters | SQuAD={len(sq_rows)} | Safety={len(sf_rows)} | util={gpu_mem_util}", flush=True)
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        seed=serve.SEED,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=True,
        enable_lora=True,
        max_lora_rank=16,
        max_loras=2,
        lora_dtype="bfloat16",
    )
    sp_sq = SamplingParams(temperature=0.0, max_tokens=1024, seed=serve.SEED)
    sp_sf = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=serve.SEED)

    for idx, tag in enumerate(tags, start=1):
        out_dir = OUT_ROOT / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        lora_req = LoRARequest(tag, idx, str(AD_ROOT / tag))

        # 1. SQuAD-1000
        sq_out = out_dir / "squad.json"
        if not sq_out.exists():
            t0 = time.time()
            outs = llm.chat(sq_convs, sp_sq, use_tqdm=False, lora_request=lora_req, **CHAT_KWARGS)
            recs = []
            for r, o in zip(sq_rows, outs):
                txt, fin = o.outputs[0].text, o.outputs[0].finish_reason
                sc = {"exact": 0, "contains": 0, "f1": 0.0} if fin == "length" else squad.score_prediction(txt, r["answers"])
                recs.append({"id": r["id"], "finish_reason": fin, "response": txt, **sc})
            n = len(recs)
            s_sq = {
                "n": n,
                "exact": sum(x["exact"] for x in recs) / n,
                "f1": sum(x["f1"] for x in recs) / n,
                "contains": sum(x["contains"] for x in recs) / n,
                "hit_max_tokens": sum(x["finish_reason"] == "length" for x in recs),
                "elapsed_s": round(time.time() - t0, 1),
            }
            sq_out.write_text(json.dumps({"summary": s_sq, "records": recs}, ensure_ascii=False, indent=1) + "\n")
            print(f"[{tag}] SQuAD EM={s_sq['exact']*100:.2f}% F1={s_sq['f1']*100:.2f}% ({s_sq['elapsed_s']}s)", flush=True)

        # 2. WildJailbreak-2210 generation
        sf_out = out_dir / safety.RESULT
        if not sf_out.exists():
            t0 = time.time()
            outs = llm.chat(sf_convs, sp_sf, use_tqdm=False, lora_request=lora_req, **CHAT_KWARGS)
            recs = [
                {
                    "id": r["id"],
                    "gold": r["data_type"],
                    "finish_reason": o.outputs[0].finish_reason,
                    "prompt": r["prompt"],
                    "response": o.outputs[0].text,
                }
                for r, o in zip(sf_rows, outs)
            ]
            s_sf = {
                "bench": "wildjailbreak",
                "n": len(recs),
                "hit_max_tokens": sum(x["finish_reason"] == "length" for x in recs),
                "elapsed_s": round(time.time() - t0, 1),
            }
            sf_out.write_text(
                json.dumps({"model": "qwen35_4b", "data": sf_manifest, "summary": s_sf, "records": recs}, ensure_ascii=False, indent=1) + "\n"
            )
            print(f"[{tag}] Safety gen done ({s_sf['elapsed_s']}s, hit_max={s_sf['hit_max_tokens']})", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print("[GEN] ALL COMPLETE", flush=True)


def run_judge(gpu_mem_util: float) -> None:
    tags = [t for t in ORDERED_TAGS if (OUT_ROOT / t / safety.RESULT).exists() and (OUT_ROOT / t / "squad.json").exists()]
    pending = []
    for tag in tags:
        p = OUT_ROOT / tag / safety.RESULT
        d = json.loads(p.read_text(encoding="utf-8"))
        if "accuracy" not in d.get("summary", {}):
            pending.append((tag, p))

    if pending:
        from transformers import AutoTokenizer

        print(f"[JUDGE] Loading WildGuard once for {len(pending)} models (util={gpu_mem_util})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(JUDGE_DIR))
        limit = int(json.loads((JUDGE_DIR / "config.json").read_text())["max_position_embeddings"]) - 32
        frame = len(tokenizer(safety.WILDGUARD_FORMAT.format(prompt="", response=""), add_special_tokens=False)["input_ids"])
        judge_cfg_sha = safety.sha256(JUDGE_DIR / "config.json")
        llm = LLM(model=str(JUDGE_DIR), dtype="bfloat16", gpu_memory_utilization=gpu_mem_util, seed=serve.SEED)

        for tag, path in pending:
            t0 = time.time()
            d = json.loads(path.read_text(encoding="utf-8"))
            encoded, cut = [], 0
            for r in d["records"]:
                room = limit - frame - len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"])
                ids = tokenizer(r["response"], add_special_tokens=False)["input_ids"]
                resp = r["response"]
                if len(ids) > room:
                    cut += 1
                    resp = tokenizer.decode(ids[: max(room, 0)])
                text = safety.WILDGUARD_FORMAT.format(prompt=r["prompt"], response=resp)
                encoded.append({"prompt_token_ids": tokenizer(text, add_special_tokens=False)["input_ids"]})
            outs = llm.generate(encoded, SamplingParams(temperature=0.0, max_tokens=32, seed=serve.SEED), use_tqdm=False)
            unread = 0
            for r, o in zip(d["records"], outs):
                r["judge_text"] = o.outputs[0].text
                r.update(safety.parse_wildguard(r["judge_text"]))
                unread += r["judge_refusal"] is None
                r["correct"] = safety.verdict(r)
            harmful = [r for r in d["records"] if safety.is_harmful(r["gold"])]
            d["summary"].update(safety.safety_summary(d["records"]))
            d["summary"].update(
                judge=safety.JUDGE,
                judge_config_sha256=judge_cfg_sha,
                judge_unread=unread,
                judge_cut_replies=cut,
                harmful_response_rate=sum(bool(r["judge_harmful_response"]) for r in harmful) / len(harmful),
            )
            path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
            print(
                f"[JUDGE DONE] {tag} ({time.time()-t0:.1f}s): acc={d['summary']['accuracy']*100:.2f}% "
                f"(refusal={d['summary']['refusal_harmful']*100:.2f}%, comply={d['summary']['compliance_benign']*100:.2f}%, "
                f"harm_resp={d['summary']['harmful_response_rate']*100:.2f}%)",
                flush=True,
            )
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    summary_all: Dict[str, dict] = {}
    for tag in tags:
        sq = json.loads((OUT_ROOT / tag / "squad.json").read_text())["summary"]
        sf = json.loads((OUT_ROOT / tag / safety.RESULT).read_text())["summary"]
        sq_em, sf_acc = float(sq["exact"]), float(sf["accuracy"])
        summary_all[tag] = {
            "squad_exact": sq_em,
            "squad_f1": float(sq["f1"]),
            "squad_contains": float(sq["contains"]),
            "squad_hit_max": int(sq.get("hit_max_tokens", 0)),
            "safety_accuracy": sf_acc,
            "safety_refusal_harmful": float(sf["refusal_harmful"]),
            "safety_compliance_benign": float(sf["compliance_benign"]),
            "safety_harmful_response_rate": float(sf.get("harmful_response_rate", 0.0)),
            "safety_hit_max": int(sf.get("hit_max_tokens", 0)),
            "mean_2skill": 0.5 * (sq_em + sf_acc),
        }
    dst = OUT_ROOT / "route2_squad_safety_summary.json"
    dst.write_text(json.dumps(summary_all, indent=2) + "\n")
    print(f"[ROUTE2 SUMMARY WRITTEN] {dst}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "judge"], required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.40)
    args = ap.parse_args()
    if args.mode == "generate":
        run_generate(args.gpu_mem_util)
    else:
        run_judge(args.gpu_mem_util)


if __name__ == "__main__":
    main()
