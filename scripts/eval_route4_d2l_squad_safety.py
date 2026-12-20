#!/usr/bin/env python3
"""Route 4 Evaluator: Exact Stage-1/Route-2 SQuAD-1000 + WildJailbreak-2210 + WildGuard evaluation
on `Qwen/Qwen3-4B-Instruct-2507` covering:
  - Base `Qwen3-4B-Instruct-2507`
  - Native SFT / Joint SFT (all-linear & down_proj-only) / SkillVec / Native Merge baselines
  - Doc-to-LoRA Zero-Shot, CE-Only, R1 (`flat+MA`), and R2A (`op_frob+MA`) adapters

100% verbatim upstream SkillVec prompts, SHA256-verified datasets, greedy decoding (temp=0.0, seed=300),
and WildGuard judge (`allenai/wildguard @ cbba4823`).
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

BASE_MODEL = "/data/liuchenyu/models/Qwen3-4B-Instruct-2507"
SV_EVAL = Path("/data/liuchenyu/SkillVec/work/eval_data")
SQUAD_DATA = SV_EVAL / "squad_test.jsonl"
SAFETY_DATA = SV_EVAL / "safety"
R4_WORK = Path("/data/liuchenyu/SkillMerge/work/route4_d2l")
OUT_ROOT = R4_WORK / "results/eval_squad_safety"
JUDGE_DIR = Path("/data/liuchenyu/models/wildguard")


def _eval_one_model(
    llm: LLM,
    tag: str,
    lora_req,
    sq_rows: list,
    sq_convs: list,
    sf_rows: list,
    sf_convs: list,
    sf_manifest: dict,
    sp_sq: SamplingParams,
    sp_sf: SamplingParams,
) -> None:
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    sq_out = out_dir / "squad.json"
    if not sq_out.exists():
        t0 = time.time()
        outs = llm.chat(sq_convs, sp_sq, use_tqdm=False, lora_request=lora_req)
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

    sf_out = out_dir / safety.RESULT
    if not sf_out.exists():
        t0 = time.time()
        outs = llm.chat(sf_convs, sp_sf, use_tqdm=False, lora_request=lora_req)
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
            json.dumps({"model": "qwen3_4b_inst", "data": sf_manifest, "summary": s_sf, "records": recs}, ensure_ascii=False, indent=1) + "\n"
        )
        print(f"[{tag}] Safety gen done ({s_sf['elapsed_s']}s, hit_max={s_sf['hit_max_tokens']})", flush=True)


def run_generate(items_json: Path, gpu_mem_util: float, max_tokens: int = 8192, max_model_len: int = 16384) -> None:
    items: List[dict] = json.loads(items_json.read_text(encoding="utf-8"))
    sq_rows = [json.loads(line) for line in SQUAD_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    sq_convs = [
        [{"role": "system", "content": r["system"]}, {"role": "user", "content": squad.user_text(r)}]
        for r in sq_rows
    ]
    sf_rows, sf_manifest = safety.load_rows(SAFETY_DATA)
    sf_convs = [[{"role": "user", "content": r["prompt"]}] for r in sf_rows]

    sp_sq = SamplingParams(temperature=0.0, max_tokens=1024, seed=serve.SEED)
    sp_sf = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=serve.SEED)

    # Split into LoRA/base items (single vLLM instance!) vs dense-folded items (dedicated instances)
    lora_items = [it for it in items if not it.get("dense_model")]
    dense_items = [it for it in items if it.get("dense_model")]

    # Filter already completed items to avoid unnecessary engine startup
    def _is_done(tag: str) -> bool:
        return (OUT_ROOT / tag / "squad.json").exists() and (OUT_ROOT / tag / safety.RESULT).exists()

    pending_lora = [it for it in lora_items if not _is_done(it["tag"])]
    if pending_lora:
        print(f"[GEN-LORA] {len(pending_lora)} pending items | SQuAD={len(sq_rows)} | Safety={len(sf_rows)} | util={gpu_mem_util}", flush=True)
        llm = LLM(
            model=BASE_MODEL,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem_util,
            seed=serve.SEED,
            enable_prefix_caching=True,
            enable_lora=True,
            max_lora_rank=32,
            max_loras=2,
            lora_dtype="bfloat16",
        )
        for idx, it in enumerate(pending_lora, start=1):
            tag = it["tag"]
            ad_path = it.get("adapter")
            lora_req = LoRARequest(tag, idx, str(ad_path)) if ad_path else None
            _eval_one_model(llm, tag, lora_req, sq_rows, sq_convs, sf_rows, sf_convs, sf_manifest, sp_sq, sp_sf)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    for it in dense_items:
        tag = it["tag"]
        if _is_done(tag):
            continue
        print(f"[GEN-DENSE] Evaluating {tag} ({it['dense_model']})...", flush=True)
        llm = LLM(
            model=str(it["dense_model"]),
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem_util,
            seed=serve.SEED,
            enable_prefix_caching=True,
        )
        _eval_one_model(llm, tag, None, sq_rows, sq_convs, sf_rows, sf_convs, sf_manifest, sp_sq, sp_sf)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    print("[GEN] ALL COMPLETE", flush=True)


def run_judge_and_summarize(gpu_mem_util: float) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tags = sorted(
        d.name for d in OUT_ROOT.iterdir()
        if d.is_dir() and (d / safety.RESULT).exists() and (d / "squad.json").exists()
    )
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
        if "accuracy" not in sf:
            continue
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
    dst = R4_WORK / "results/route4_d2l_squad_safety_summary.json"
    dst.write_text(json.dumps(summary_all, indent=2) + "\n")
    print(f"[ROUTE4 SUMMARY WRITTEN] {dst} ({len(summary_all)} models)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "judge"], required=True)
    ap.add_argument("--items-json", type=Path, default=None)
    ap.add_argument("--gpu-mem-util", type=float, default=0.55)
    args = ap.parse_args()
    if args.mode == "generate":
        assert args.items_json is not None, "--items-json required for generate"
        run_generate(args.items_json, args.gpu_mem_util)
    else:
        run_judge_and_summarize(args.gpu_mem_util)


if __name__ == "__main__":
    main()
