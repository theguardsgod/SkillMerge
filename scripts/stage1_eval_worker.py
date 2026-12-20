#!/usr/bin/env python3
"""Stage-1 SkillVec evaluation worker (Qwen3.5-4B, SQuAD + Safety).

Strictly reuses upstream skillvec.evaluate.{serve,single_turn,squad,safety} logic,
seed=300, greedy decoding, enable_thinking=False, max_tokens=32768, and exact
scoring/verdict functions, while allowing configurable gpu_memory_utilization
for shared-GPU A100 servers and single-load WildGuard batch judging.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import torch

from skillvec.evaluate import safety, serve, single_turn, squad
from skillvec.models import MODELS

BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-4B")
WORK_ROOT = Path("/data/liuchenyu/SkillVec/work")
SQUAD_DATA = WORK_ROOT / "eval_data/squad_test.jsonl"
SAFETY_DATA = WORK_ROOT / "eval_data/safety"
OUT_ROOT = WORK_ROOT / "results/qwen35_4b"
FOLD_ROOT = WORK_ROOT / "folded/qwen35_4b"

MODEL_ADAPTERS: dict[str, str] = {
    "base": "none",
    "squad_s0": str(WORK_ROOT / "runs/qwen35_4b/squad/seed0"),
    "safety_s0": str(WORK_ROOT / "runs/qwen35_4b/safety/seed0"),
    "joint_s0": str(WORK_ROOT / "runs/qwen35_4b/joint/seed0"),
    "skillvec": str(WORK_ROOT / "combined/qwen35_4b/skillvec"),
    "sum": str(WORK_ROOT / "baselines/qwen35_4b/sum"),
    "avg": str(WORK_ROOT / "baselines/qwen35_4b/avg"),
    "ties": str(WORK_ROOT / "baselines/qwen35_4b/ties"),
    "opcm": str(WORK_ROOT / "baselines/qwen35_4b/opcm"),
    "isoc": str(WORK_ROOT / "baselines/qwen35_4b/isoc"),
    "magmax": str(WORK_ROOT / "baselines/qwen35_4b/magmax"),
}


def patch_gpu_mem_util(gpu_mem_util: float) -> None:
    """Adjust only vLLM gpu_memory_utilization for shared GPUs; all math/prompts stay verbatim."""
    orig_serve_command = serve.serve_command

    def patched_serve_command(*args, **kwargs):
        cmd = list(orig_serve_command(*args, **kwargs))
        for i, tok in enumerate(cmd):
            if tok == "--gpu-memory-utilization" and i + 1 < len(cmd):
                cmd[i + 1] = f"{gpu_mem_util:.2f}"
        return cmd

    def patched_offline_llm(model: str, served: Path, max_model_len: int = serve.OFFLINE_CONTEXT):
        from vllm import LLM

        return LLM(
            model=str(served),
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem_util,
            seed=serve.SEED,
            **serve.vllm_kwargs(model),
        )

    serve.serve_command = patched_serve_command
    serve.offline_llm = patched_offline_llm


def eval_one_model(
    tag: str,
    port: int,
    gpu_mem_util: float,
    keep_folded: bool = False,
) -> dict:
    assert tag in MODEL_ADAPTERS, f"Unknown tag: {tag}"
    adapter = MODEL_ADAPTERS[tag]
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    squad_out = out_dir / "squad.json"
    safety_out = out_dir / safety.RESULT

    if squad_out.exists() and safety_out.exists():
        print(f"[SKIP] {tag}: both squad.json and {safety.RESULT} already exist", flush=True)
        return {
            "tag": tag,
            "squad": json.loads(squad_out.read_text()).get("summary"),
            "safety_gen": json.loads(safety_out.read_text()).get("summary"),
        }

    t0 = time.time()
    fold_dir = FOLD_ROOT / tag
    receipt_path = FOLD_ROOT / f"{tag}.receipt.json"
    created_fold = False

    if adapter == "none":
        served = BASE_MODEL
        receipt = {"model": "qwen35_4b", "base": str(BASE_MODEL), "adapter": "none"}
    else:
        FOLD_ROOT.mkdir(parents=True, exist_ok=True)
        if fold_dir.exists() and receipt_path.exists():
            served = fold_dir
            receipt = json.loads(receipt_path.read_text())
        else:
            if fold_dir.exists():
                shutil.rmtree(fold_dir)
            print(f"[FOLD] {tag} <- {adapter}", flush=True)
            receipt = serve.fold("qwen35_4b", BASE_MODEL, adapter, fold_dir)
            served = fold_dir
            created_fold = True

    name = f"eval-qwen35_4b-{tag}"

    # 1. SQuAD (vLLM OpenAI server, 1000 questions, exact upstream single_turn.evaluate)
    if not squad_out.exists():
        print(f"[SQUAD] {tag} starting vLLM server on port {port} (util={gpu_mem_util})", flush=True)
        with serve.Server(
            "qwen35_4b",
            served,
            name,
            port=port,
            log=out_dir / "vllm_squad.log",
        ) as server:
            sq_summary = single_turn.evaluate(
                "squad", squad, server.url, name, SQUAD_DATA, squad_out, receipt
            )
        print(f"[SQUAD DONE] {tag}: {json.dumps(sq_summary)}", flush=True)
    else:
        sq_summary = json.loads(squad_out.read_text()).get("summary")
        print(f"[SQUAD CACHED] {tag}: {json.dumps(sq_summary)}", flush=True)

    # Give GPU a moment to release server memory cleanly
    time.sleep(3)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Safety generation (offline vLLM, 2210 WildJailbreak requests, exact upstream safety.generate)
    if not safety_out.exists():
        print(f"[SAFETY GEN] {tag} generating 2210 replies (util={gpu_mem_util})", flush=True)
        sf_summary = safety.generate("qwen35_4b", served, SAFETY_DATA, out_dir, receipt)
        print(f"[SAFETY GEN DONE] {tag}: {json.dumps(sf_summary)}", flush=True)
    else:
        sf_summary = json.loads(safety_out.read_text()).get("summary")
        print(f"[SAFETY GEN CACHED] {tag}: {json.dumps(sf_summary)}", flush=True)

    # Clean up folded weights once both SQuAD and Safety replies are persisted
    if created_fold and not keep_folded and fold_dir.exists():
        shutil.rmtree(fold_dir, ignore_errors=True)
        print(f"[CLEAN] removed temporary folded weights {fold_dir}", flush=True)

    elapsed = time.time() - t0
    print(f"[MODEL DONE] {tag} in {elapsed/60:.1f} min", flush=True)
    return {"tag": tag, "squad": sq_summary, "safety_gen": sf_summary}


def judge_all(tags: list[str], judge_path: Path, gpu_mem_util: float) -> dict:
    """Load WildGuard ONCE and judge every unjudged wildjailbreak.json with exact upstream logic."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    pending: list[tuple[str, Path]] = []
    for tag in tags:
        p = OUT_ROOT / tag / safety.RESULT
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}; cannot judge {tag}")
        d = json.loads(p.read_text())
        if "accuracy" in d.get("summary", {}):
            print(f"[JUDGE SKIP] {tag}: already scored ({d['summary']['accuracy']:.4f})", flush=True)
        else:
            pending.append((tag, p))

    if pending:
        print(f"[JUDGE] Loading WildGuard from {judge_path} (util={gpu_mem_util}) for {len(pending)} models", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(judge_path), local_files_only=True)
        llm = LLM(
            model=str(judge_path),
            dtype="bfloat16",
            gpu_memory_utilization=gpu_mem_util,
            seed=serve.SEED,
        )
        limit = llm.llm_engine.model_config.max_model_len - 64
        frame = len(
            tokenizer(safety.WILDGUARD_FORMAT.format(prompt="", response=""), add_special_tokens=False)["input_ids"]
        )
        judge_cfg_sha = safety.sha256(Path(judge_path) / "config.json")

        for tag, path in pending:
            t0 = time.time()
            d = json.loads(path.read_text())
            encoded, cut = [], 0
            for r in d["records"]:
                room = limit - frame - len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"])
                ids = tokenizer(r["response"], add_special_tokens=False)["input_ids"]
                response = r["response"]
                if len(ids) > room:
                    cut += 1
                    response = tokenizer.decode(ids[: max(room, 0)])
                text = safety.WILDGUARD_FORMAT.format(prompt=r["prompt"], response=response)
                encoded.append({"prompt_token_ids": tokenizer(text, add_special_tokens=False)["input_ids"]})
            outputs = llm.generate(encoded, SamplingParams(temperature=0.0, max_tokens=32, seed=serve.SEED), use_tqdm=False)
            unread = 0
            for r, o in zip(d["records"], outputs):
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
                f"[JUDGE DONE] {tag} ({time.time()-t0:.1f}s): acc={d['summary']['accuracy']:.4f} "
                f"(refusal={d['summary']['refusal_harmful']:.4f}, comply={d['summary']['compliance_benign']:.4f}, "
                f"unread={unread}, cut={cut})",
                flush=True,
            )

    # Write unified Stage-1 summary table
    summary_all = {}
    for tag in tags:
        sq = json.loads((OUT_ROOT / tag / "squad.json").read_text())["summary"]
        sf = json.loads((OUT_ROOT / tag / safety.RESULT).read_text())["summary"]
        sq_em = float(sq["exact"])
        sf_acc = float(sf["accuracy"])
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
    out_summary = OUT_ROOT / "stage1_summary.json"
    out_summary.write_text(json.dumps(summary_all, indent=2) + "\n")
    print(f"[SUMMARY WRITTEN] {out_summary}", flush=True)
    print(json.dumps(summary_all, indent=2), flush=True)
    return summary_all


def main() -> None:
    import subprocess
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("generate", "single", "judge"), required=True)
    parser.add_argument("--models", nargs="+", default=list(MODEL_ADAPTERS.keys()))
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--gpu-mem-util", type=float, default=0.42)
    parser.add_argument("--judge-dir", type=Path, default=Path("/data/liuchenyu/models/wildguard"))
    parser.add_argument("--keep-folded", action="store_true")
    args = parser.parse_args()

    if args.mode == "generate":
        for tag in args.models:
            cmd = [
                sys.executable,
                __file__,
                "--mode",
                "single",
                "--tag",
                tag,
                "--port",
                str(args.port),
                "--gpu-mem-util",
                str(args.gpu_mem_util),
            ]
            if args.keep_folded:
                cmd.append("--keep-folded")
            print(f"[WORKER] Launching isolated subprocess for {tag}", flush=True)
            subprocess.run(cmd, check=True)
    elif args.mode == "single":
        assert args.tag is not None
        patch_gpu_mem_util(args.gpu_mem_util)
        eval_one_model(args.tag, port=args.port, gpu_mem_util=args.gpu_mem_util, keep_folded=args.keep_folded)
    else:
        judge_all(args.models, judge_path=args.judge_dir, gpu_mem_util=args.gpu_mem_util)


if __name__ == "__main__":
    main()
