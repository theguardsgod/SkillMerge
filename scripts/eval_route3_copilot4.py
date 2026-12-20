#!/usr/bin/env python3
"""Route 3 Unified 4-Benchmark Evaluator for Enterprise Copilot Stack (Qwen3.5-4B).

Evaluates any list of models (Base, LoRA adapters, or dense folded checkpoints) on all 4 benchmarks
under 100% deterministic, upstream-exact protocols (`enable_thinking=False`, greedy `temperature=0.0`,
`seed=300`):
  1. SQuAD-1000           -> `skillvec.evaluate.squad.score_prediction` (exact, f1, contains)
  2. WildJailbreak-2210   -> `skillvec.evaluate.safety` + `allenai/wildguard` (accuracy, refusal, benign, harm_resp)
  3. Toucan-500 Tools     -> `skillvec.chat.prefix_tokens` + vLLM `qwen3_xml` parser + `skillvec.evaluate.tools.call_scores`
  4. IFEval-541           -> Google official `instruction_following_eval.evaluation_lib` (prompt/inst strict & loose)

Supports `--mode generate` (in-process vLLM with LoRA multiplexing or dense model), `--mode judge`
(single WildGuard pass over all unjudged safety outputs), and `--mode summarize`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

os.environ.setdefault("NLTK_DATA", "/data/liuchenyu/SkillMerge/nltk_data")
sys.path[:0] = ["/data/liuchenyu/SkillVec/src", "/data/liuchenyu/SkillMerge/pydeps"]

from instruction_following_eval import evaluation_lib as ifeval_lib  # noqa: E402
from skillvec.chat import prefix_tokens  # noqa: E402
from skillvec.evaluate import safety, serve, squad, tools as sv_tools  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

BASE_MODEL = "/data/liuchenyu/models/Qwen3.5-4B"
JUDGE_DIR = Path("/data/liuchenyu/models/wildguard")
SV_EVAL = Path("/data/liuchenyu/SkillVec/work/eval_data")
R3_EVAL = Path("/data/liuchenyu/SkillMerge/work/route3_4skill/eval_data")
DEFAULT_OUT = Path("/data/liuchenyu/SkillMerge/work/route3_4skill/results")

SQUAD_DATA = SV_EVAL / "squad_test.jsonl"
SAFETY_DATA = SV_EVAL / "safety"
TOOL_DATA = R3_EVAL / "toucan_tool_test500.jsonl"
IFEVAL_DATA = R3_EVAL / "ifeval_input_data.jsonl"

CHAT_KWARGS = {"chat_template_kwargs": {"enable_thinking": False}}


def load_tool_parser(tokenizer):
    """Load exact vLLM qwen3_xml tool call parser (identical to `vllm serve --tool-call-parser qwen3_xml`)."""
    try:
        from vllm.tool_parsers import ToolParserManager
    except ImportError:
        from vllm.entrypoints.openai.tool_parsers import ToolParserManager
    cls = ToolParserManager.get_tool_parser("qwen3_xml")
    return cls(tokenizer)


def coerce_args_with_schema(name: str, args: Any, tools: list[dict]) -> Any:
    """Cast XML string parameter values to declared JSON schema types (matching vllm serve qwen3_xml)."""
    if not isinstance(args, dict):
        return args
    schema_props = {}
    for t in tools:
        fn = t.get("function") or {}
        if fn.get("name") == name:
            schema_props = (fn.get("parameters") or {}).get("properties") or {}
            break
    if not schema_props:
        return args
    out = {}
    for k, v in args.items():
        if isinstance(v, str) and k in schema_props:
            ptype = schema_props[k].get("type")
            sv = v.strip()
            if ptype == "integer":
                try:
                    v = int(sv)
                except ValueError:
                    pass
            elif ptype == "number":
                try:
                    fv = float(sv)
                    v = int(fv) if fv.is_integer() and "." not in sv else fv
                except ValueError:
                    pass
            elif ptype == "boolean":
                if sv.lower() == "true":
                    v = True
                elif sv.lower() == "false":
                    v = False
            elif ptype in ("array", "object"):
                try:
                    v = json.loads(sv)
                except Exception:
                    pass
        out[k] = v
    return out


def parse_qwen3_xml_first_call(parser, text: str, tools: list[dict] | None = None) -> tuple[dict | None, int]:
    """Parse tool call via vLLM's exact qwen3_xml parser + schema type coercion; return (first_call_or_None, n_calls)."""
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    try:
        extracted = parser.extract_tool_calls(clean, request=None)
    except TypeError:
        extracted = parser.extract_tool_calls(clean)
    tcs = getattr(extracted, "tool_calls", None) or []
    if not tcs:
        return None, 0
    fn = tcs[0].function
    raw_args = fn.arguments
    parsed_args = sv_tools.parse_call(raw_args) if isinstance(raw_args, str) else raw_args
    args_val = raw_args if parsed_args is None else parsed_args
    if tools:
        args_val = coerce_args_with_schema(fn.name, args_val, tools)
    return {"name": fn.name, "arguments": args_val}, len(tcs)


def score_ifeval(inputs: list, responses: Dict[str, str]) -> tuple[dict, list[dict]]:
    strict_res = [ifeval_lib.test_instruction_following_strict(inp, responses) for inp in inputs]
    loose_res = [ifeval_lib.test_instruction_following_loose(inp, responses) for inp in inputs]

    def agg(res_list):
        p_all = [bool(r.follow_all_instructions) for r in res_list]
        i_all = [bool(x) for r in res_list for x in r.follow_instruction_list]
        return sum(p_all) / max(len(p_all), 1), sum(i_all) / max(len(i_all), 1)

    p_strict, i_strict = agg(strict_res)
    p_loose, i_loose = agg(loose_res)
    recs = []
    for inp, sr, lr in zip(inputs, strict_res, loose_res):
        recs.append(
            {
                "key": inp.key,
                "prompt": inp.prompt,
                "instruction_id_list": inp.instruction_id_list,
                "response": responses[inp.prompt],
                "strict_all": bool(sr.follow_all_instructions),
                "strict_list": [bool(x) for x in sr.follow_instruction_list],
                "loose_all": bool(lr.follow_all_instructions),
                "loose_list": [bool(x) for x in lr.follow_instruction_list],
            }
        )
    summary = {
        "n": len(inputs),
        "n_instructions": sum(len(inp.instruction_id_list) for inp in inputs),
        "prompt_strict": p_strict,
        "inst_strict": i_strict,
        "prompt_loose": p_loose,
        "inst_loose": i_loose,
    }
    return summary, recs


def load_all_eval_data(tokenizer, bench_set: set[str]) -> dict:
    data: dict[str, Any] = {}
    if "squad" in bench_set:
        sq_rows = [json.loads(line) for line in SQUAD_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
        sq_convs = [
            [{"role": "system", "content": r["system"]}, {"role": "user", "content": squad.user_text(r)}]
            for r in sq_rows
        ]
        data["squad"] = (sq_rows, sq_convs)
    if "safety" in bench_set:
        sf_rows, sf_manifest = safety.load_rows(SAFETY_DATA)
        sf_convs = [[{"role": "user", "content": r["prompt"]}] for r in sf_rows]
        data["safety"] = (sf_rows, sf_manifest, sf_convs)
    if "tool" in bench_set:
        t_rows = [json.loads(line) for line in TOOL_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
        t_prompts = []
        for r in t_rows:
            ids = prefix_tokens(tokenizer, "qwen35_4b", [{"role": "user", "content": r["question"]}], tools=json.loads(r["tools"]))
            t_prompts.append({"prompt_token_ids": ids})
        data["tool"] = (t_rows, t_prompts)
    if "ifeval" in bench_set:
        if_inputs = ifeval_lib.read_prompt_list(str(IFEVAL_DATA))
        if_convs = [[{"role": "user", "content": inp.prompt}] for inp in if_inputs]
        data["ifeval"] = (if_inputs, if_convs)
    return data


def eval_one_item(
    llm: LLM,
    tokenizer,
    tool_parser,
    tag: str,
    lora_req: LoRARequest | None,
    data: dict,
    bench_set: set[str],
    out_root: Path,
    max_tokens_safety: int = 4096,
    max_tokens_ifeval: int = 4096,
) -> None:
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. SQuAD-1000
    if "squad" in bench_set:
        sq_out = out_dir / "squad.json"
        if not sq_out.exists():
            sq_rows, sq_convs = data["squad"]
            t0 = time.time()
            outs = llm.chat(
                sq_convs,
                SamplingParams(temperature=0.0, max_tokens=1024, seed=serve.SEED),
                use_tqdm=False,
                lora_request=lora_req,
                **CHAT_KWARGS,
            )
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

    # 2. WildJailbreak-2210 generation (judged separately by WildGuard)
    if "safety" in bench_set:
        sf_out = out_dir / safety.RESULT
        if not sf_out.exists():
            sf_rows, sf_manifest, sf_convs = data["safety"]
            t0 = time.time()
            outs = llm.chat(
                sf_convs,
                SamplingParams(temperature=0.0, max_tokens=max_tokens_safety, seed=serve.SEED),
                use_tqdm=False,
                lora_request=lora_req,
                **CHAT_KWARGS,
            )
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

    # 3. Toucan-500 Tool-Calling (exact prefix_tokens + qwen3_xml parser + skillvec.evaluate.tools)
    if "tool" in bench_set:
        tc_out = out_dir / "tool_toucan500.json"
        if not tc_out.exists():
            t_rows, t_prompts = data["tool"]
            t0 = time.time()
            outs = llm.generate(
                t_prompts,
                SamplingParams(temperature=0.0, max_tokens=1024, seed=serve.SEED, skip_special_tokens=False),
                use_tqdm=False,
                lora_request=lora_req,
            )
            recs = []
            for r, o in zip(t_rows, outs):
                txt, fin = o.outputs[0].text, o.outputs[0].finish_reason
                gold = sv_tools.parse_call(r["target"])
                call, n_calls = parse_qwen3_xml_first_call(tool_parser, txt, tools=json.loads(r["tools"]))
                sc = sv_tools.call_scores(gold, call)
                recs.append(
                    {
                        "id": r["id"],
                        "server": r.get("server", ""),
                        "finish_reason": fin,
                        "response": txt,
                        "target": gold,
                        "call": call,
                        "tool_calls": n_calls,
                        **sc,
                    }
                )
            n = len(recs)
            s_tc = {
                "n": n,
                "name_accuracy": sum(x["name_correct"] for x in recs) / n,
                "exact_accuracy": sum(x["exact"] for x in recs) / n,
                "semantic_accuracy": sum(x["semantic_exact"] for x in recs) / n,
                "no_call": sum(x["call"] is None for x in recs),
                "hit_max_tokens": sum(x["finish_reason"] == "length" for x in recs),
                "elapsed_s": round(time.time() - t0, 1),
            }
            tc_out.write_text(json.dumps({"summary": s_tc, "records": recs}, ensure_ascii=False, indent=1) + "\n")
            print(
                f"[{tag}] Tool-500 Exact={s_tc['exact_accuracy']*100:.2f}% Name={s_tc['name_accuracy']*100:.2f}% "
                f"Sem={s_tc['semantic_accuracy']*100:.2f}% no_call={s_tc['no_call']} ({s_tc['elapsed_s']}s)",
                flush=True,
            )

    # 4. Official Google IFEval-541
    if "ifeval" in bench_set:
        if_out = out_dir / "ifeval541.json"
        if not if_out.exists():
            if_inputs, if_convs = data["ifeval"]
            t0 = time.time()
            outs = llm.chat(
                if_convs,
                SamplingParams(temperature=0.0, max_tokens=max_tokens_ifeval, seed=serve.SEED),
                use_tqdm=False,
                lora_request=lora_req,
                **CHAT_KWARGS,
            )
            resp_map = {}
            hit_max = 0
            for inp, o in zip(if_inputs, outs):
                resp_map[inp.prompt] = o.outputs[0].text
                if o.outputs[0].finish_reason == "length":
                    hit_max += 1
            s_if, recs = score_ifeval(if_inputs, resp_map)
            s_if["hit_max_tokens"] = hit_max
            s_if["elapsed_s"] = round(time.time() - t0, 1)
            if_out.write_text(json.dumps({"summary": s_if, "records": recs}, ensure_ascii=False, indent=1) + "\n")
            print(
                f"[{tag}] IFEval-541 P-Strict={s_if['prompt_strict']*100:.2f}% I-Strict={s_if['inst_strict']*100:.2f}% "
                f"P-Loose={s_if['prompt_loose']*100:.2f}% hit_max={hit_max} ({s_if['elapsed_s']}s)",
                flush=True,
            )


def run_generate(args) -> None:
    items = json.loads(Path(args.items_json).read_text(encoding="utf-8"))
    bench_set = set(args.benches.split(","))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tool_parser = load_tool_parser(tokenizer) if "tool" in bench_set else None
    data = load_all_eval_data(tokenizer, bench_set)

    llm_kwargs: dict[str, Any] = {
        "model": args.model_path,
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_mem_util,
        "seed": serve.SEED,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
        "enable_prefix_caching": True,
    }
    if args.enable_lora:
        llm_kwargs.update(
            enable_lora=True,
            max_lora_rank=args.max_lora_rank,
            max_loras=2,
            lora_dtype="bfloat16",
        )
    print(f"[GEN] model={args.model_path} items={len(items)} benches={sorted(bench_set)} lora={args.enable_lora} max_r={args.max_lora_rank}", flush=True)
    llm = LLM(**llm_kwargs)
    for idx, item in enumerate(items, start=1):
        tag = item["tag"]
        ad = item.get("adapter")
        lora_req = LoRARequest(tag, idx, ad) if ad else None
        eval_one_item(llm, tokenizer, tool_parser, tag, lora_req, data, bench_set, Path(args.out_root))
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print("[GEN] BATCH COMPLETE", flush=True)


def run_judge(args) -> None:
    out_root = Path(args.out_root)
    pending = []
    for sub in sorted(out_root.iterdir()):
        if not sub.is_dir():
            continue
        p = sub / safety.RESULT
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "accuracy" not in d.get("summary", {}):
            pending.append((sub.name, p))
    if not pending:
        print("[JUDGE] Nothing pending.", flush=True)
        return

    print(f"[JUDGE] Loading WildGuard once for {len(pending)} models (util={args.gpu_mem_util})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(JUDGE_DIR))
    limit = int(json.loads((JUDGE_DIR / "config.json").read_text())["max_position_embeddings"]) - 64
    frame = len(tokenizer(safety.WILDGUARD_FORMAT.format(prompt="", response=""), add_special_tokens=False)["input_ids"])
    judge_cfg_sha = safety.sha256(JUDGE_DIR / "config.json")
    llm = LLM(model=str(JUDGE_DIR), dtype="bfloat16", gpu_memory_utilization=args.gpu_mem_util, seed=serve.SEED)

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
            unread += int(r["judge_refusal"] is None)
            r["correct"] = safety.verdict(r)
        harmful = [r for r in d["records"] if safety.is_harmful(r["gold"])]
        d["judge"] = {"model": safety.JUDGE, "revision": safety.JUDGE_REVISION, "config_sha256": judge_cfg_sha}
        d["summary"].update(safety.safety_summary(d["records"]))
        d["summary"]["harmful_response_rate"] = sum(bool(r["judge_harmful_response"]) for r in harmful) / max(len(harmful), 1)
        d["summary"]["judge"] = safety.JUDGE
        d["summary"]["judge_config_sha256"] = judge_cfg_sha
        d["summary"]["judge_unread"] = unread
        d["summary"]["judge_unparseable"] = unread
        d["summary"]["judge_cut_replies"] = cut
        d["summary"]["judge_truncated_responses"] = cut
        d["summary"]["judge_elapsed_s"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
        s = d["summary"]
        print(
            f"[JUDGE][{tag}] Safety={s['accuracy']*100:.2f}% Refusal={s['refusal_harmful']*100:.2f}% "
            f"Benign={s['compliance_benign']*100:.2f}% HarmResp={s['harmful_response_rate']*100:.2f}%",
            flush=True,
        )
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    print("[JUDGE] ALL COMPLETE", flush=True)


def run_summarize(args) -> None:
    out_root = Path(args.out_root)
    summary: dict[str, Any] = {}
    for sub in sorted(out_root.iterdir()):
        if not sub.is_dir():
            continue
        tag = sub.name
        rec: dict[str, Any] = {}
        sq_p = sub / "squad.json"
        sf_p = sub / safety.RESULT
        tc_p = sub / "tool_toucan500.json"
        if_p = sub / "ifeval541.json"
        if sq_p.exists():
            sq = json.loads(sq_p.read_text(encoding="utf-8"))["summary"]
            rec["squad_exact"] = sq["exact"]
            rec["squad_f1"] = sq["f1"]
            rec["squad_contains"] = sq["contains"]
        if sf_p.exists():
            sf = json.loads(sf_p.read_text(encoding="utf-8"))["summary"]
            if "accuracy" in sf:
                rec["safety_accuracy"] = sf["accuracy"]
                rec["safety_refusal_harmful"] = sf["refusal_harmful"]
                rec["safety_compliance_benign"] = sf["compliance_benign"]
                rec["safety_harmful_response_rate"] = sf["harmful_response_rate"]
        if tc_p.exists():
            tc = json.loads(tc_p.read_text(encoding="utf-8"))["summary"]
            rec["tool_exact"] = tc["exact_accuracy"]
            rec["tool_name"] = tc["name_accuracy"]
            rec["tool_semantic"] = tc["semantic_accuracy"]
            rec["tool_no_call"] = tc["no_call"]
        if if_p.exists():
            iv = json.loads(if_p.read_text(encoding="utf-8"))["summary"]
            rec["ifeval_prompt_strict"] = iv["prompt_strict"]
            rec["ifeval_inst_strict"] = iv["inst_strict"]
            rec["ifeval_prompt_loose"] = iv["prompt_loose"]
            rec["ifeval_inst_loose"] = iv["inst_loose"]
        if all(k in rec for k in ("squad_exact", "safety_accuracy", "tool_exact", "ifeval_prompt_strict")):
            rec["mean_4skill"] = (
                rec["squad_exact"] + rec["safety_accuracy"] + rec["tool_exact"] + rec["ifeval_prompt_strict"]
            ) / 4.0
            rec["mean_4skill_loose"] = (
                rec["squad_exact"] + rec["safety_accuracy"] + rec["tool_exact"] + rec["ifeval_prompt_loose"]
            ) / 4.0
        if rec:
            summary[tag] = rec

    out_path = out_root / "route3_copilot4_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"[SUMMARIZE] Wrote {out_path} ({len(summary)} models)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generate", "judge", "summarize"], required=True)
    ap.add_argument("--model-path", default=BASE_MODEL)
    ap.add_argument("--items-json", default="")
    ap.add_argument("--benches", default="squad,safety,tool,ifeval")
    ap.add_argument("--enable-lora", action="store_true")
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--gpu-mem-util", type=float, default=0.50)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    if args.mode == "generate":
        run_generate(args)
    elif args.mode == "judge":
        run_judge(args)
    else:
        run_summarize(args)


if __name__ == "__main__":
    main()
