#!/usr/bin/env python3
"""Route 3 Step 1 (v2.5): Thinking -> Non-Thinking Self-Distillation on Failed Clean IF Prompts.

Strictly leak-free (0% test overlap, zero external teacher):
  1. Loads the 1,627 clean prompts from `${R3_WORK}/clean_if_v2/verified_rollouts.jsonl` where
     Base Qwen3.5-4B (enable_thinking=False) failed all 9 rollouts (0/9).
  2. Runs Base Qwen3.5-4B with native `enable_thinking=True` (Best-of-N, max_tokens=4096) so the
     model reasons/counts constraints explicitly inside `<think>...</think>`.
  3. Strips `<think>...</think>` cleanly, keeps ONLY final answers passing 100% of official Google
     `instruction_following_eval` strict checkers (with deterministic langdetect seed=0) and fitting
     within `MAX_TRAIN_TOKENS=1536` in non-thinking format.
  4. Combines Tier 1 (thinking_recovery) + Tier 2 (hard_recovery_best_of_n from v2) + Tier 3
     (multi-constraint k=3, k=2 greedy_pass from v2) into exact 3,800 train / 200 val:
       - `${R3_WORK}/conversations_v25_clean_if/ifeval/`
       - `${R3_WORK}/tokenized_v25_clean_if/qwen35_4b/ifeval/`
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_clean_if_data as base_if  # noqa: E402
from skillvec.chat import canonical_messages, decision_tokens  # noqa: E402
from skillvec.data import conversation, normalized, sha256, split_by_group, write as write_conv  # noqa: E402
from skillvec.examples import build as sv_build  # noqa: E402
from skillvec.models import load_tokenizer  # noqa: E402

R3_WORK = base_if.R3_WORK
V2_WORK = R3_WORK / "clean_if_v2"
V25_WORK = R3_WORK / "clean_if_v25"
CONV_V25 = R3_WORK / "conversations_v25_clean_if" / "ifeval"
TOK_V25 = R3_WORK / "tokenized_v25_clean_if" / "qwen35_4b" / "ifeval"

PREAMBLE_RE = re.compile(
    r"^(sure|certainly|of course|here is|here's|here are|absolutely|great|happy to|below is|alright|okay)",
    re.IGNORECASE,
)


def strip_thinking(raw_text: str) -> Optional[str]:
    """Extract clean final answer after `</think>`; reject unfinished thinking or leaked tags."""
    if not raw_text or "</think>" not in raw_text:
        return None
    final_ans = raw_text.rsplit("</think>", 1)[1].strip()
    if not final_ans or "<think>" in final_ans or "</think>" in final_ans:
        return None
    return final_ans


def is_refusal_start(txt: str) -> bool:
    return bool(re.search(r"^(i'?m sorry|i cannot|i can't|as an ai|i apologize,?\s+but i cannot)", txt.lower()[:120]))


def cmd_think_gen(args) -> None:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    V25_WORK.mkdir(parents=True, exist_ok=True)
    v2_rollouts = V2_WORK / "verified_rollouts.jsonl"
    assert v2_rollouts.is_file(), f"Missing {v2_rollouts}"

    all_v2 = [json.loads(l) for l in v2_rollouts.read_text(encoding="utf-8").splitlines() if l.strip()]
    targets = [r for r in all_v2 if r["chosen_source"] == "all_failed"]
    # Sort hard k=3, k=2 first for deterministic chunking
    targets.sort(key=lambda r: (-r["n_constraints"], r["hash"]))
    print(
        f"[THINK-GEN] Loaded {len(targets)} non-thinking 0/9 failed prompts "
        f"(k_dist={dict(sorted(Counter(r['n_constraints'] for r in targets).items()))}) "
        f"| N={args.n_samples}, temp={args.temp}, max_tokens={args.max_gen_tokens}",
        flush=True,
    )

    out_jsonl = V25_WORK / "thinking_rollouts.jsonl"
    done_ids = set()
    if out_jsonl.is_file() and not args.overwrite:
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
        print(f"[THINK-GEN] Resuming: {len(done_ids)} already processed", flush=True)

    todo = [r for r in targets if r["id"] not in done_ids]
    if not todo:
        print("[THINK-GEN] All prompts already processed!", flush=True)
        return

    tokenizer = load_tokenizer(str(base_if.BASE_MODEL), "qwen35_4b", local_files_only=True)
    llm = LLM(
        model=str(base_if.BASE_MODEL),
        dtype="bfloat16",
        gpu_memory_utilization=float(args.gpu_mem_util),
        max_model_len=int(args.max_model_len),
        seed=int(args.seed),
    )
    sp = SamplingParams(
        n=int(args.n_samples),
        temperature=float(args.temp),
        top_p=float(args.top_p),
        max_tokens=int(args.max_gen_tokens),
        seed=int(args.seed) + 5000,
    )

    chunk_sz = int(args.chunk_size)
    stats = Counter()
    mode = "a" if (out_jsonl.is_file() and not args.overwrite) else "w"
    with out_jsonl.open(mode, encoding="utf-8") as fh:
        for start in range(0, len(todo), chunk_sz):
            tc = time.time()
            chunk = todo[start : start + chunk_sz]
            convs = [[{"role": "user", "content": r["prompt"]}] for r in chunk]
            outs = llm.chat(
                convs,
                sampling_params=sp,
                chat_template_kwargs={"enable_thinking": True},
                use_tqdm=False,
            )

            for r, o in zip(chunk, outs):
                passing: List[Tuple[int, float, int, str]] = []  # (has_preamble_0_or_1, -avg_lp, tok_len, ans)
                n_closed = 0
                n_hit_max = 0
                for cand in o.outputs:
                    if cand.finish_reason == "length":
                        n_hit_max += 1
                    ans = strip_thinking(cand.text or "")
                    if ans is None:
                        continue
                    n_closed += 1
                    if len(ans) < 10 or is_refusal_start(ans):
                        continue
                    ok, _ = base_if.check_all_strict(r["specs"], ans)
                    if not ok:
                        continue
                    row_tmp = conversation(
                        f"ifeval:{r['id']}",
                        r["id"],
                        [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": ans}],
                    )
                    ids_tmp, _ = decision_tokens(
                        tokenizer, "qwen35_4b", canonical_messages(row_tmp)[:1], canonical_messages(row_tmp)[1], tools=None
                    )
                    if len(ids_tmp) > base_if.MAX_TRAIN_TOKENS:
                        continue
                    first_line = ans.splitlines()[0].strip() if ans.splitlines() else ""
                    has_pre = 1 if PREAMBLE_RE.match(first_line) else 0
                    avg_lp = float(cand.cumulative_logprob or -1e9) / max(len(cand.token_ids), 1)
                    passing.append((has_pre, -avg_lp, len(ids_tmp), ans))

                chosen = None
                if passing:
                    # Prefer no-preamble, highest mean logprob
                    passing.sort(key=lambda x: (x[0], x[1]))
                    chosen = passing[0][3]
                    stats["thinking_recovered"] += 1
                else:
                    stats["still_failed"] += 1
                stats["processed"] += 1

                rec = {
                    "id": r["id"],
                    "hash": r["hash"],
                    "prompt": r["prompt"],
                    "constraints": r["constraints"],
                    "specs": r["specs"],
                    "n_constraints": r["n_constraints"],
                    "orig_tulu_strict_pass": r["orig_tulu_strict_pass"],
                    "n_think_closed": n_closed,
                    "n_think_hit_max": n_hit_max,
                    "n_think_strict_pass": len(passing),
                    "chosen_source": "thinking_recovery" if chosen else "still_failed",
                    "chosen_response": chosen,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            rec_rate = 100.0 * stats["thinking_recovered"] / max(stats["processed"], 1)
            print(
                f"[THINK-GEN] Chunk {start + len(chunk)}/{len(todo)} done in {time.time()-tc:.1f}s | "
                f"recovered={stats['thinking_recovered']}/{stats['processed']} ({rec_rate:.1f}%) "
                f"still_failed={stats['still_failed']}",
                flush=True,
            )

    print(f"[THINK-GEN] ALL DONE in {time.time()-t0:.1f}s | stats={dict(stats)}", flush=True)


def cmd_build_v25(args) -> None:
    t0 = time.time()
    v2_path = V2_WORK / "verified_rollouts.jsonl"
    th_path = V25_WORK / "thinking_rollouts.jsonl"
    assert v2_path.is_file() and th_path.is_file(), "Missing v2 or thinking rollouts"

    held_norm, held_prefix = base_if.load_test_exclusion_sets()
    tokenizer = load_tokenizer(str(base_if.BASE_MODEL), "qwen35_4b", local_files_only=True)

    v2_recs = [json.loads(l) for l in v2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    th_recs = [json.loads(l) for l in th_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def validate_and_filter(recs: List[dict], allowed_sources: set) -> Tuple[List[dict], Counter]:
        kept = []
        drop = Counter()
        for r in recs:
            if r.get("chosen_source") not in allowed_sources or not r.get("chosen_response"):
                continue
            txt = r["chosen_response"].strip()
            if len(txt) < 10 or "<think>" in txt or "</think>" in txt:
                drop["bad_text_or_think_leak"] += 1
                continue
            if is_refusal_start(txt):
                drop["refusal"] += 1
                continue
            ok, _ = base_if.check_all_strict(r["specs"], txt)
            if not ok:
                drop["reverify_fail"] += 1
                continue
            nu = normalized(r["prompt"])
            assert nu not in held_norm and nu[:80] not in held_prefix, f"TEST LEAK: {r['id']}"
            kept.append(r)
        return kept, drop

    tier1_think, d1 = validate_and_filter(th_recs, {"thinking_recovery"})
    tier2_hard, d2 = validate_and_filter(v2_recs, {"hard_recovery_best_of_n"})
    tier3_greedy, d3 = validate_and_filter(v2_recs, {"greedy_pass"})

    print(
        f"[BUILD-V25] Validated pools: tier1_thinking={len(tier1_think)} (drop={dict(d1)}) | "
        f"tier2_hard={len(tier2_hard)} (drop={dict(d2)}) | tier3_greedy={len(tier3_greedy)} (drop={dict(d3)})",
        flush=True,
    )

    # Deduplicate by id (tier1 and tier2 are disjoint by construction, assert anyway)
    seen_ids = set()
    selected: List[dict] = []

    def add_pool(pool: List[dict], limit: int) -> None:
        for r in pool:
            if len(selected) >= limit:
                break
            if r["id"] in seen_ids:
                continue
            seen_ids.add(r["id"])
            selected.append(r)

    # Tier 1: ALL thinking_recovery (sorted hardest k=3, k=2, k=1)
    tier1_think.sort(key=lambda r: (-r["n_constraints"], r["hash"]))
    add_pool(tier1_think, base_if.TARGET_TOTAL)

    # Tier 2: ALL non-thinking hard_recovery_best_of_n
    tier2_hard.sort(key=lambda r: (-r["n_constraints"], r["hash"]))
    add_pool(tier2_hard, base_if.TARGET_TOTAL)

    # Tier 3: Backfill ONLY from multi-constraint k=3 & k=2 greedy_pass (rarest constraint types first!)
    if len(selected) < base_if.TARGET_TOTAL:
        type_counts = Counter(c for r in selected for c in r["constraints"])
        rem = [r for r in tier3_greedy if r["id"] not in seen_ids]
        rem.sort(key=lambda r: (-r["n_constraints"], min(type_counts[c] for c in r["constraints"]), r["hash"]))
        add_pool(rem, base_if.TARGET_TOTAL)

    assert len(selected) == base_if.TARGET_TOTAL, f"Got {len(selected)}, need {base_if.TARGET_TOTAL}"

    sel_sources = Counter(r["chosen_source"] for r in selected)
    sel_k = Counter(r["n_constraints"] for r in selected)
    sel_types = Counter(c for r in selected for c in r["constraints"])
    hard_total = sel_sources["thinking_recovery"] + sel_sources["hard_recovery_best_of_n"]

    convs = [
        conversation(
            f"ifeval:{r['id']}",
            r["id"],
            [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["chosen_response"]}],
        )
        for r in selected
    ]
    train, val = split_by_group("ifeval_clean_v25", convs, validation_groups=base_if.TARGET_VAL)
    assert len(train) == base_if.TARGET_TRAIN and len(val) == base_if.TARGET_VAL

    # Measure Base NLL on stratified 300-row sample (and separately on thinking_recovery rows!)
    nll_all = None
    nll_think = None
    if not args.skip_nll and torch.cuda.is_available():
        # Shuffle deterministically for representative overall NLL (avoid bias toward first tier!)
        train_shuf = sorted(train, key=lambda r: base_if.stable_hash("v25_nll_eval", r["id"]))
        print("[BUILD-V25] Measuring Base Qwen3.5-4B NLL on 300 random v2.5 train rows...", flush=True)
        nll_all = base_if.compute_base_nll_sample(train_shuf, tokenizer, n_eval=300)
        think_ids = {f"ifeval:{r['id']}" for r in tier1_think}
        think_train = [r for r in train_shuf if r["id"] in think_ids]
        if think_train:
            print(f"[BUILD-V25] Measuring Base NLL on {min(150, len(think_train))} thinking_recovery rows...", flush=True)
            nll_think = base_if.compute_base_nll_sample(think_train, tokenizer, n_eval=min(150, len(think_train)))

    receipt = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "skill": "ifeval_clean_v25",
        "method": "strict_official_syntax_filter + thinking_to_nonthinking_self_distillation + best_of_n_rejection_sampling",
        "source": "allenai/tulu-3-sft-personas-instruction-following",
        "source_sha256": sha256(base_if.RAW_TULU),
        "zero_test_overlap_verified": True,
        "zero_think_tag_leak_verified": True,
        "strict_checker_pass_rate": 1.0,
        "thinking_total_targets": len(th_recs),
        "thinking_recovered_valid": len(tier1_think),
        "thinking_recovery_rate": round(len(tier1_think) / max(len(th_recs), 1), 4),
        "selected_total": base_if.TARGET_TOTAL,
        "selected_train": len(train),
        "selected_val": len(val),
        "selected_by_source": dict(sel_sources),
        "hard_recovery_total_count": hard_total,
        "hard_recovery_total_frac": round(hard_total / base_if.TARGET_TOTAL, 4),
        "selected_by_constraint_count": dict(sorted(sel_k.items())),
        "selected_by_constraint_type": dict(sel_types.most_common()),
        "base_nll_300_random_v25": nll_all,
        "base_nll_150_thinking_recovery": nll_think,
        "elapsed_s": round(time.time() - t0, 1),
    }

    if CONV_V25.exists():
        shutil.rmtree(CONV_V25)
    write_conv(CONV_V25, train, val, receipt)
    (V25_WORK / "clean_if_v25_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[BUILD-V25] Wrote conversations -> {CONV_V25}", flush=True)

    if TOK_V25.exists():
        shutil.rmtree(TOK_V25)
    m = sv_build(
        model="qwen35_4b",
        base=base_if.BASE_MODEL,
        train_path=CONV_V25 / "train.jsonl",
        validation_path=CONV_V25 / "validation.jsonl",
        max_length=65536,
        out=TOK_V25,
    )
    print(f"[BUILD-V25] Tokenized -> {TOK_V25} | splits={m['splits']}", flush=True)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("think-gen")
    pt.add_argument("--n-samples", type=int, default=6)
    pt.add_argument("--temp", type=float, default=0.7)
    pt.add_argument("--top-p", type=float, default=0.95)
    pt.add_argument("--max-gen-tokens", type=int, default=4096)
    pt.add_argument("--max-model-len", type=int, default=8192)
    pt.add_argument("--gpu-mem-util", type=float, default=0.52)
    pt.add_argument("--chunk-size", type=int, default=250)
    pt.add_argument("--seed", type=int, default=2026)
    pt.add_argument("--overwrite", action="store_true")

    pb = sub.add_parser("build-v25")
    pb.add_argument("--skip-nll", action="store_true")

    args = ap.parse_args()
    if args.cmd == "think-gen":
        cmd_think_gen(args)
    elif args.cmd == "build-v25":
        cmd_build_v25(args)


if __name__ == "__main__":
    main()
