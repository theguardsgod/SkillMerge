#!/usr/bin/env python3
"""Route 3 (Enterprise Copilot 4-Skill Stack): Dataset & Tokenization Builder for Qwen3.5-4B.

Builds strictly leak-free, balanced 3,800 train / 200 val conversations for the 2 new skills:
  1. `tool_calling`: Single-call MCP tool invocation from Agent-Ark/Toucan-1.5M (SFT shard 0),
     strictly excluding all IDs & questions in `SkillVec/data/reference/toucan1000.jsonl`,
     balanced across MCP servers (`max_per_server=250`), plus a strictly disjoint 500-item
     held-out test set (`toucan_tool_test500.jsonl`) in exact `skillvec.evaluate.tools` schema.
  2. `ifeval`: Verifiable instruction/format following from `allenai/tulu-3-sft-personas-instruction-following`,
     strictly excluding any prompt overlapping `google/IFEval` (541 official test prompts).

Reuses exact Stage-1 `squad` (3800/200) & `safety` (3800/200) tokenized folders, tokenizes
`tool_calling` & `ifeval` via upstream `skillvec.examples.build` (`max_length=65536`, exact
`enable_thinking=False` Qwen3.5-4B chat template), and pools all 4 into `joint_4skill` (15,200/800).
All newly constructed examples are filtered to `<= 1536` Qwen3.5-4B tokens so both Native SFT
and Merge-Aware Hypernetwork train on 100% identical untruncated token sequences.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq

sys.path[:0] = ["/data/liuchenyu/SkillVec/src"]

from skillvec.chat import canonical_messages, decision_tokens  # noqa: E402
from skillvec.data import conversation, normalized, sha256, split_by_group, write  # noqa: E402
from skillvec.examples import build as sv_build  # noqa: E402
from skillvec.examples import pool as sv_pool  # noqa: E402
from skillvec.models import load_tokenizer  # noqa: E402

BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-4B")
SV_ROOT = Path("/data/liuchenyu/SkillVec")
SV_WORK = SV_ROOT / "work"
TOUCAN_REF = SV_ROOT / "data/reference/toucan1000.jsonl"

RAW_ROOT = Path("/data/liuchenyu/SkillMerge/work/raw/route3_4skill")
WORK_ROOT = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
CONV_ROOT = WORK_ROOT / "conversations"
TOK_ROOT = WORK_ROOT / "tokenized/qwen35_4b"
EVAL_ROOT = WORK_ROOT / "eval_data"

MAX_TRAIN_TOKENS = 1536
TARGET_TRAIN_VAL = 4000  # 3800 train + 200 val (exact 1:1 match with SQuAD & Safety)
TARGET_VAL = 200
TARGET_TOOL_TEST = 500
MAX_PER_SERVER = 250


def stable_hash(prefix: str, key: str) -> str:
    return hashlib.sha256(f"{prefix}|{key}".encode("utf-8")).hexdigest()


def load_toucan_ref_exclusions() -> tuple[set[str], set[str]]:
    ids, qs = set(), set()
    for line in TOUCAN_REF.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id"):
            ids.add(str(row["id"]))
        turn = row.get("turn") or []
        if turn and isinstance(turn[0], dict) and turn[0].get("content"):
            qs.add(normalized(turn[0]["content"]))
    return ids, qs


def parse_tool_call_content(raw_content: Any) -> dict | None:
    obj = raw_content
    if isinstance(obj, str):
        parsed = None
        for fn in (json.loads, ast.literal_eval):
            try:
                parsed = fn(obj)
                break
            except Exception:
                continue
        obj = parsed
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    args = obj.get("arguments", {})
    if not isinstance(name, str) or not name.strip():
        return None
    if isinstance(args, str):
        parsed_a = None
        for fn in (json.loads, ast.literal_eval):
            try:
                parsed_a = fn(args)
                break
            except Exception:
                continue
        args = parsed_a
    if not isinstance(args, dict):
        return None
    # Verify JSON round-trip cleanly
    try:
        args = json.loads(json.dumps(args, ensure_ascii=False))
    except Exception:
        return None
    return {"name": name.strip(), "arguments": args}


def server_prefix(tool_name: str) -> str:
    parts = tool_name.split("-")
    return "-".join(parts[:-1]) if len(parts) > 1 else tool_name


def build_tool_calling(tokenizer) -> dict:
    from huggingface_hub import hf_hub_download

    ref_ids, ref_qs = load_toucan_ref_exclusions()
    shard_paths = [RAW_ROOT / "toucan_sft/SFT/train-00000-of-00003.parquet"]

    candidates: List[tuple[str, dict]] = []
    seen_q = set(ref_qs)
    seen_id = set(ref_ids)
    counts = Counter()

    def scan_parquet(parquet_path: Path) -> None:
        tbl = pq.read_table(parquet_path)
        for i in range(tbl.num_rows):
            counts["rows_read"] += 1
            uid = str(tbl["uuid"][i].as_py() or "").strip()
            if not uid or uid in seen_id:
                counts["dropped_ref_or_dup_id"] += 1
                continue
            ts_str = tbl["tools"][i].as_py()
            ms_str = tbl["messages"][i].as_py()
            if not isinstance(ts_str, str) or not isinstance(ms_str, str):
                counts["dropped_bad_type"] += 1
                continue
            if len(ts_str) > 4800:
                counts["dropped_tools_long"] += 1
                continue
            try:
                tools = json.loads(ts_str)
                msgs = json.loads(ms_str)
            except Exception:
                counts["dropped_json_err"] += 1
                continue
            if not isinstance(tools, list) or len(tools) < 2:
                counts["dropped_lt2_tools"] += 1
                continue
            if not isinstance(msgs, list) or not msgs or msgs[0].get("role") != "user":
                counts["dropped_no_user"] += 1
                continue
            question = str(msgs[0].get("content") or "").strip()
            if not question or len(question) > 1500:
                counts["dropped_bad_q"] += 1
                continue
            nq = normalized(question)
            if nq in seen_q:
                counts["dropped_ref_or_dup_q"] += 1
                continue

            tcs = [m for m in msgs if m.get("role") == "tool_call"]
            trs = [m for m in msgs if m.get("role") == "tool_response"]
            if len(tcs) != 1 or len(trs) != 1:
                counts["dropped_multi_call"] += 1
                continue
            call = parse_tool_call_content(tcs[0].get("content"))
            if call is None:
                counts["dropped_bad_call"] += 1
                continue
            lname = call["name"].lower()
            if any(bad in lname for bad in ("imagegen", "pollinations", "generateimage", "generate_image", "text2img", "txt2img", "think-tool")):
                counts["dropped_open_ended_tool"] += 1
                continue
            # Ensure deterministic, verifiable API arguments (reject long open-ended creative prose arguments)
            if any(isinstance(v, str) and len(v) > 64 for v in call["arguments"].values()):
                counts["dropped_long_arg_str"] += 1
                continue
            tool_names = set()
            valid_tools = True
            for t in tools:
                if not isinstance(t, dict) or not isinstance(t.get("function"), dict) or not t["function"].get("name"):
                    valid_tools = False
                    break
                tool_names.add(str(t["function"]["name"]))
            if not valid_tools or call["name"] not in tool_names:
                counts["dropped_call_absent"] += 1
                continue

            tr_text = str(trs[0].get("content") or "OK")[:256]
            row = conversation(
                f"tool_calling:{uid}",
                uid,
                [
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call00000",
                                "type": "function",
                                "function": {"name": call["name"], "arguments": call["arguments"]},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call00000", "name": call["name"], "content": tr_text},
                ],
                tools=tools,
            )
            try:
                canon = canonical_messages(row)
                ids, _ = decision_tokens(tokenizer, "qwen35_4b", canon[:1], canon[1], tools=tools)
            except Exception:
                counts["dropped_tokenize_err"] += 1
                continue
            if len(ids) > MAX_TRAIN_TOKENS:
                counts["dropped_over_max_tok"] += 1
                continue

            seen_id.add(uid)
            seen_q.add(nq)
            srv = server_prefix(call["name"])
            candidates.append((stable_hash("tool_calling", uid), {"conv": row, "srv": srv, "question": question, "tools": tools, "target": call, "uid": uid}))

    scan_parquet(shard_paths[0])
    need = TARGET_TRAIN_VAL + TARGET_TOOL_TEST
    if len(candidates) < need + 500:
        p1 = Path(hf_hub_download("Agent-Ark/Toucan-1.5M", "SFT/train-00001-of-00003.parquet", repo_type="dataset", local_dir=str(RAW_ROOT / "toucan_sft")))
        shard_paths.append(p1)
        scan_parquet(p1)
    parquet_path = shard_paths[0]

    candidates.sort(key=lambda x: x[0])
    srv_counts = Counter()
    selected = []
    need = TARGET_TRAIN_VAL + TARGET_TOOL_TEST
    for _, item in candidates:
        if srv_counts[item["srv"]] >= MAX_PER_SERVER:
            counts["dropped_server_cap"] += 1
            continue
        srv_counts[item["srv"]] += 1
        selected.append(item)
        if len(selected) >= need:
            break

    assert len(selected) == need, f"Only found {len(selected)} clean tool_calling rows (needed {need})"

    # First 500 -> held-out test set (exact skillvec.evaluate.tools schema), remaining 4000 -> train/val
    test_items = selected[:TARGET_TOOL_TEST]
    trainval_items = selected[TARGET_TOOL_TEST:]

    # Strict zero-overlap assertions
    test_ids = {x["uid"] for x in test_items}
    tv_ids = {x["uid"] for x in trainval_items}
    assert not (test_ids & tv_ids)
    assert not (test_ids & ref_ids)
    assert not (tv_ids & ref_ids)

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    test_path = EVAL_ROOT / "toucan_tool_test500.jsonl"
    test_rows = [
        {
            "id": x["uid"],
            "server": x["srv"],
            "question": x["question"],
            "tools": json.dumps(x["tools"], ensure_ascii=False),
            "target": json.dumps(x["target"], ensure_ascii=False, sort_keys=True),
        }
        for x in test_items
    ]
    test_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in test_rows), encoding="utf-8")

    convs = [x["conv"] for x in trainval_items]
    train, val = split_by_group("tool_calling", convs, validation_groups=TARGET_VAL)
    receipt = {
        "skill": "tool_calling",
        "source": "Agent-Ark/Toucan-1.5M (SFT/train-00000-of-00003.parquet)",
        "source_sha256": sha256(parquet_path),
        "test_file": str(test_path),
        "test_rows": len(test_rows),
        "test_sha256": sha256(test_path),
        "max_train_tokens": MAX_TRAIN_TOKENS,
        "max_per_server": MAX_PER_SERVER,
        "unique_servers_total": len(srv_counts),
        "unique_servers_test": len({x["srv"] for x in test_items}),
        "top10_servers": srv_counts.most_common(10),
        **dict(counts),
    }
    conv_dir = CONV_ROOT / "tool_calling"
    if conv_dir.exists():
        shutil.rmtree(conv_dir)
    return write(conv_dir, train, val, receipt)


def build_ifeval(tokenizer) -> dict:
    # Load official 541 IFEval test prompts for strict exclusion
    ifeval_raw = RAW_ROOT / "ifeval/ifeval_input_data.jsonl"
    ifeval_rows = [json.loads(line) for line in ifeval_raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(ifeval_rows) == 541, f"Expected 541 IFEval prompts, got {len(ifeval_rows)}"
    held_norm = {normalized(r["prompt"]) for r in ifeval_rows}
    held_prefix = {normalized(r["prompt"])[:80] for r in ifeval_rows if len(normalized(r["prompt"])) >= 40}

    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    eval_copy = EVAL_ROOT / "ifeval_input_data.jsonl"
    shutil.copy2(ifeval_raw, eval_copy)

    tulu_parquet = RAW_ROOT / "tulu3_if/data/train-00000-of-00001.parquet"
    tbl = pq.read_table(tulu_parquet)
    candidates: List[tuple[str, dict]] = []
    seen_q = set(held_norm)
    counts = Counter()

    for i in range(tbl.num_rows):
        counts["rows_read"] += 1
        rid = str(tbl["id"][i].as_py() or f"row{i}").strip()
        msgs = tbl["messages"][i].as_py()
        if not isinstance(msgs, list) or len(msgs) != 2:
            counts["dropped_not_2turn"] += 1
            continue
        if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            counts["dropped_bad_roles"] += 1
            continue
        u = str(msgs[0].get("content") or "").strip()
        a = str(msgs[1].get("content") or "").strip()
        if not u or not a:
            counts["dropped_empty"] += 1
            continue
        nu = normalized(u)
        if nu in seen_q or nu[:80] in held_prefix:
            counts["dropped_leak_or_dup"] += 1
            continue
        row = conversation(
            f"ifeval:{rid}",
            rid,
            [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
        )
        try:
            canon = canonical_messages(row)
            ids, _ = decision_tokens(tokenizer, "qwen35_4b", canon[:1], canon[1], tools=None)
        except Exception:
            counts["dropped_tokenize_err"] += 1
            continue
        if len(ids) > MAX_TRAIN_TOKENS:
            counts["dropped_over_max_tok"] += 1
            continue

        seen_q.add(nu)
        candidates.append((stable_hash("ifeval", rid), row))

    candidates.sort(key=lambda x: x[0])
    assert len(candidates) >= TARGET_TRAIN_VAL, f"Only {len(candidates)} IFEval training rows (need {TARGET_TRAIN_VAL})"
    selected = [row for _, row in candidates[:TARGET_TRAIN_VAL]]
    train, val = split_by_group("ifeval", selected, validation_groups=TARGET_VAL)
    receipt = {
        "skill": "ifeval",
        "source": "allenai/tulu-3-sft-personas-instruction-following",
        "source_sha256": sha256(tulu_parquet),
        "test_file": str(eval_copy),
        "test_rows": len(ifeval_rows),
        "test_sha256": sha256(eval_copy),
        "max_train_tokens": MAX_TRAIN_TOKENS,
        **dict(counts),
    }
    conv_dir = CONV_ROOT / "ifeval"
    if conv_dir.exists():
        shutil.rmtree(conv_dir)
    return write(conv_dir, train, val, receipt)


def main() -> None:
    print("[PREP] Loading Qwen3.5-4B tokenizer...", flush=True)
    tokenizer = load_tokenizer(str(BASE_MODEL), "qwen35_4b", local_files_only=True)

    print("[PREP] Building tool_calling (3800 train / 200 val / 500 test)...", flush=True)
    r_tc = build_tool_calling(tokenizer)
    print(f"[PREP] tool_calling DONE: servers={r_tc['unique_servers_total']} (test={r_tc['unique_servers_test']})", flush=True)

    print("[PREP] Building ifeval (3800 train / 200 val; test=541 official IFEval)...", flush=True)
    r_if = build_ifeval(tokenizer)
    print(f"[PREP] ifeval DONE: dropped_leak_or_dup={r_if.get('dropped_leak_or_dup', 0)}", flush=True)

    # Link/copy Stage-1 tokenized squad & safety so skillvec.examples.pool merges all 4 cleanly
    TOK_ROOT.mkdir(parents=True, exist_ok=True)
    for sk in ("squad", "safety"):
        dst = TOK_ROOT / sk
        src = SV_WORK / "tokenized/qwen35_4b" / sk
        if not dst.exists():
            dst.symlink_to(src)
        c_dst = CONV_ROOT / sk
        c_src = SV_WORK / "conversations" / sk
        if not c_dst.exists():
            c_dst.symlink_to(c_src)

    # Tokenize new skills with exact SkillVec max_length=65536 (matches Stage-1 manifest)
    for sk in ("tool_calling", "ifeval"):
        out_dir = TOK_ROOT / sk
        if out_dir.exists():
            shutil.rmtree(out_dir)
        m = sv_build(
            model="qwen35_4b",
            base=BASE_MODEL,
            train_path=CONV_ROOT / sk / "train.jsonl",
            validation_path=CONV_ROOT / sk / "validation.jsonl",
            max_length=65536,
            out=out_dir,
        )
        print(f"[TOKENIZED] {sk}: {m['splits']}", flush=True)

    # Pool all 4 skills into joint_4skill
    joint_dir = TOK_ROOT / "joint_4skill"
    if joint_dir.exists():
        shutil.rmtree(joint_dir)
    jm = sv_pool(TOK_ROOT, ["squad", "safety", "tool_calling", "ifeval"], joint_dir)
    print(f"[POOLED] joint_4skill: {jm['splits']}", flush=True)
    print("[PREP] ALL 4-SKILL DATASETS & TOKENIZED SPLITS READY!", flush=True)


if __name__ == "__main__":
    main()
