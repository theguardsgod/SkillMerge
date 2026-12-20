#!/usr/bin/env python3
"""Build Qwen3.5-9B common input directions P (both thinking and non-thinking variants).

Uses upstream skillvec.common_inputs verbatim (slot rule, Toucan-1000 tool renderings,
Alpaca-100 plain replies, orthonormal basis P across all 248 text linear projections),
registering qwen35_9b dynamically without modifying upstream SkillVec.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from skillvec import common_inputs, models
from skillvec.chat import load_rows, prefix_tokens


def register_qwen35_9b(thinking: bool) -> None:
    """Register qwen35_9b (32 layers, 248 linear projections) and set enable_thinking switch."""
    models.MODELS["qwen35_9b"] = models.Model(
        "Qwen/Qwen3.5-9B",
        "local",
        "qwen3_5",
        "Qwen3_5ForConditionalGeneration",
        32,
        {
            "q_proj": 8,
            "k_proj": 8,
            "v_proj": 8,
            "o_proj": 8,
            "in_proj_qkv": 24,
            "in_proj_z": 24,
            "in_proj_b": 24,
            "in_proj_a": 24,
            "out_proj": 24,
            "gate_proj": 32,
            "up_proj": 32,
            "down_proj": 32,
        },
    )

    orig_template_kwargs = models.template_kwargs

    def patched_template_kwargs(model: str) -> dict:
        if model == "qwen35_9b":
            return {"enable_thinking": thinking}
        return orig_template_kwargs(model)

    models.template_kwargs = patched_template_kwargs
    # Also patch imported reference inside skillvec.chat
    import skillvec.chat as sv_chat

    sv_chat.template_kwargs = patched_template_kwargs


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_plain_replies(
    base: Path,
    instructions: Path,
    out: Path,
    thinking: bool,
    gpu_mem_util: float,
    max_new: int,
    max_prompt: int = 512,
) -> None:
    if out.exists():
        print(f"[SKIP] plain_replies already exists: {out}", flush=True)
        return
    from vllm import LLM, SamplingParams

    register_qwen35_9b(thinking)
    tokenizer = models.load_tokenizer(str(base), "qwen35_9b", local_files_only=True)
    rows = [json.loads(line) for line in instructions.read_text().split("\n") if line.strip()]
    prefixes = [list(prefix_tokens(tokenizer, "qwen35_9b", r["messages"], None)) for r in rows]
    prefixes = [p for p in prefixes if len(p) <= max_prompt]
    eos = getattr(tokenizer, "eos_token_id", None)
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos

    llm = LLM(
        model=str(base),
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=gpu_mem_util,
        seed=300,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prefixes],
        SamplingParams(temperature=0.0, max_tokens=max_new, seed=300),
        use_tqdm=False,
    )
    sequences = []
    for prefix, output in zip(prefixes, outputs):
        completion = output.outputs[0]
        ids, ended = list(completion.token_ids), completion.finish_reason == "stop"
        if ended and eos is not None and (not ids or ids[-1] != eos):
            ids.append(eos)
        sequences.append({"prefix": len(prefix), "ids": prefix + ids, "ended": bool(ended)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "model": "qwen35_9b",
                "enable_thinking": thinking,
                "max_new": max_new,
                "eos": eos,
                "sequences": sequences,
            }
        )
        + "\n"
    )
    print(
        f"qwen35_9b (thinking={thinking}): {len(sequences)} replies, "
        f"{sum(s['ended'] for s in sequences)} ended; wrote {out}",
        flush=True,
    )


def run_common_inputs(
    base: Path,
    plain_replies: Path,
    tool_conversations: Path,
    out: Path,
    thinking: bool,
    device: str = "cuda:0",
    min_conversations: int = 20,
) -> None:
    if out.exists():
        print(f"[SKIP] common_inputs already exists: {out}", flush=True)
        return
    register_qwen35_9b(thinking)
    tokenizer = models.load_tokenizer(str(base), "qwen35_9b", local_files_only=True)
    replies = json.loads(plain_replies.read_text())["sequences"]
    rows = load_rows(tool_conversations)

    # For thinking=True, include </think>\n\n in plain_placeholder so both <think> and </think>
    # control-token slots are aligned in plain replies (matching real Qwen3.5 thinking output).
    if thinking:
        orig_renderings = common_inputs.renderings

        def thinking_renderings(tok, model_name, plain_ids_list, tool_rows):
            items = orig_renderings(tok, model_name, plain_ids_list, tool_rows)
            close_think = tok.encode("\n</think>\n\n", add_special_tokens=False)
            eos = getattr(tok, "eos_token_id", None)
            eos = eos[0] if isinstance(eos, (list, tuple)) else eos
            plain_prefix = list(prefix_tokens(tok, model_name, [{"role": "user", "content": ""}], None))
            plain_fake = plain_prefix + close_think + ([eos] if eos is not None else [])
            return [
                (part, real, plain_fake if part == "plain" else fake)
                for part, real, fake in items
            ]

        common_inputs.renderings = thinking_renderings

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    network = models.load_model(
        str(base),
        "qwen35_9b",
        torch_dtype=dtype,
        device_map=device,
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    modules = {
        "base_model.model." + n: network.get_submodule(n)
        for n in models.text_projection_names(network, "qwen35_9b")
    }
    print(f"[COMMON-INPUTS] qwen35_9b thinking={thinking}: hooked {len(modules)} modules", flush=True)
    directions, record = common_inputs.build(
        network,
        modules,
        tokenizer,
        "qwen35_9b",
        [s["ids"] for s in replies],
        rows,
        device,
        min_conversations,
    )
    record.update(
        base=str(base),
        enable_thinking=thinking,
        dtype=str(dtype),
        plain_replies_sha256=sha256(plain_replies),
        tool_conversations_sha256=sha256(tool_conversations),
    )
    common_inputs.save(directions, record, out)
    kept = record["slots"]
    print(
        f"qwen35_9b (thinking={thinking}): {kept['plain']['kept']} plain and {kept['tool']['kept']} tool slots kept; "
        f"wrote {out}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=("plain", "common-inputs"), required=True)
    parser.add_argument("--thinking", choices=("true", "false"), required=True)
    parser.add_argument("--base", type=Path, default=Path("/data/liuchenyu/models/Qwen3.5-9B"))
    parser.add_argument(
        "--instructions",
        type=Path,
        default=Path("/data/liuchenyu/SkillVec/work/heldout_instructions_alpaca100.jsonl"),
    )
    parser.add_argument(
        "--tool-conversations",
        type=Path,
        default=Path("/data/liuchenyu/SkillVec/data/reference/toucan1000.jsonl"),
    )
    parser.add_argument("--plain-replies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-mem-util", type=float, default=0.45)
    args = parser.parse_args()

    thinking = args.thinking == "true"
    if args.step == "plain":
        run_plain_replies(
            base=args.base,
            instructions=args.instructions,
            out=args.plain_replies,
            thinking=thinking,
            gpu_mem_util=args.gpu_mem_util,
            max_new=2048 if thinking else 1024,
        )
    else:
        run_common_inputs(
            base=args.base,
            plain_replies=args.plain_replies,
            tool_conversations=args.tool_conversations,
            out=args.out,
            thinking=thinking,
        )


if __name__ == "__main__":
    main()
