#!/usr/bin/env python3
"""Route 4: Tokenize, build common-input P, train Native SFT LoRAs, and export SkillVec + Native Merges
on `Qwen/Qwen3-4B-Instruct-2507` (SQuAD + Safety, exact Stage-1 SkillVec recipe).

Dynamically registers `qwen3_4b_inst` (`Qwen3ForCausalLM`, 36 layers, 252 linear modules, text_only=True)
without mutating upstream `/data/liuchenyu/SkillVec`.
Also supports `--step train-joint-downproj` to train a parameter-matched `down_proj`-only (`r=16`) Joint SFT
upper bound directly matching Doc-to-LoRA's target modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import save_file

sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    "/data/liuchenyu/ParametricSkills/inference/src",
]

from parametric_skills import merge_adapters  # noqa: E402
from skillvec import (  # noqa: E402
    baselines,
    combine,
    common_inputs,
    examples as sv_examples,
    lora,
    materialize,
    models,
    skill_vector,
    train as sv_train,
)
from skillvec.chat import load_rows, prefix_tokens  # noqa: E402

MODEL_KEY = "qwen3_4b_inst"
BASE_MODEL = Path("/data/liuchenyu/models/Qwen3-4B-Instruct-2507")
SV_ROOT = Path("/data/liuchenyu/SkillVec")
R4_WORK = Path("/data/liuchenyu/SkillMerge/work/route4_d2l")
SKILLS = ["squad", "safety"]
ALL_LINEAR_MODULES = ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]


def register_qwen3_4b_inst() -> None:
    """Register Qwen3-4B-Instruct-2507 (36 layers, 252 linear projections, text_only=True) in SkillVec."""
    models.MODELS[MODEL_KEY] = models.Model(
        "Qwen/Qwen3-4B-Instruct-2507",
        "local",
        "qwen3",
        "Qwen3ForCausalLM",
        36,
        {m: 36 for m in ALL_LINEAR_MODULES},
        text_only=True,
    )
    # Qwen3-4B-Instruct-2507 is natively non-thinking; keep template_kwargs={} for clean chat rendering
    orig_tk = models.template_kwargs

    def patched_tk(model: str) -> dict:
        if model == MODEL_KEY:
            return {}
        return orig_tk(model)

    models.template_kwargs = patched_tk
    import skillvec.chat as sv_chat
    import skillvec.examples as sv_ex

    sv_chat.template_kwargs = patched_tk
    sv_ex.template_kwargs = patched_tk


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def step_tokenize() -> None:
    register_qwen3_4b_inst()
    tok_root = R4_WORK / "tokenized" / MODEL_KEY
    conv_root = SV_ROOT / "work/conversations"
    for sk in SKILLS:
        out = tok_root / sk
        if (out / "manifest.json").exists():
            print(f"[SKIP] tokenized {sk}: {out}", flush=True)
            continue
        sv_examples.build(
            MODEL_KEY,
            BASE_MODEL,
            conv_root / sk / "train.jsonl",
            conv_root / sk / "validation.jsonl",
            max_length=4096,
            out=out,
        )
        print(f"[TOKENIZE] Built {out}", flush=True)
    joint_out = tok_root / "joint"
    if not (joint_out / "manifest.json").exists():
        sv_examples.pool(tok_root, SKILLS, joint_out)
        print(f"[TOKENIZE] Pooled {joint_out}", flush=True)


def step_plain_replies(gpu_mem_util: float) -> None:
    out = R4_WORK / "plain_replies" / f"{MODEL_KEY}.json"
    if out.exists():
        print(f"[SKIP] plain_replies exists: {out}", flush=True)
        return
    from vllm import LLM, SamplingParams

    register_qwen3_4b_inst()
    instructions = SV_ROOT / "work/heldout_instructions_alpaca100.jsonl"
    tokenizer = models.load_tokenizer(str(BASE_MODEL), MODEL_KEY, local_files_only=True)
    rows = [json.loads(line) for line in instructions.read_text().splitlines() if line.strip()]
    prefixes = [list(prefix_tokens(tokenizer, MODEL_KEY, r["messages"], None)) for r in rows]
    prefixes = [p for p in prefixes if len(p) <= 512]
    eos = getattr(tokenizer, "eos_token_id", None)
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos

    llm = LLM(
        model=str(BASE_MODEL),
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=gpu_mem_util,
        seed=300,
    )
    outputs = llm.generate(
        [{"prompt_token_ids": p} for p in prefixes],
        SamplingParams(temperature=0.0, max_tokens=1024, seed=300),
        use_tqdm=False,
    )
    sequences = []
    for prefix, output in zip(prefixes, outputs):
        comp = output.outputs[0]
        ids, ended = list(comp.token_ids), comp.finish_reason == "stop"
        if ended and eos is not None and (not ids or ids[-1] != eos):
            ids.append(eos)
        sequences.append({"prefix": len(prefix), "ids": prefix + ids, "ended": bool(ended)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODEL_KEY, "max_new": 1024, "eos": eos, "sequences": sequences}) + "\n")
    print(f"[PLAIN] Wrote {len(sequences)} replies ({sum(s['ended'] for s in sequences)} ended) -> {out}", flush=True)


def step_common_inputs() -> None:
    out = R4_WORK / "common_inputs" / MODEL_KEY
    if (out / "common_inputs.safetensors").exists():
        print(f"[SKIP] common_inputs exists: {out}", flush=True)
        return
    register_qwen3_4b_inst()
    plain_replies = R4_WORK / "plain_replies" / f"{MODEL_KEY}.json"
    tool_conversations = SV_ROOT / "data/reference/toucan1000.jsonl"
    tokenizer = models.load_tokenizer(str(BASE_MODEL), MODEL_KEY, local_files_only=True)
    replies = json.loads(plain_replies.read_text())["sequences"]
    rows = load_rows(tool_conversations)

    network = models.load_model(
        str(BASE_MODEL),
        MODEL_KEY,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    modules = {
        "base_model.model." + n: network.get_submodule(n)
        for n in models.text_projection_names(network, MODEL_KEY)
    }
    print(f"[COMMON-INPUTS] {MODEL_KEY}: hooked {len(modules)} modules", flush=True)
    directions, record = common_inputs.build(
        network, modules, tokenizer, MODEL_KEY, [s["ids"] for s in replies], rows, "cuda:0", 20
    )
    record.update(
        base=str(BASE_MODEL),
        dtype="torch.bfloat16",
        plain_replies_sha256=sha256(plain_replies),
        tool_conversations_sha256=sha256(tool_conversations),
    )
    common_inputs.save(directions, record, out)
    kept = record["slots"]
    print(f"[COMMON-INPUTS] {MODEL_KEY}: plain={kept['plain']['kept']} tool={kept['tool']['kept']} -> {out}", flush=True)


def step_train(skill: str, seed: int) -> None:
    register_qwen3_4b_inst()
    out_dir = R4_WORK / "runs" / MODEL_KEY / skill / f"seed{seed}"
    if (out_dir / "adapter_model.safetensors").exists():
        print(f"[SKIP] trained adapter exists: {out_dir}", flush=True)
        return
    data_dir = R4_WORK / "tokenized" / MODEL_KEY / skill
    sv_train.main([
        "--model", MODEL_KEY,
        "--base", str(BASE_MODEL),
        "--data", str(data_dir),
        "--seed", str(seed),
        "--max-seq-length", "4096",
        "--out", str(out_dir),
    ])


def step_train_joint_downproj(seed: int = 0) -> None:
    """Train exact parameter-matched `down_proj`-only (`r=16, alpha=32`) Joint SFT ceiling for D2L."""
    out_dir = R4_WORK / "runs" / MODEL_KEY / "joint_downproj" / f"seed{seed}"
    if (out_dir / "adapter_model.safetensors").exists():
        print(f"[SKIP] joint_downproj adapter exists: {out_dir}", flush=True)
        return
    register_qwen3_4b_inst()
    # Keep `models.text_projection_names` intact for `load_model` inventory check, and narrow
    # ONLY `sv_train.text_projection_names` to the 36 `down_proj` layers targeted by Doc-to-LoRA.
    orig_tpn = sv_train.text_projection_names

    def downproj_only_tpn(network, model: str) -> list[str]:
        all_names = orig_tpn(network, model)
        dp_names = [n for n in all_names if n.endswith(".down_proj")]
        assert len(dp_names) == 36, f"Expected 36 down_proj modules, got {len(dp_names)}"
        return dp_names

    sv_train.text_projection_names = downproj_only_tpn
    try:
        sv_train.main([
            "--model", MODEL_KEY,
            "--base", str(BASE_MODEL),
            "--data", str(R4_WORK / "tokenized" / MODEL_KEY / "joint"),
            "--seed", str(seed),
            "--max-seq-length", "4096",
            "--out", str(out_dir),
        ])
    finally:
        sv_train.text_projection_names = orig_tpn


def _vllm_cfg(rank: int, target_modules: List[str]) -> dict:
    return {
        "base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }


def _save_vllm_factors(out_dir: Path, factors: lora.Factors, pad_rank: int, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for key in sorted(factors):
        b, a = factors[key]
        cur_r = a.shape[0]
        assert b.shape[1] == cur_r and cur_r <= pad_rank, f"{key}: {cur_r} > {pad_rank}"
        if cur_r < pad_rank:
            b = torch.cat([b, torch.zeros(b.shape[0], pad_rank - cur_r, dtype=b.dtype)], dim=1)
            a = torch.cat([a, torch.zeros(pad_rank - cur_r, a.shape[1], dtype=a.dtype)], dim=0)
        sd[f"{key}.lora_B.weight"] = b.detach().cpu().to(torch.bfloat16).contiguous()
        sd[f"{key}.lora_A.weight"] = a.detach().cpu().to(torch.bfloat16).contiguous()
    assert len(sd) == 504, f"Expected 504 tensors (252 modules x A/B), got {len(sd)}"
    save_file(sd, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(_vllm_cfg(pad_rank, ALL_LINEAR_MODULES), indent=2) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _svd_truncate(factors: lora.Factors, target_rank: int) -> tuple[lora.Factors, dict]:
    out: lora.Factors = {}
    tot_sq, kept_sq = 0.0, 0.0
    eff_ranks = []
    for key, (b, a) in factors.items():
        u, s, v = skill_vector.lowrank_svd(b.double(), a.double())
        s2 = s * s
        s_sum = float(s2.sum())
        tot_sq += s_sum
        k = min(target_rank, s.shape[0])
        kept_sq += float(s2[:k].sum())
        p = s2 / max(s_sum, 1e-30)
        p = p[p > 1e-18]
        eff_ranks.append(float(torch.exp(-(p * torch.log(p)).sum())))
        bk = (u[:, :k] * s[:k]).float()
        ak = v[:, :k].T.float()
        if k < target_rank:
            bk = torch.cat([bk, torch.zeros(bk.shape[0], target_rank - k)], dim=1)
            ak = torch.cat([ak, torch.zeros(target_rank - k, ak.shape[1])], dim=0)
        out[key] = (bk, ak)
    return out, {
        "target_rank": target_rank,
        "energy_loss": round(1.0 - kept_sq / max(tot_sq, 1e-30), 6),
        "mean_eff_rank": round(sum(eff_ranks) / max(len(eff_ranks), 1), 4),
    }


def step_export() -> None:
    register_qwen3_4b_inst()
    t0 = time.time()
    p_dir = R4_WORK / "common_inputs" / MODEL_KEY
    ad_out = R4_WORK / "adapters/native_qwen3_4b"
    fold_out = R4_WORK / "folded"
    directions = common_inputs.load(p_dir)

    all_runs: Dict[str, List[lora.Factors]] = {}
    seed0_dirs: List[Path] = []
    seed0_factors: List[lora.Factors] = []
    for sk in SKILLS:
        runs = []
        for sd in (0, 1, 2):
            p = R4_WORK / "runs" / MODEL_KEY / sk / f"seed{sd}"
            assert (p / "adapter_model.safetensors").exists(), f"Missing: {p}"
            f = lora.load_factors(p)
            runs.append(f)
            if sd == 0:
                seed0_dirs.append(p)
                seed0_factors.append(f)
        all_runs[sk] = runs

    report: dict = {"model": MODEL_KEY, "skills": SKILLS, "svd_diagnostics": {}}
    cores, svs = [], []
    for sk in SKILLS:
        c = skill_vector.core(all_runs[sk], rank=16)
        sv = skill_vector.remove_common_inputs(c, directions)
        cores.append(c)
        svs.append(sv)

    sv_sum = combine.add(svs)
    _save_vllm_factors(ad_out / "sv_qwen3_sum", sv_sum, pad_rank=32, meta={"method": "skillvec_sum", "rank": 32})
    _save_vllm_factors(ad_out / "sv_qwen3_qonly_sum", combine.add(cores), pad_rank=32, meta={"method": "skillvec_qonly_sum", "rank": 32})
    for r in (16, 8):
        tr, dg = _svd_truncate(sv_sum, target_rank=r)
        _save_vllm_factors(ad_out / f"sv_qwen3_sum_svd_r{r}", tr, pad_rank=r, meta={"method": f"skillvec_svd_r{r}", **dg})
        report["svd_diagnostics"][f"sv_qwen3_sum_svd_r{r}"] = dg

    keys = lora.same_modules(seed0_factors)
    _save_vllm_factors(ad_out / "sum_s0", combine.add(seed0_factors), pad_rank=32, meta={"method": "sum"})
    avg_f = {k: baselines.avg_factors([v[k] for v in seed0_factors]) for k in keys}
    _save_vllm_factors(ad_out / "avg_s0", avg_f, pad_rank=32, meta={"method": "avg"})

    opcm_usv, opcm_log = baselines.opcm_sequence(seed0_factors, keys, alpha=0.5)
    opcm_f = {k: baselines.padded(*opcm_usv[k], rank=32) for k in keys}
    _save_vllm_factors(ad_out / "opcm_s0", opcm_f, pad_rank=32, meta={"method": "opcm", "alpha": 0.5, "log": opcm_log})

    isoc_f = {}
    for k in keys:
        u, flat, v, _ = baselines.isoc_usv([f[k] for f in seed0_factors], alpha=1.0)
        isoc_f[k] = baselines.padded(u, flat, v, rank=32)
    _save_vllm_factors(ad_out / "isoc_s0", isoc_f, pad_rank=32, meta={"method": "isoc", "alpha": 1.0})

    peft_sds = []
    for f in seed0_factors:
        d = {}
        for k, (b, a) in f.items():
            d[f"{k}.lora_B.weight"] = b.detach().cpu().float()
            d[f"{k}.lora_A.weight"] = a.detach().cpu().float()
        peft_sds.append(d)
    mck_sd = merge_adapters(peft_sds, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=16)
    mck_f = {
        k[: -len(".lora_A.weight")]: (mck_sd[k.replace(".lora_A.weight", ".lora_B.weight")].float(), mck_sd[k].float())
        for k in sorted(mck_sd) if k.endswith(".lora_A.weight")
    }
    _save_vllm_factors(ad_out / "mcknots035_s0", mck_f, pad_rank=16, meta={"method": "mc_knots_035"})

    for method in ("ties", "magmax"):
        rdir = R4_WORK / "baselines" / f"{method}_s0"
        if not (rdir / "merge.json").exists():
            baselines.main([method, "--adapters", *[str(p) for p in seed0_dirs], "--out", str(rdir)])
        fdir = fold_out / f"{method}_s0"
        receipt = fold_out / f"{method}_s0.receipt.json"
        if not receipt.exists():
            if fdir.exists():
                shutil.rmtree(fdir)
            materialize.main([
                "--model", MODEL_KEY,
                "--base", str(BASE_MODEL),
                "--adapter", str(rdir),
                "--out", str(fdir),
            ])

    report["elapsed_s"] = round(time.time() - t0, 1)
    rep_path = R4_WORK / "results/export_qwen3_native_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[EXPORT_NATIVE] DONE in {report['elapsed_s']}s -> {rep_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["tokenize", "plain", "common-inputs", "train", "train-joint-downproj", "export"], required=True)
    ap.add_argument("--skill", default="squad")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.55)
    args = ap.parse_args()
    if args.step == "tokenize":
        step_tokenize()
    elif args.step == "plain":
        step_plain_replies(args.gpu_mem_util)
    elif args.step == "common-inputs":
        step_common_inputs()
    elif args.step == "train":
        step_train(args.skill, args.seed)
    elif args.step == "train-joint-downproj":
        step_train_joint_downproj(args.seed)
    elif args.step == "export":
        step_export()


if __name__ == "__main__":
    main()
