#!/usr/bin/env python3
"""Stage 2B Export: Extract SkillVec (r=16 & r=8, Sum & Mean) + Full Merging Baselines
(Sum, Avg, TIES, OPCM, Iso-C, MagMax, MC-KnOTS 0.35) on both seed0 and 3-seed mean
from the 15 native Qwen3.5-9B ALFWorld SFT LoRAs + Joint SFT.

All low-rank adapters are exported with clean vLLM-compatible adapter_config.json (scale=1.0,
BF16, zero-padded to rank 16/64/128) while dense merges (TIES, MagMax) are saved as exact
upstream skillvec.baselines recipes for skillvec.materialize.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import load_file, save_file

sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    "/data/liuchenyu/ParametricSkills/inference/src",
    "/data/liuchenyu/SkillMerge/scripts",
]

from parametric_skills import merge_adapters  # noqa: E402
from skillvec import baselines, combine, common_inputs, lora, skill_vector  # noqa: E402

SM_WORK = Path("/data/liuchenyu/SkillMerge/work")
RUNS_ROOT = SM_WORK / "runs/qwen35_9b"
OUT_ROOT = SM_WORK / "adapters/stage2b"

SKILLS = ["pick_and_place", "look_at_obj_in_light", "clean", "heat", "cool"]
TARGET_MODULES = [
    "down_proj",
    "gate_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "k_proj",
    "o_proj",
    "out_proj",
    "q_proj",
    "up_proj",
    "v_proj",
]


def vllm_adapter_cfg(rank: int) -> dict:
    return {
        "base_model_name_or_path": "Qwen/Qwen3.5-9B",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "target_modules": TARGET_MODULES,
        "task_type": "CAUSAL_LM",
    }


def save_vllm_factors(out_dir: Path, factors: lora.Factors, pad_rank: int, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for key in sorted(factors):
        b, a = factors[key]
        cur_r = a.shape[0]
        assert b.shape[1] == cur_r and cur_r <= pad_rank, f"{key}: rank {cur_r} > {pad_rank}"
        if cur_r < pad_rank:
            b = torch.cat([b, torch.zeros(b.shape[0], pad_rank - cur_r, dtype=b.dtype)], dim=1)
            a = torch.cat([a, torch.zeros(pad_rank - cur_r, a.shape[1], dtype=a.dtype)], dim=0)
        bt = b.detach().cpu().to(torch.bfloat16).contiguous()
        at = a.detach().cpu().to(torch.bfloat16).contiguous()
        assert torch.isfinite(bt).all() and torch.isfinite(at).all(), f"Non-finite in {out_dir}:{key}"
        sd[f"{key}.lora_B.weight"] = bt
        sd[f"{key}.lora_A.weight"] = at
    assert len(sd) == 496, f"Expected 496 tensors, got {len(sd)}"
    save_file(sd, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(vllm_adapter_cfg(pad_rank), indent=2) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def factors_to_peft_sd(factors: lora.Factors) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    for key, (b, a) in factors.items():
        sd[f"{key}.lora_B.weight"] = b.float()
        sd[f"{key}.lora_A.weight"] = a.float()
    return sd


def peft_sd_to_factors(sd: Dict[str, torch.Tensor]) -> lora.Factors:
    keys = sorted({k[: -len(".lora_A.weight")] for k in sd if k.endswith(".lora_A.weight")})
    return {k: (sd[f"{k}.lora_B.weight"].float(), sd[f"{k}.lora_A.weight"].float()) for k in keys}


def scale_factors(factors: lora.Factors, scale: float) -> lora.Factors:
    return {k: (b * scale, a) for k, (b, a) in factors.items()}


def energy_removed_by_p(factors_list: List[lora.Factors], directions: Dict[str, torch.Tensor]) -> float:
    before_sq, after_sq = 0.0, 0.0
    for f in factors_list:
        for key, (b, a) in f.items():
            p = directions[key].double()
            bd, ad = b.double(), a.double()
            btb = bd.T @ bd
            before_sq += float((btb * (ad @ ad.T)).sum())
            a_ed = ad - (ad @ p) @ p.T
            after_sq += float((btb * (a_ed @ a_ed.T)).sum())
    return 1.0 - (after_sq / max(before_sq, 1e-30))


def mean3_rank16(runs: List[lora.Factors]) -> lora.Factors:
    """Optimal Frobenius rank-16 SVD of the 3-seed mean update (1/3) sum_i Delta W_i (no Q/P editing)."""
    out: lora.Factors = {}
    for key in lora.same_modules(runs):
        pairs = [r[key] for r in runs]
        mean_b = torch.cat([b for b, _ in pairs], dim=1) / len(pairs)
        mean_a = torch.cat([a for _, a in pairs], dim=0)
        out[key] = skill_vector.refactor(mean_b, mean_a, rank=16)
    return out


def export_baseline_suite(
    tag_suffix: str,
    five_dirs: List[Path],
    five_factors: List[lora.Factors],
) -> dict:
    """Export Sum, Avg, OPCM, Iso-C (r=80->128), MC-KnOTS 0.35 (r=16, a=1.0 & a=0.8),
    and TIES / MagMax recipes (for skillvec.materialize) from 5 rank-16 adapters."""
    keys = lora.same_modules(five_factors)
    info = {}

    # 1. Sum (r=80->128)
    save_vllm_factors(
        OUT_ROOT / f"sum_{tag_suffix}",
        combine.add(five_factors),
        pad_rank=128,
        meta={"method": "sum", "source": tag_suffix, "rank": 80},
    )
    info["sum"] = "ok"

    # 2. Avg (r=80->128)
    avg_f = {k: baselines.avg_factors([v[k] for v in five_factors]) for k in keys}
    save_vllm_factors(
        OUT_ROOT / f"avg_{tag_suffix}",
        avg_f,
        pad_rank=128,
        meta={"method": "avg", "source": tag_suffix, "rank": 80},
    )
    info["avg"] = "ok"

    # 3. OPCM (alpha=0.5, exact upstream opcm_sequence, r=80->128)
    opcm_usv, opcm_log = baselines.opcm_sequence(five_factors, keys, alpha=0.5)
    opcm_f = {k: baselines.padded(*opcm_usv[k], rank=80) for k in keys}
    save_vllm_factors(
        OUT_ROOT / f"opcm_{tag_suffix}",
        opcm_f,
        pad_rank=128,
        meta={"method": "opcm", "alpha": 0.5, "source": tag_suffix, "log": opcm_log},
    )
    info["opcm"] = {"last_lambda": opcm_log[-1]["lambda"]}

    # 4. Iso-C (alpha=1.0, exact upstream isoc_usv, r=80->128)
    isoc_f = {}
    for k in keys:
        u, flat, v, _ = baselines.isoc_usv([f[k] for f in five_factors], alpha=1.0)
        isoc_f[k] = baselines.padded(u, flat, v, rank=80)
    save_vllm_factors(
        OUT_ROOT / f"isoc_{tag_suffix}",
        isoc_f,
        pad_rank=128,
        meta={"method": "isoc", "alpha": 1.0, "source": tag_suffix},
    )
    info["isoc"] = "ok"

    # 5. MC-KnOTS 0.35 damped (r=16, alpha=1.0 and alpha=0.8)
    five_peft_sds = [factors_to_peft_sd(f) for f in five_factors]
    for a_tag, a_val in (("a10", 1.0), ("a08", 0.8)):
        diag: dict = {}
        merged_sd = merge_adapters(
            five_peft_sds,
            method="mc_knots",
            alpha=a_val,
            residual_strength=0.35,
            target_rank=16,
            diagnostics=diag,
        )
        save_vllm_factors(
            OUT_ROOT / f"mcknots035_{tag_suffix}_{a_tag}",
            peft_sd_to_factors(merged_sd),
            pad_rank=16,
            meta={"method": "mc_knots", "residual_strength": 0.35, "alpha": a_val, "source": tag_suffix},
        )
    info["mc_knots_035"] = "ok (a10, a08)"

    # 6. Dense recipes: TIES (keep=0.2, lam=1.0) & MagMax (lam=0.5) via exact upstream baselines CLI format
    for method in ("ties", "magmax"):
        rdir = OUT_ROOT / f"{method}_{tag_suffix}"
        if not (rdir / "merge.json").exists():
            baselines.main([method, "--adapters", *[str(p) for p in five_dirs], "--out", str(rdir)])
    info["dense_recipes"] = "ok (ties, magmax)"
    return info


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    p_think = common_inputs.load(SM_WORK / "common_inputs/qwen35_9b_think")
    p_nothink = common_inputs.load(SM_WORK / "common_inputs/qwen35_9b_nothink")
    print(f"Loaded P_think ({len(p_think)}) and P_nothink ({len(p_nothink)})", flush=True)

    # Load all 15 native SFT LoRAs (scale alpha/r = 2.0 already absorbed into B)
    all_runs: Dict[str, List[lora.Factors]] = {}
    for s in SKILLS:
        all_runs[s] = [lora.load_factors(RUNS_ROOT / s / f"seed{sd}") for sd in (0, 1, 2)]
        print(f"Loaded {s} x3 seeds ({len(all_runs[s][0])} modules)", flush=True)

    # Diagnostic: energy removed by P_think & P_nothink on native SFT LoRAs vs Stage-2A hypernetwork (1.2-1.4%)
    s0_factors = [all_runs[s][0] for s in SKILLS]
    e_think_s0 = energy_removed_by_p(s0_factors, p_think)
    e_nothink_s0 = energy_removed_by_p(s0_factors, p_nothink)
    print(
        f"[DIAG] Native SFT seed0 energy removed: P_think={e_think_s0*100:.2f}%, P_nothink={e_nothink_s0*100:.2f}%",
        flush=True,
    )

    # 1. Export clean vLLM-compatible single-skill seed0 adapters (for Oracle routing) + Joint SFT
    s0_vllm_dirs: List[Path] = []
    for s in SKILLS:
        d = OUT_ROOT / "oracle_s0" / f"alf-{s}"
        save_vllm_factors(d, all_runs[s][0], pad_rank=16, meta={"skill": s, "seed": 0})
        s0_vllm_dirs.append(d)

    joint_f = lora.load_factors(RUNS_ROOT / "joint_alf5/seed0")
    save_vllm_factors(OUT_ROOT / "joint_s0", joint_f, pad_rank=16, meta={"skill": "joint_alf5", "seed": 0})

    # 2. Export 3-seed optimal rank-16 mean per skill (clean PEFT folders for 3-seed baselines)
    m3_factors: List[lora.Factors] = []
    m3_vllm_dirs: List[Path] = []
    for s in SKILLS:
        f3 = mean3_rank16(all_runs[s])
        d = OUT_ROOT / "mean3s" / f"alf-{s}"
        save_vllm_factors(d, f3, pad_rank=16, meta={"skill": s, "type": "3seed_mean_svd_r16"})
        m3_factors.append(f3)
        m3_vllm_dirs.append(d)

    # 3. Export SkillVec (Q + P_think): r=16 (exact paper) & r=8 (iso-rank), both Plain Sum and 1/5 Mean
    sv_r16_parts = [skill_vector.skill_vector(all_runs[s], p_think, rank=16) for s in SKILLS]
    sv_r8_parts = [skill_vector.skill_vector(all_runs[s], p_think, rank=8) for s in SKILLS]

    core_r16_parts = [skill_vector.core(all_runs[s], rank=16) for s in SKILLS]
    e_think_core = energy_removed_by_p(core_r16_parts, p_think)
    print(f"[DIAG] Native SFT 3-seed Core (r=16) energy removed by P_think: {e_think_core*100:.2f}%", flush=True)

    save_vllm_factors(
        OUT_ROOT / "sv_r16_sum",
        combine.add(sv_r16_parts),
        pad_rank=128,
        meta={"method": "skillvec_r16_sum", "p": "qwen35_9b_think", "rank": 80},
    )
    save_vllm_factors(
        OUT_ROOT / "sv_r16_mean",
        scale_factors(combine.add(sv_r16_parts), 0.2),
        pad_rank=128,
        meta={"method": "skillvec_r16_mean", "p": "qwen35_9b_think", "rank": 80, "scale": 0.2},
    )
    save_vllm_factors(
        OUT_ROOT / "sv_r8_sum",
        combine.add(sv_r8_parts),
        pad_rank=64,
        meta={"method": "skillvec_r8_sum", "p": "qwen35_9b_think", "rank": 40},
    )
    save_vllm_factors(
        OUT_ROOT / "sv_r8_mean",
        scale_factors(combine.add(sv_r8_parts), 0.2),
        pad_rank=64,
        meta={"method": "skillvec_r8_mean", "p": "qwen35_9b_think", "rank": 40, "scale": 0.2},
    )
    print("[EXPORT] SkillVec r=16 (sum/mean) & r=8 (sum/mean) OK", flush=True)

    # 4. Export full baseline suites on seed0 AND 3-seed mean
    s0_info = export_baseline_suite("s0", s0_vllm_dirs, s0_factors)
    print(f"[EXPORT] seed0 baselines OK: {s0_info}", flush=True)
    m3_info = export_baseline_suite("3s", m3_vllm_dirs, m3_factors)
    print(f"[EXPORT] 3-seed baselines OK: {m3_info}", flush=True)

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "diag_energy_removed_frac": {
            "native_sft_s0_pthink": round(e_think_s0, 6),
            "native_sft_s0_pnothink": round(e_nothink_s0, 6),
            "native_sft_core_r16_pthink": round(e_think_core, 6),
        },
        "s0_baselines": s0_info,
        "3s_baselines": m3_info,
    }
    (OUT_ROOT / "export_stage2b_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"EXPORT_STAGE2B_ALL_OK in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
