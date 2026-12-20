#!/usr/bin/env python3
"""Route 3: Export all 4-Skill Enterprise Copilot Native SFT Merges (Qwen3.5-4B).

Reuses exact Stage-1 `squad` (seeds 0,1,2), `safety` (seeds 0,1,2), and `common_inputs.safetensors` (P),
combined with newly trained `tool_calling` (seeds 0,1,2), `ifeval` (seeds 0,1,2), and `joint_4skill` (seed0).

Exports:
  - SkillVec Native 4-skill: `sv_4skill_sum` (Q+P+Add, r=64), `sv_4skill_qonly_sum` (Q-only, r=64),
    `sv_4skill_sum_svd_r16` (r=16), `sv_4skill_sum_svd_r8` (r=8)
  - Native SFT baselines (seed0, fixed order [squad, safety, tool_calling, ifeval]):
    `opcm_4skill_s0` (r=64), `opcm_4skill_s0_svd_r8` (r=8), `avg_4skill_s0` (r=64),
    `sum_4skill_s0` (r=64), `isoc_4skill_s0` (r=64), `mcknots035_4skill_s0` (r=16)
  - Dense folded checkpoints (`skillvec.materialize`): `ties_4skill_s0`, `magmax_4skill_s0`
"""
from __future__ import annotations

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
from skillvec import baselines, combine, common_inputs, lora, materialize, skill_vector  # noqa: E402

BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-4B")
SV_WORK = Path("/data/liuchenyu/SkillVec/work")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")

P_DIR = SV_WORK / "common_inputs/qwen35_4b"
AD_OUT = R3_WORK / "adapters/native_4skill"
FOLDED_OUT = R3_WORK / "folded"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]


def skill_run_dir(skill: str, seed: int) -> Path:
    if skill in ("squad", "safety"):
        return SV_WORK / f"runs/qwen35_4b/{skill}/seed{seed}"
    return R3_WORK / f"runs/qwen35_4b/{skill}/seed{seed}"


def vllm_adapter_cfg(rank: int) -> dict:
    return {
        "base_model_name_or_path": "Qwen/Qwen3.5-4B",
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
        sd[f"{key}.lora_B.weight"] = b.detach().cpu().float()
        sd[f"{key}.lora_A.weight"] = a.detach().cpu().float()
    return sd


def peft_sd_to_factors(sd: Dict[str, torch.Tensor]) -> lora.Factors:
    out: lora.Factors = {}
    for k in sorted(sd):
        if k.endswith(".lora_A.weight"):
            prefix = k[: -len(".lora_A.weight")]
            out[prefix] = (sd[f"{prefix}.lora_B.weight"].float(), sd[k].float())
    return out


def svd_truncate(factors: lora.Factors, target_rank: int) -> tuple[lora.Factors, dict]:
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
    diag = {
        "target_rank": target_rank,
        "energy_loss": round(1.0 - kept_sq / max(tot_sq, 1e-30), 6),
        "mean_eff_rank": round(sum(eff_ranks) / max(len(eff_ranks), 1), 4),
    }
    return out, diag


def energy_removed_by_p(factors: lora.Factors, directions: Dict[str, torch.Tensor]) -> float:
    before_sq, after_sq = 0.0, 0.0
    for key, (b, a) in factors.items():
        p = directions[key].double()
        bd, ad = b.double(), a.double()
        btb = bd.T @ bd
        before_sq += float((btb * (ad @ ad.T)).sum())
        a_ed = ad - (ad @ p) @ p.T
        after_sq += float((btb * (a_ed @ a_ed.T)).sum())
    return 1.0 - (after_sq / max(before_sq, 1e-30))


def main() -> None:
    t0 = time.time()
    directions = common_inputs.load(P_DIR)
    report: dict = {"skills": SKILLS, "per_skill_p_energy_removed": {}, "svd_diagnostics": {}}

    # Load all 4 x 3 runs and seed0 runs
    all_runs: Dict[str, List[lora.Factors]] = {}
    seed0_dirs: List[Path] = []
    seed0_factors: List[lora.Factors] = []
    for sk in SKILLS:
        runs = []
        for sd in (0, 1, 2):
            p = skill_run_dir(sk, sd)
            assert (p / "adapter_model.safetensors").exists(), f"Missing adapter: {p}"
            f = lora.load_factors(p)
            runs.append(f)
            if sd == 0:
                seed0_dirs.append(p)
                seed0_factors.append(f)
        all_runs[sk] = runs

    # 1. SkillVec extraction (Q-only and Q+P) for all 4 skills
    cores, svs = [], []
    for sk in SKILLS:
        c = skill_vector.core(all_runs[sk], rank=16)
        sv = skill_vector.remove_common_inputs(c, directions)
        report["per_skill_p_energy_removed"][sk] = round(energy_removed_by_p(c, directions), 6)
        cores.append(c)
        svs.append(sv)
        sv_out = R3_WORK / "skill_vectors/qwen35_4b" / sk
        save_vllm_factors(sv_out, sv, pad_rank=16, meta={"skill": sk, "method": "skillvec_single", "rank": 16})

    sv_sum = combine.add(svs)
    save_vllm_factors(AD_OUT / "sv_4skill_sum", sv_sum, pad_rank=64, meta={"method": "skillvec_sum", "rank": 64})
    qonly_sum = combine.add(cores)
    save_vllm_factors(AD_OUT / "sv_4skill_qonly_sum", qonly_sum, pad_rank=64, meta={"method": "skillvec_qonly_sum", "rank": 64})

    for r in (16, 8):
        trunc, diag = svd_truncate(sv_sum, target_rank=r)
        save_vllm_factors(AD_OUT / f"sv_4skill_sum_svd_r{r}", trunc, pad_rank=r, meta={"method": f"skillvec_svd_r{r}", **diag})
        report["svd_diagnostics"][f"sv_4skill_sum_svd_r{r}"] = diag

    # 2. Native SFT baselines (seed0, exact upstream settings)
    keys = lora.same_modules(seed0_factors)
    save_vllm_factors(AD_OUT / "sum_4skill_s0", combine.add(seed0_factors), pad_rank=64, meta={"method": "sum", "rank": 64})

    avg_f = {k: baselines.avg_factors([v[k] for v in seed0_factors]) for k in keys}
    save_vllm_factors(AD_OUT / "avg_4skill_s0", avg_f, pad_rank=64, meta={"method": "avg", "rank": 64})

    opcm_usv, opcm_log = baselines.opcm_sequence(seed0_factors, keys, alpha=0.5)
    opcm_f = {k: baselines.padded(*opcm_usv[k], rank=64) for k in keys}
    save_vllm_factors(AD_OUT / "opcm_4skill_s0", opcm_f, pad_rank=64, meta={"method": "opcm", "alpha": 0.5, "log": opcm_log})
    opcm_r8, diag_opcm_r8 = svd_truncate(opcm_f, target_rank=8)
    save_vllm_factors(AD_OUT / "opcm_4skill_s0_svd_r8", opcm_r8, pad_rank=8, meta={"method": "opcm_svd_r8", **diag_opcm_r8})
    report["svd_diagnostics"]["opcm_4skill_s0_svd_r8"] = diag_opcm_r8

    isoc_f = {}
    for k in keys:
        u, flat, v, _ = baselines.isoc_usv([f[k] for f in seed0_factors], alpha=1.0)
        isoc_f[k] = baselines.padded(u, flat, v, rank=64)
    save_vllm_factors(AD_OUT / "isoc_4skill_s0", isoc_f, pad_rank=64, meta={"method": "isoc", "alpha": 1.0})

    # Native SFT MC-KnOTS 0.35 (r=16, alpha=1.0)
    peft_sds = [factors_to_peft_sd(f) for f in seed0_factors]
    mck_sd = merge_adapters(peft_sds, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=16)
    save_vllm_factors(AD_OUT / "mcknots035_4skill_s0", peft_sd_to_factors(mck_sd), pad_rank=16, meta={"method": "mc_knots_035", "alpha": 1.0})

    # Dense baselines: TIES (keep=0.2, lam=1.0) & MagMax (lam=0.5) -> fold into dense checkpoints
    for method in ("ties", "magmax"):
        rdir = R3_WORK / "baselines" / f"{method}_4skill_s0"
        if not (rdir / "merge.json").exists():
            baselines.main([method, "--adapters", *[str(p) for p in seed0_dirs], "--out", str(rdir)])
        fdir = FOLDED_OUT / f"{method}_4skill_s0"
        receipt = FOLDED_OUT / f"{method}_4skill_s0.receipt.json"
        if not receipt.exists():
            if fdir.exists():
                shutil.rmtree(fdir)
            print(f"[FOLD] Materializing {method}_4skill_s0 -> {fdir} ...", flush=True)
            materialize.main([
                "--model", "qwen35_4b",
                "--base", str(BASE_MODEL),
                "--adapter", str(rdir),
                "--out", str(fdir),
            ])

    report["elapsed_s"] = round(time.time() - t0, 1)
    rep_path = R3_WORK / "results/export_route3_native_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[EXPORT_NATIVE] DONE in {report['elapsed_s']}s; report={rep_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
