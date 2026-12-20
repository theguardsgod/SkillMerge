#!/usr/bin/env python3
"""Export the 6 Stage-2B Reviewer-Proofing Ablation Adapters (CPU, ~30s):
  1. Iso-Rank SVD compression of SkillVec Native (r=16, P_think, Plain Sum, rank=80):
     - sv_r16_sum_svd_r16 (rank=16)
     - sv_r16_sum_svd_r8  (rank=8)
  2. Iso-Rank SVD compression of Native SFT OPCM (seed0, alpha=0.5, rank=80):
     - opcm_s0_svd_r16    (rank=16)
     - opcm_s0_svd_r8     (rank=8)
  3. SkillVec Baseline Fairness Ablations (exact rank=80 -> padded to 128):
     - sv_r16_qonly_sum    (Q-only, no P)
     - sv_r16_pnothink_sum (Q + P_nothink)

Also logs exact SVD energy retention/loss (eloss_r8, eloss_r16, effective rank)
and P_nothink energy removed on 3-seed Core (r=16).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import save_file

sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    "/data/liuchenyu/SkillMerge/scripts",
]

from skillvec import combine, common_inputs, lora, skill_vector  # noqa: E402

SM_WORK = Path("/data/liuchenyu/SkillMerge/work")
RUNS_ROOT = SM_WORK / "runs/qwen35_9b"
AD_2B = SM_WORK / "adapters/stage2b"
OUT_ROOT = SM_WORK / "adapters/stage2b_ablations"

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


def svd_compress_with_diag(
    factors: lora.Factors, active_rank: int, target_ranks: Tuple[int, ...] = (16, 8)
) -> Tuple[Dict[int, lora.Factors], dict]:
    compressed: Dict[int, lora.Factors] = {r: {} for r in target_ranks}
    total_e2 = 0.0
    kept_e2 = {r: 0.0 for r in target_ranks}
    eff_ranks: List[float] = []

    for key in sorted(factors):
        b, a = factors[key]
        # Verify tail beyond active_rank is zero if padded
        if b.shape[1] > active_rank:
            assert float(b[:, active_rank:].abs().max()) == 0.0
            assert float(a[active_rank:, :].abs().max()) == 0.0
            b = b[:, :active_rank]
            a = a[:active_rank, :]
        u, s, v = skill_vector.lowrank_svd(b.float(), a.float())
        s2 = (s.double() ** 2)
        e_tot = float(s2.sum())
        total_e2 += e_tot
        if e_tot > 0:
            p = (s2 / e_tot).clamp_min(1e-30)
            eff_ranks.append(float(torch.exp(-(p * torch.log(p)).sum())))
        for r in target_ranks:
            keep = min(r, s.shape[0])
            kept_e2[r] += float(s2[:keep].sum())
            br = u[:, :keep] * s[:keep]
            ar = v[:, :keep].T
            if keep < r:
                br = torch.cat([br, torch.zeros(br.shape[0], r - keep)], dim=1)
                ar = torch.cat([ar, torch.zeros(r - keep, ar.shape[1])], dim=0)
            compressed[r][key] = (br, ar)

    diag = {
        "modules": len(factors),
        "mean_eff_rank": round(sum(eff_ranks) / max(len(eff_ranks), 1), 3),
        "total_frob_sq": round(total_e2, 4),
    }
    for r in target_ranks:
        retained = kept_e2[r] / max(total_e2, 1e-30)
        diag[f"retained_frac_r{r}"] = round(retained, 6)
        diag[f"eloss_frac_r{r}"] = round(1.0 - retained, 6)
    return compressed, diag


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


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # 1. Iso-Rank SVD compression of sv_r16_sum and opcm_s0 (rank=80 -> r=16 & r=8)
    for src_name in ("sv_r16_sum", "opcm_s0"):
        f_src = lora.load_factors(AD_2B / src_name)
        comp, diag = svd_compress_with_diag(f_src, active_rank=80, target_ranks=(16, 8))
        for r in (16, 8):
            out_name = f"{src_name}_svd_r{r}"
            save_vllm_factors(
                OUT_ROOT / out_name,
                comp[r],
                pad_rank=r,
                meta={"source": src_name, "svd_target_rank": r, "eloss_frac": diag[f"eloss_frac_r{r}"]},
            )
        report[f"svd_{src_name}"] = diag
        print(
            f"[SVD] {src_name}: eff_rank={diag['mean_eff_rank']}, "
            f"eloss_r16={diag['eloss_frac_r16']*100:.2f}%, eloss_r8={diag['eloss_frac_r8']*100:.2f}%",
            flush=True,
        )

    # 2. SkillVec Fairness Ablations: Q-only (no P) and Q + P_nothink (rank=80 -> 128)
    p_nothink = common_inputs.load(SM_WORK / "common_inputs/qwen35_9b_nothink")
    all_runs: Dict[str, List[lora.Factors]] = {
        s: [lora.load_factors(RUNS_ROOT / s / f"seed{sd}") for sd in (0, 1, 2)] for s in SKILLS
    }
    core_r16_parts = [skill_vector.core(all_runs[s], rank=16) for s in SKILLS]
    sv_pnothink_parts = [skill_vector.remove_common_inputs(c, p_nothink) for c in core_r16_parts]

    e_pnothink_core = energy_removed_by_p(core_r16_parts, p_nothink)
    report["diag_core_r16_pnothink_energy_removed_frac"] = round(e_pnothink_core, 6)
    print(f"[DIAG] Native SFT 3-seed Core (r=16) energy removed by P_nothink: {e_pnothink_core*100:.2f}%", flush=True)

    save_vllm_factors(
        OUT_ROOT / "sv_r16_qonly_sum",
        combine.add(core_r16_parts),
        pad_rank=128,
        meta={"method": "skillvec_r16_qonly_sum", "p": "none", "rank": 80},
    )
    save_vllm_factors(
        OUT_ROOT / "sv_r16_pnothink_sum",
        combine.add(sv_pnothink_parts),
        pad_rank=128,
        meta={"method": "skillvec_r16_pnothink_sum", "p": "qwen35_9b_nothink", "rank": 80},
    )
    report["elapsed_s"] = round(time.time() - t0, 1)
    (OUT_ROOT / "export_ablations_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"EXPORT_ABLATIONS_ALL_OK in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
