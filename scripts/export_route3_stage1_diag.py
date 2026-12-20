#!/usr/bin/env python3
"""Route 3 Stage 1: Per-Projection Geometry X-Ray + Zero-Training Adapter Exports (Qwen3.5-4B).

Part 1 — Exact FP64 Geometry & P-Energy X-Ray across 5 paradigms:
  - native_s0 (4 single-skill Native SFT LoRAs, r=16)
  - sv_qonly  (SkillVec Q-only cores, r=16)
  - sv_qp     (SkillVec Q+P vectors, r=16)
  - r2a_opfrob_ma (Hypernetwork op_frob + MA singles, r=8)
  - r1_flat_ma    (Hypernetwork flat + MA singles, r=8)
  Reports unweighted vs energy-weighted op_frob_cos, flat A/B cos, norm share,
  and fraction of operator energy living inside P per projection type!

Part 2 — Zero-Training Diagnostic Adapters (9 models -> adapters/stage1_diag/):
  1. sv_4skill_sum_svd_r32      (Missing equal-rank-32 SkillVec baseline)
  2. r2a_postP_opsum_r8         (A1: post-hoc I-PP^T, scale 0.25, r=8)
  3. r2a_postP_opsum_r32        (A2: post-hoc I-PP^T, scale 0.25, r=32)
  4. r2a_postP_mcknots035       (A2b: post-hoc I-PP^T, MC-KnOTS 0.35, r=8)
  5. r2a_scale0375_opsum_r8     (A3: no P, scale 0.375, r=8)
  6. r2a_scale050_opsum_r8      (A4: no P, scale 0.50, r=8)
  7. r2a_postP_scale050_opsum_r8 (A5: post-hoc I-PP^T, scale 0.50, r=8)
  8. r2a_postP_scale100_opsum_r8 (A6: post-hoc I-PP^T, scale 1.00, r=8)
  9. r2a_postP_single_ifeval    (A7: post-hoc I-PP^T on r2a_opfrob_ma_single_ifeval, r=8)
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    "/data/liuchenyu/ParametricSkills/inference/src",
]

from parametric_skills import merge_adapters  # noqa: E402
from skillvec import combine, common_inputs, lora, skill_vector  # noqa: E402

SV_WORK = Path("/data/liuchenyu/SkillVec/work")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
P_DIR = SV_WORK / "common_inputs/qwen35_4b"
HN_AD = R3_WORK / "adapters/hypernet_4b"
NAT_AD = R3_WORK / "adapters/native_4skill"
OUT_AD = R3_WORK / "adapters/stage1_diag"
RES_DIR = R3_WORK / "results"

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


def scale_factors(factors: lora.Factors, scale: float) -> lora.Factors:
    return {k: (b * float(scale), a.clone()) for k, (b, a) in factors.items()}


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


def analyze_set_geometry(
    name: str,
    factors_list: List[lora.Factors],
    directions: Dict[str, torch.Tensor],
) -> dict:
    keys = lora.same_modules(factors_list)
    n = len(factors_list)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    by_proj = defaultdict(lambda: {
        "count": 0,
        "op_cos": [],
        "a_cos": [],
        "b_cos": [],
        "energy_sum": 0.0,
        "p_removed_sum": 0.0,
        "weighted_op_cos_num": 0.0,
        "weighted_op_cos_den": 0.0,
        "per_skill_energy": [0.0] * n,
    })

    tot_energy = 0.0
    tot_p_removed = 0.0
    unw_op_cos_all = []
    ew_op_cos_num = 0.0
    ew_op_cos_den = 0.0
    per_skill_before = [0.0] * n
    per_skill_after = [0.0] * n
    pair_op_cos_sum = [0.0] * len(pairs)
    pair_ew_num = [0.0] * len(pairs)
    pair_ew_den = [0.0] * len(pairs)

    for key in keys:
        proj = key.rsplit(".", 1)[-1]
        p_mat = directions[key].double()
        bs = [f[key][0].double() for f in factors_list]
        as_ = [f[key][1].double() for f in factors_list]

        # Exact operator Frobenius norms & P-energy removed
        norms_sq = []
        mod_energy = 0.0
        mod_p_rem = 0.0
        for idx in range(n):
            btb = bs[idx].T @ bs[idx]
            e_b = float((btb * (as_[idx] @ as_[idx].T)).sum())
            a_ed = as_[idx] - (as_[idx] @ p_mat) @ p_mat.T
            e_a = float((btb * (a_ed @ a_ed.T)).sum())
            norms_sq.append(max(e_b, 0.0))
            mod_energy += e_b
            mod_p_rem += max(e_b - e_a, 0.0)
            per_skill_before[idx] += e_b
            per_skill_after[idx] += e_a
            by_proj[proj]["per_skill_energy"][idx] += e_b

        mean_e = mod_energy / n
        tot_energy += mean_e
        tot_p_removed += mod_p_rem / n

        # Pairwise exact op_frob_cos + flat A/B cos on this module
        op_c_list, a_c_list, b_c_list = [], [], []
        for pidx, (i, j) in enumerate(pairs):
            denom = math.sqrt(max(norms_sq[i] * norms_sq[j], 1e-30))
            inner = float(((bs[i].T @ bs[j]) * (as_[i] @ as_[j].T)).sum())
            oc = max(-1.0, min(1.0, inner / denom))
            op_c_list.append(oc)
            pair_op_cos_sum[pidx] += oc
            w_pair = math.sqrt(max(norms_sq[i] * norms_sq[j], 0.0))
            pair_ew_num[pidx] += w_pair * oc
            pair_ew_den[pidx] += w_pair

            va_i = as_[i].reshape(-1)
            va_j = as_[j].reshape(-1)
            vb_i = bs[i].reshape(-1)
            vb_j = bs[j].reshape(-1)
            a_c_list.append(float(F.cosine_similarity(va_i, va_j, dim=0)))
            b_c_list.append(float(F.cosine_similarity(vb_i, vb_j, dim=0)))

        mod_op_cos = sum(op_c_list) / len(op_c_list)
        unw_op_cos_all.append(mod_op_cos)
        ew_op_cos_num += mean_e * mod_op_cos
        ew_op_cos_den += mean_e

        rec = by_proj[proj]
        rec["count"] += 1
        rec["op_cos"].append(mod_op_cos)
        rec["a_cos"].append(sum(a_c_list) / len(a_c_list))
        rec["b_cos"].append(sum(b_c_list) / len(b_c_list))
        rec["energy_sum"] += mean_e
        rec["p_removed_sum"] += mod_p_rem / n
        rec["weighted_op_cos_num"] += mean_e * mod_op_cos
        rec["weighted_op_cos_den"] += mean_e

    # Global flat A/B cosine across all 248 modules
    flat_a = [torch.cat([f[k][1].double().reshape(-1) for k in keys]) for f in factors_list]
    flat_b = [torch.cat([f[k][0].double().reshape(-1) for k in keys]) for f in factors_list]
    g_a_cos = sum(float(F.cosine_similarity(flat_a[i], flat_a[j], dim=0)) for i, j in pairs) / len(pairs)
    g_b_cos = sum(float(F.cosine_similarity(flat_b[i], flat_b[j], dim=0)) for i, j in pairs) / len(pairs)

    proj_table = {}
    for proj in sorted(by_proj):
        r = by_proj[proj]
        proj_table[proj] = {
            "layers": r["count"],
            "energy_share_pct": round(100.0 * r["energy_sum"] / max(tot_energy, 1e-30), 2),
            "mean_frob_norm": round(math.sqrt(r["energy_sum"] / max(r["count"], 1)), 4),
            "unweighted_op_frob_cos": round(sum(r["op_cos"]) / r["count"], 4),
            "energy_weighted_op_frob_cos": round(r["weighted_op_cos_num"] / max(r["weighted_op_cos_den"], 1e-30), 4),
            "mean_a_cos": round(sum(r["a_cos"]) / r["count"], 4),
            "mean_b_cos": round(sum(r["b_cos"]) / r["count"], 4),
            "p_energy_removed_pct": round(100.0 * r["p_removed_sum"] / max(r["energy_sum"], 1e-30), 2),
        }

    pair_table = {}
    for pidx, (i, j) in enumerate(pairs):
        pair_table[f"{SKILLS[i]}__vs__{SKILLS[j]}"] = {
            "unweighted_op_cos": round(pair_op_cos_sum[pidx] / len(keys), 4),
            "energy_weighted_op_cos": round(pair_ew_num[pidx] / max(pair_ew_den[pidx], 1e-30), 4),
        }

    return {
        "name": name,
        "mean_single_total_frob": round(math.sqrt(tot_energy), 4),
        "per_skill_total_frob": {SKILLS[i]: round(math.sqrt(per_skill_before[i]), 4) for i in range(n)},
        "per_skill_p_removed_pct": {
            SKILLS[i]: round(100.0 * (1.0 - per_skill_after[i] / max(per_skill_before[i], 1e-30)), 2)
            for i in range(n)
        },
        "global_p_removed_pct": round(100.0 * tot_p_removed / max(tot_energy, 1e-30), 2),
        "unweighted_op_frob_cos": round(sum(unw_op_cos_all) / len(unw_op_cos_all), 4),
        "energy_weighted_op_frob_cos": round(ew_op_cos_num / max(ew_op_cos_den, 1e-30), 4),
        "global_flat_a_cos": round(g_a_cos, 4),
        "global_flat_b_cos": round(g_b_cos, 4),
        "pairs": pair_table,
        "by_proj": proj_table,
    }


def main() -> None:
    t0 = time.time()
    directions = common_inputs.load(P_DIR)

    # Load all 5 single-skill sets
    native_s0 = [lora.load_factors(skill_run_dir(sk, 0)) for sk in SKILLS]
    sv_qp = [lora.load_factors(R3_WORK / "skill_vectors/qwen35_4b" / sk) for sk in SKILLS]
    # Reconstruct sv_qonly cores from 3 seeds
    sv_qonly = []
    for sk in SKILLS:
        runs = [lora.load_factors(skill_run_dir(sk, sd)) for sd in (0, 1, 2)]
        sv_qonly.append(skill_vector.core(runs, rank=16))
    r2a_singles = [lora.load_factors(HN_AD / f"r2a_opfrob_ma_single_{sk}") for sk in SKILLS]
    r1_singles = [lora.load_factors(HN_AD / f"r1_flat_ma_single_{sk}") for sk in SKILLS]

    # Part 1: Full Per-Projection Geometry & P-Energy X-Ray
    xray = {
        "native_s0": analyze_set_geometry("native_s0", native_s0, directions),
        "sv_qonly": analyze_set_geometry("sv_qonly", sv_qonly, directions),
        "sv_qp": analyze_set_geometry("sv_qp", sv_qp, directions),
        "r2a_opfrob_ma": analyze_set_geometry("r2a_opfrob_ma", r2a_singles, directions),
        "r1_flat_ma": analyze_set_geometry("r1_flat_ma", r1_singles, directions),
    }

    # Part 2: Export all 9 Stage 1 Zero-Training Adapters
    OUT_AD.mkdir(parents=True, exist_ok=True)
    export_diag: dict = {}

    # 1. Missing baseline: sv_4skill_sum_svd_r32
    sv_sum = lora.load_factors(NAT_AD / "sv_4skill_sum")
    sv_r32, d_svr32 = svd_truncate(sv_sum, target_rank=32)
    save_vllm_factors(OUT_AD / "sv_4skill_sum_svd_r32", sv_r32, pad_rank=32, meta={"method": "skillvec_svd_r32", **d_svr32})
    export_diag["sv_4skill_sum_svd_r32"] = d_svr32

    # Post-hoc P projection on each of the 4 r2a_opfrob_ma single adapters
    r2a_postP = [skill_vector.remove_common_inputs(f, directions) for f in r2a_singles]
    xray["r2a_postP"] = analyze_set_geometry("r2a_postP", r2a_postP, directions)

    # Exact sums
    r2a_sum_raw = combine.add(r2a_singles)      # rank 32, scale 1.0
    r2a_sum_postP = combine.add(r2a_postP)      # rank 32, scale 1.0

    # A1: r2a_postP_opsum_r8 (scale 0.25, r=8)
    a1, d_a1 = svd_truncate(scale_factors(r2a_sum_postP, 0.25), target_rank=8)
    save_vllm_factors(OUT_AD / "r2a_postP_opsum_r8", a1, pad_rank=8, meta={"tag": "A1", "postP": True, "scale": 0.25, **d_a1})
    export_diag["r2a_postP_opsum_r8"] = d_a1

    # A2: r2a_postP_opsum_r32 (scale 0.25, exact r=32)
    a2 = scale_factors(r2a_sum_postP, 0.25)
    save_vllm_factors(OUT_AD / "r2a_postP_opsum_r32", a2, pad_rank=32, meta={"tag": "A2", "postP": True, "scale": 0.25, "rank": 32})

    # A2b: r2a_postP_mcknots035 (r=8)
    mck_p = merge_adapters([factors_to_peft_sd(f) for f in r2a_postP], method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8)
    save_vllm_factors(OUT_AD / "r2a_postP_mcknots035", peft_sd_to_factors(mck_p), pad_rank=8, meta={"tag": "A2b", "postP": True, "method": "mc_knots_035"})

    # A3: r2a_scale0375_opsum_r8 (no P, scale 0.375, r=8)
    a3, d_a3 = svd_truncate(scale_factors(r2a_sum_raw, 0.375), target_rank=8)
    save_vllm_factors(OUT_AD / "r2a_scale0375_opsum_r8", a3, pad_rank=8, meta={"tag": "A3", "postP": False, "scale": 0.375, **d_a3})
    export_diag["r2a_scale0375_opsum_r8"] = d_a3

    # A4: r2a_scale050_opsum_r8 (no P, scale 0.50, r=8)
    a4, d_a4 = svd_truncate(scale_factors(r2a_sum_raw, 0.50), target_rank=8)
    save_vllm_factors(OUT_AD / "r2a_scale050_opsum_r8", a4, pad_rank=8, meta={"tag": "A4", "postP": False, "scale": 0.50, **d_a4})
    export_diag["r2a_scale050_opsum_r8"] = d_a4

    # A5: r2a_postP_scale050_opsum_r8 (post-hoc P, scale 0.50, r=8)
    a5, d_a5 = svd_truncate(scale_factors(r2a_sum_postP, 0.50), target_rank=8)
    save_vllm_factors(OUT_AD / "r2a_postP_scale050_opsum_r8", a5, pad_rank=8, meta={"tag": "A5", "postP": True, "scale": 0.50, **d_a5})
    export_diag["r2a_postP_scale050_opsum_r8"] = d_a5

    # A6: r2a_postP_scale100_opsum_r8 (post-hoc P, scale 1.00 = SkillVec sum scale, r=8)
    a6, d_a6 = svd_truncate(scale_factors(r2a_sum_postP, 1.00), target_rank=8)
    save_vllm_factors(OUT_AD / "r2a_postP_scale100_opsum_r8", a6, pad_rank=8, meta={"tag": "A6", "postP": True, "scale": 1.00, **d_a6})
    export_diag["r2a_postP_scale100_opsum_r8"] = d_a6

    # A7: r2a_postP_single_ifeval (post-hoc P on single_ifeval, r=8)
    save_vllm_factors(OUT_AD / "r2a_postP_single_ifeval", r2a_postP[3], pad_rank=8, meta={"tag": "A7", "postP": True, "source": "r2a_opfrob_ma_single_ifeval"})

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "xray": xray,
        "exports": export_diag,
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "stage1_geometry_xray.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")

    # Compact console summary
    print("=== STAGE 1 GEOMETRY X-RAY SUMMARY ===", flush=True)
    for k in ("native_s0", "sv_qonly", "sv_qp", "r2a_opfrob_ma", "r2a_postP", "r1_flat_ma"):
        x = xray[k]
        print(
            f"{k:15s} | frob={x['mean_single_total_frob']:6.2f} | "
            f"unw_op_cos={x['unweighted_op_frob_cos']:+.4f} | ew_op_cos={x['energy_weighted_op_frob_cos']:+.4f} | "
            f"flatA={x['global_flat_a_cos']:+.4f} flatB={x['global_flat_b_cos']:+.4f} | P_rem={x['global_p_removed_pct']:5.2f}%",
            flush=True,
        )
    print("\n=== r2a_opfrob_ma BY PROJECTION ===", flush=True)
    for proj, pinfo in xray["r2a_opfrob_ma"]["by_proj"].items():
        print(
            f"  {proj:12s} | E%={pinfo['energy_share_pct']:5.2f}% | "
            f"unw_cos={pinfo['unweighted_op_frob_cos']:+.4f} | ew_cos={pinfo['energy_weighted_op_frob_cos']:+.4f} | "
            f"A={pinfo['mean_a_cos']:+.4f} B={pinfo['mean_b_cos']:+.4f} | P_rem={pinfo['p_energy_removed_pct']:5.2f}%",
            flush=True,
        )
    print(f"\n[DONE] Saved {out_json} and 9 adapters in {OUT_AD} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
