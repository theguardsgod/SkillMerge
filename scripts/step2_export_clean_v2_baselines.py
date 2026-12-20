#!/usr/bin/env python3
"""Route 3 Mainline Phase 0: Export Apples-to-Apples `ifeval_clean_v2` Native SFT & SkillVec Baselines.

Strictly isolated output directory:
  `/data/liuchenyu/SkillMerge/work/route3_4skill/mainline_v2_r2_r1b/baselines/`
Zero modifications to any existing adapters, runs, or results.

Exports (10 adapters total, plus reuses existing SFT singles & Step-0 sft_sum_QST):
  1. SkillVec (3-seed Q+P for squad/safety/tool_calling + P-removed single_ifeval_clean_v2_s0):
     - `sv_4skill_sum_clean_v2_p1s`         (r=64, 1.0x sum)
     - `sv_4skill_sum_svd_r16_clean_v2_p1s` (r=16, SVD-truncated)
     - `sv_4skill_sum_svd_r8_clean_v2_p1s`  (r=8,  SVD-truncated, exact rank parity with hypernet)
  2. Native SFT seed-0 merges on {squad_s0, safety_s0, tool_s0, ifeval_clean_v2_s0}:
     - `sum_4skill_clean_v2`                (r=64, 1.0x exact sum)
     - `avg_4skill_clean_v2`                (r=64, 0.25x exact avg)
     - `opcm_4skill_clean_v2`               (r=64, OPCM alpha=0.5)
     - `mcknots035_4skill_clean_v2`         (r=16, MC-KnOTS residual=0.35 alpha=1.0)
  3. Native SFT seed-0 Leave-One-Out 3-skill 1.0x sums (for exact clean_v2 M_i modularity reference):
     - `sft_clean_v2_sum_QSI`               (r=48, Q + S + I_clean_v2)
     - `sft_clean_v2_sum_QTI`               (r=48, Q + T + I_clean_v2)
     - `sft_clean_v2_sum_STI`               (r=48, S + T + I_clean_v2)
     (Note: QST contains no IFEval, so exact `sft_sum_QST` from Step 0 T1 is unchanged; we still
      export `sft_clean_v2_sum_QST` cleanly here too if `--include-qst` is passed, or evaluate all 11
      in one unified eval folder so downstream analysis is completely self-contained!)
"""
from __future__ import annotations

import json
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
from skillvec import baselines, combine, common_inputs, lora, skill_vector  # noqa: E402

SV_WORK = Path("/data/liuchenyu/SkillVec/work")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
P_DIR = SV_WORK / "common_inputs/qwen35_4b"

OUT_ROOT = R3_WORK / "mainline_v2_r2_r1b/baselines"
AD_OUT = OUT_ROOT / "adapters"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]


def skill_run_dir_clean_v2(skill: str, seed: int) -> Path:
    if skill in ("squad", "safety"):
        return SV_WORK / f"runs/qwen35_4b/{skill}/seed{seed}"
    if skill == "tool_calling":
        return R3_WORK / f"runs/qwen35_4b/tool_calling/seed{seed}"
    if skill == "ifeval":
        assert seed == 0, "Only seed 0 exists for ifeval_clean_v2"
        return R3_WORK / "clean_if_v2/sft_validate/ifeval_clean_v2_s0"
    raise ValueError(skill)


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


def frob_norm(factors: lora.Factors) -> float:
    sq = 0.0
    for b, a in factors.values():
        bd, ad = b.double(), a.double()
        sq += float(((bd.T @ bd) * (ad @ ad.T)).sum())
    return round(sq ** 0.5, 4)


def main() -> None:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    AD_OUT.mkdir(parents=True, exist_ok=True)
    directions = common_inputs.load(P_DIR)

    report: dict = {
        "skills": SKILLS,
        "ifeval_source": str(skill_run_dir_clean_v2("ifeval", 0)),
        "per_skill_frob_s0": {},
        "per_skill_p_energy_removed": {},
        "svd_diagnostics": {},
        "exported_adapters": [],
    }

    # Load seed-0 singles for all 4 skills (using ifeval_clean_v2_s0)
    seed0_factors: Dict[str, lora.Factors] = {}
    for sk in SKILLS:
        p = skill_run_dir_clean_v2(sk, 0)
        assert (p / "adapter_model.safetensors").exists(), f"Missing adapter: {p}"
        f = lora.load_factors(p)
        seed0_factors[sk] = f
        report["per_skill_frob_s0"][sk] = frob_norm(f)

    # 1. SkillVec extraction: 3-seed Q+P for Q, S, T; P-removal on clean_v2_s0 for IFEval
    svs: List[lora.Factors] = []
    for sk in SKILLS:
        if sk != "ifeval":
            runs = [lora.load_factors(skill_run_dir_clean_v2(sk, sd)) for sd in (0, 1, 2)]
            core = skill_vector.core(runs, rank=16)
            sv = skill_vector.remove_common_inputs(core, directions)
            report["per_skill_p_energy_removed"][sk] = round(energy_removed_by_p(core, directions), 6)
        else:
            core = seed0_factors["ifeval"]
            sv = skill_vector.remove_common_inputs(core, directions)
            report["per_skill_p_energy_removed"][sk] = round(energy_removed_by_p(core, directions), 6)
        svs.append(sv)

    sv_sum = combine.add(svs)
    eval_items: List[dict] = []

    def reg(tag: str, factors: lora.Factors, pad_rank: int, meta: dict) -> None:
        out_dir = AD_OUT / tag
        save_vllm_factors(out_dir, factors, pad_rank=pad_rank, meta=meta)
        report["exported_adapters"].append({"tag": tag, "rank": pad_rank, "meta": meta})
        eval_items.append({"tag": tag, "adapter": str(out_dir)})

    reg("sv_4skill_sum_clean_v2_p1s", sv_sum, 64, {"method": "skillvec_sum_clean_v2_p1s", "rank": 64})
    for r in (16, 8):
        trunc, diag = svd_truncate(sv_sum, target_rank=r)
        reg(f"sv_4skill_sum_svd_r{r}_clean_v2_p1s", trunc, r, {"method": f"skillvec_svd_r{r}_clean_v2_p1s", **diag})
        report["svd_diagnostics"][f"sv_4skill_sum_svd_r{r}_clean_v2_p1s"] = diag

    # 2. Native SFT seed-0 merges (exact fixed order [squad, safety, tool_calling, ifeval_clean_v2])
    s0_list = [seed0_factors[sk] for sk in SKILLS]
    keys = lora.same_modules(s0_list)

    reg("sum_4skill_clean_v2", combine.add(s0_list), 64, {"method": "sum_1.0x", "rank": 64})

    avg_f = {k: baselines.avg_factors([v[k] for v in s0_list]) for k in keys}
    reg("avg_4skill_clean_v2", avg_f, 64, {"method": "avg_0.25x", "rank": 64})

    opcm_usv, opcm_log = baselines.opcm_sequence(s0_list, keys, alpha=0.5)
    opcm_f = {k: baselines.padded(*opcm_usv[k], rank=64) for k in keys}
    reg("opcm_4skill_clean_v2", opcm_f, 64, {"method": "opcm", "alpha": 0.5, "log": opcm_log})

    peft_sds = [factors_to_peft_sd(f) for f in s0_list]
    mck_sd = merge_adapters(peft_sds, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=16)
    reg("mcknots035_4skill_clean_v2", peft_sd_to_factors(mck_sd), 16, {"method": "mc_knots_035", "alpha": 1.0})

    # 3. Native SFT seed-0 Leave-One-Out 3-skill 1.0x sums (QSI, QTI, STI; QST already evaluated in Step 0 T1)
    loo_specs = [
        ("sft_clean_v2_sum_QSI", ["squad", "safety", "ifeval"]),
        ("sft_clean_v2_sum_QTI", ["squad", "tool_calling", "ifeval"]),
        ("sft_clean_v2_sum_STI", ["safety", "tool_calling", "ifeval"]),
    ]
    for tag, sks in loo_specs:
        reg(tag, combine.add([seed0_factors[s] for s in sks]), 48, {"method": "sft_loo_sum_1.0x", "skills": sks})

    items_path = OUT_ROOT / "eval_items_phase0.json"
    items_path.write_text(json.dumps(eval_items, indent=2) + "\n")

    report["elapsed_s"] = round(time.time() - t0, 1)
    rep_path = OUT_ROOT / "export_clean_v2_baselines_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[PHASE0_EXPORT] DONE in {report['elapsed_s']}s; items={len(eval_items)} -> {items_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
