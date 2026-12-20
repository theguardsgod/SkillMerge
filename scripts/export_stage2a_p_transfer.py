#!/usr/bin/env python3
"""Stage 2A: Zero-training SkillVec (I - P P^T) transfer onto existing 4 Qwen3.5-9B anchors.

Anchors (each has 5 single-skill r=8 LoRAs covering all 248 Qwen3.5-9B text linear projections):
  - ps_r1  : ParametricSkills R1 (flat + MA, dw=1.5)
  - ps_r2a : ParametricSkills R2A (op_frob + MA, dw=1.5)
  - ls_r1  : LatentSkill R1 (r1_flat)
  - ls_r2a : LatentSkill R2A (r2a_arm1)

Exports 4 exact rank-40 (zero-padded to rank-64, lora_alpha=64) 5-in-1 adapters per anchor (16 total):
  - pthink_mean_a08   : P_think   + 1/5 mean * alpha=0.8 (1-to-1 ablation vs opsum_r40)
  - pthink_sum        : P_think   + plain sum (faithful SkillVec combine.add)
  - pnothink_mean_a08 : P_nothink + 1/5 mean * alpha=0.8 (thinking vs non-thinking P control)
  - pnothink_sum      : P_nothink + plain sum (control)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import load_file, save_file

PS_INFER = Path("/data/liuchenyu/ParametricSkills/inference")
LS_ROOT = Path("/data/liuchenyu/LatentSkill")
SM_WORK = Path("/data/liuchenyu/SkillMerge/work")
OUT_ROOT = SM_WORK / "adapters/stage2a"

SKILLS = ["pick_and_place", "look_at_obj_in_light", "clean", "heat", "cool"]

sys.path[:0] = [
    str(PS_INFER / "skilleval"),
    str(PS_INFER / "src"),
    str(PS_INFER),
    str(LS_ROOT),
]


def load_ps_five_pefts(ad_dir: Path) -> List[Dict[str, torch.Tensor]]:
    five = []
    for s in SKILLS:
        fp = ad_dir / f"alf-{s}" / "adapter_model.safetensors"
        assert fp.is_file(), f"Missing {fp}"
        five.append(load_file(str(fp)))
    return five


def load_or_decode_ls_five_pefts(
    anchor_name: str,
    ckpt_dir: Path,
    memories: Dict[str, torch.Tensor],
    cfg_r8: dict,
    device: torch.device,
) -> List[Dict[str, torch.Tensor]]:
    from export_merging_backfill_9b import decode_latentskill_qwen35_memories

    single_dir = OUT_ROOT / anchor_name / "single"
    if all((single_dir / f"alf-{s}" / "adapter_model.safetensors").is_file() for s in SKILLS):
        print(f"[CACHE] Loading cached single-skill PEFTs for {anchor_name}", flush=True)
        return [load_file(str(single_dir / f"alf-{s}" / "adapter_model.safetensors")) for s in SKILLS]

    skill_mems = {s: memories[s] for s in SKILLS}
    pefts = decode_latentskill_qwen35_memories(ckpt_dir, skill_mems, device)
    out = []
    for s in SKILLS:
        d = single_dir / f"alf-{s}"
        d.mkdir(parents=True, exist_ok=True)
        cpu_sd = {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in pefts[s].items()}
        assert len(cpu_sd) == 496, f"{anchor_name}:{s} expected 496 tensors, got {len(cpu_sd)}"
        save_file(cpu_sd, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps(cfg_r8, indent=2) + "\n")
        out.append(cpu_sd)
    print(f"[DECODE] Saved 5 single-skill PEFTs for {anchor_name} -> {single_dir}", flush=True)
    return out


def project_and_concat(
    five_pefts: List[Dict[str, torch.Tensor]],
    directions: Dict[str, torch.Tensor],
    scale_per_skill: float,
    pad_rank: int = 64,
) -> tuple[Dict[str, torch.Tensor], dict]:
    """Exact SkillVec right-projection A_k <- A_k (I - P P^T) in FP64, then exact rank-40->64 concat."""
    # Group keys by module prefix (matches directions keys 100%)
    mod_keys = sorted(directions.keys())
    assert len(mod_keys) == 248, f"Expected 248 modules in P, got {len(mod_keys)}"

    out_sd: Dict[str, torch.Tensor] = {}
    total_before_sq = 0.0
    total_after_sq = 0.0
    max_leak = 0.0

    for mod in mod_keys:
        ka = f"{mod}.lora_A.weight"
        kb = f"{mod}.lora_B.weight"
        p = directions[mod].double()  # (d_in, d_p)
        a_list = []
        b_list = []
        for sd in five_pefts:
            a = sd[ka].double()  # (8, d_in)
            b = sd[kb].double()  # (d_out, 8)
            assert p.shape[0] == a.shape[1], f"{mod}: P dim {p.shape[0]} != A dim {a.shape[1]}"

            # Exact Frobenius norm^2 of B @ A before and after projection via small Gram matrices
            btb = b.T @ b
            total_before_sq += float((btb * (a @ a.T)).sum())

            a_ed = a - (a @ p) @ p.T
            leak = float((a_ed @ p).norm()) / max(float(a.norm()), 1e-12)
            if leak > max_leak:
                max_leak = leak
            assert leak <= 3e-6, f"{mod}: projection leak {leak:.2e} > 3e-6"

            total_after_sq += float((btb * (a_ed @ a_ed.T)).sum())
            a_list.append(a_ed)
            b_list.append(b * scale_per_skill)

        a_cat = torch.cat(a_list, dim=0)  # (40, d_in)
        b_cat = torch.cat(b_list, dim=1)  # (d_out, 40)
        cur_r = a_cat.shape[0]
        assert cur_r <= pad_rank
        if cur_r < pad_rank:
            a_cat = torch.cat([a_cat, torch.zeros(pad_rank - cur_r, a_cat.shape[1], dtype=a_cat.dtype)], dim=0)
            b_cat = torch.cat([b_cat, torch.zeros(b_cat.shape[0], pad_rank - cur_r, dtype=b_cat.dtype)], dim=1)

        out_sd[ka] = a_cat.to(torch.bfloat16).contiguous()
        out_sd[kb] = b_cat.to(torch.bfloat16).contiguous()

    removed_frac = 1.0 - (total_after_sq / max(total_before_sq, 1e-30))
    diag = {
        "modules": len(mod_keys),
        "scale_per_skill": scale_per_skill,
        "pad_rank": pad_rank,
        "energy_removed_frac": round(removed_frac, 6),
        "max_p_leak": max_leak,
    }
    return out_sd, diag


def main() -> None:
    t0 = time.time()
    from adapters import adapter_config
    from export_merging_backfill_9b import compile_latentskill_qwen35_memories

    cfg_r8 = adapter_config("Qwen3.5-9B")
    cfg_r64 = dict(cfg_r8, r=64, lora_alpha=64)

    p_map = {
        "pthink": load_file(str(SM_WORK / "common_inputs/qwen35_9b_think/common_inputs.safetensors")),
        "pnothink": load_file(str(SM_WORK / "common_inputs/qwen35_9b_nothink/common_inputs.safetensors")),
    }
    print(f"Loaded P_think ({len(p_map['pthink'])}) and P_nothink ({len(p_map['pnothink'])})", flush=True)

    anchors: Dict[str, List[Dict[str, torch.Tensor]]] = {
        "ps_r1": load_ps_five_pefts(PS_INFER / "adapters/alfworld-9b-ma-dw1p5"),
        "ps_r2a": load_ps_five_pefts(PS_INFER / "adapters/alfworld-9b-r2a-opfrob"),
    }

    ls_r1_ckpt = LS_ROOT / "checkpoints/r1_arm1_qwen35_9b/r1_arm1_qwen35_9b_r1_flat/train/final"
    ls_r2a_ckpt = LS_ROOT / "checkpoints/r1_arm1_qwen35_9b/r1_arm1_qwen35_9b_r2a_arm1/train/final"

    need_decode = not (
        all((OUT_ROOT / "ls_r1/single" / f"alf-{s}" / "adapter_model.safetensors").is_file() for s in SKILLS)
        and all((OUT_ROOT / "ls_r2a/single" / f"alf-{s}" / "adapter_model.safetensors").is_file() for s in SKILLS)
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    memories = compile_latentskill_qwen35_memories(ls_r1_ckpt, device) if need_decode else {}
    anchors["ls_r1"] = load_or_decode_ls_five_pefts("ls_r1", ls_r1_ckpt, memories, cfg_r8, device)
    anchors["ls_r2a"] = load_or_decode_ls_five_pefts("ls_r2a", ls_r2a_ckpt, memories, cfg_r8, device)

    report = {}
    for aname, five_pefts in anchors.items():
        report[aname] = {}
        for pname, pdirs in p_map.items():
            for mode, scale in (("mean_a08", 0.8 / 5.0), ("sum", 1.0)):
                tag = f"{pname}_{mode}"
                out_dir = OUT_ROOT / aname / tag
                out_dir.mkdir(parents=True, exist_ok=True)
                sd, diag = project_and_concat(five_pefts, pdirs, scale_per_skill=scale, pad_rank=64)
                assert len(sd) == 496
                save_file(sd, str(out_dir / "adapter_model.safetensors"))
                (out_dir / "adapter_config.json").write_text(json.dumps(cfg_r64, indent=2) + "\n")
                (out_dir / "meta.json").write_text(json.dumps({"anchor": aname, "p_variant": pname, "mode": mode, **diag}, indent=2) + "\n")
                report[aname][tag] = diag
                print(
                    f"[EXPORT] {aname}/{tag}: energy_removed={diag['energy_removed_frac']*100:.2f}%, "
                    f"max_leak={diag['max_p_leak']:.2e}",
                    flush=True,
                )

    (OUT_ROOT / "export_stage2a_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"EXPORT_STAGE2A_16_OK in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
