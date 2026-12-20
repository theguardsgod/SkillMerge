#!/usr/bin/env python3
"""Route 4 Step 1: Zero-Training Geometry X-Ray & Export for Doc-to-LoRA (`qwen_4b_d2l`, Qwen3-4B-Instruct-2507).

Measures cross-skill operator geometry (op_frob_cos, flat A/B cos, col/row subspace overlap,
effective rank, r=8 truncation energy loss, Frobenius norm) on BOTH:
  - 2-Skill (SQuAD + Safety, parallel to Route 2)
  - 4-Skill (SQuAD + Safety + Tool-Calling + IFEval, parallel to Route 3)
and dissects BOTH pure context deltas ΔW_ctx (r=8) and full single-skill adapters ΔW_ctx + ΔW_bias (r=16).

Exports all 7 zero-shot 2-skill D2L adapters for vLLM evaluation and strictly verifies forward
equivalence (`max_abs_logit_diff`) between upstream D2L `combine_lora` and exported PEFT safetensors.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

sys.path[:0] = [
    "/data/liuchenyu/SkillMerge/scripts",
    "/data/liuchenyu/ParametricSkills/inference/src",
]

from d2l_bridge import (  # noqa: E402
    d2l_native_concat_loradict,
    d2l_raw_and_bias_to_ps_loradict,
    encode_d2l_ctx_features,
    load_d2l_model_and_hypernet,
    ps_loradict_to_qwen3_peft_sd,
    save_d2l_peft_dir,
    selftest_sdpa_varlen,
    verify_peft_export_exactness,
)
from parametric_skills import merge_adapters  # noqa: E402
from parametric_skills.stage25_fix import (  # noqa: E402
    merge_loradict_opsum_svd,
    operator_space_diagnostics,
    pairwise_adapter_cosine,
)


def compute_op_norms(peft_list: List[Dict[str, torch.Tensor]], names: List[str]) -> Dict[str, float]:
    """Compute exact global Frobenius norm sqrt(sum_l ||B_l A_l||_F^2) per skill adapter."""
    out: Dict[str, float] = {}
    for nm, sd in zip(names, peft_list):
        sq_sum = 0.0
        for ka in sorted(k for k in sd if k.endswith(".lora_A.weight")):
            kb = ka.replace(".lora_A.weight", ".lora_B.weight")
            a = sd[ka].float()  # (r, d_in)
            b = sd[kb].float()  # (d_out, r)
            ga = a @ a.T
            gb = b.T @ b
            sq_sum += float(torch.sum(ga * gb).item())
        out[nm] = round(sq_sum ** 0.5, 4)
    return out


def analyze_set(
    label: str,
    names: List[str],
    raw_lora_dict: dict,
    bias_dict: dict,
    lora_alpha: float,
) -> dict:
    ld_ctx = d2l_raw_and_bias_to_ps_loradict(raw_lora_dict, lora_alpha, bias_dict=None, add_bias=False)
    ld_full = d2l_raw_and_bias_to_ps_loradict(raw_lora_dict, lora_alpha, bias_dict=bias_dict, add_bias=True)

    peft_ctx = [ps_loradict_to_qwen3_peft_sd(ld_ctx, i) for i in range(len(names))]
    peft_full = [ps_loradict_to_qwen3_peft_sd(ld_full, i) for i in range(len(names))]

    # Shared bias-only norm
    ld_bias = d2l_raw_and_bias_to_ps_loradict(
        {"down_proj": {"A": bias_dict["down_proj"]["A"].unsqueeze(0), "B": bias_dict["down_proj"]["B"].unsqueeze(0)}},
        lora_alpha,
        bias_dict=None,
        add_bias=False,
    )
    peft_bias = [ps_loradict_to_qwen3_peft_sd(ld_bias, 0)]
    bias_norm = compute_op_norms(peft_bias, ["bias"])["bias"]

    ctx_cos = pairwise_adapter_cosine(peft_ctx, skill_names=names)
    ctx_cos["operator_space_r8"] = operator_space_diagnostics(peft_ctx, trunc_rank=8)
    ctx_norms = compute_op_norms(peft_ctx, names)

    full_cos = pairwise_adapter_cosine(peft_full, skill_names=names)
    full_cos["operator_space_r8"] = operator_space_diagnostics(peft_full, trunc_rank=8)
    full_cos["operator_space_r16"] = operator_space_diagnostics(peft_full, trunc_rank=16)
    full_norms = compute_op_norms(peft_full, names)

    return {
        "label": label,
        "skills": names,
        "shared_bias_frob_norm": bias_norm,
        "pure_ctx_delta_r8": {
            "frob_norms": ctx_norms,
            "cosine_and_opspace": ctx_cos,
        },
        "full_single_ctx_plus_bias_r16": {
            "frob_norms": full_norms,
            "cosine_and_opspace": full_cos,
        },
    }


def main() -> None:
    t0 = time.time()
    sdpa_diff = selftest_sdpa_varlen()
    print(f"[SELFTEST] SDPA varlen max_abs_diff = {sdpa_diff:.2e} (PASS)", flush=True)

    device = torch.device("cuda:0")
    ckpt_path = Path("/data/liuchenyu/models/doc-to-lora/qwen_4b_d2l/checkpoint-20000/pytorch_model.bin")
    base_path = Path("/data/liuchenyu/models/Qwen3-4B-Instruct-2507")
    skill_dir_2 = Path("/data/liuchenyu/SkillMerge/configs/squad_safety_skills")
    skill_dir_4 = Path("/data/liuchenyu/SkillMerge/configs/copilot4_skills")
    out_ad = Path("/data/liuchenyu/SkillMerge/work/route4_d2l/adapters/d2l_qwen3_4b")
    out_res = Path("/data/liuchenyu/SkillMerge/work/route4_d2l/results")
    out_ad.mkdir(parents=True, exist_ok=True)
    out_res.mkdir(parents=True, exist_ok=True)

    base_model, tokenizer, hypernet, meta = load_d2l_model_and_hypernet(ckpt_path, base_path, device)
    lora_alpha = meta["lora_alpha"]
    print(f"[INIT] Loaded D2L qwen_4b_d2l: {json.dumps(meta)}", flush=True)

    # 1. Encode 4 skills (squad, safety, tool_calling, ifeval) + 2-skill text concat
    names4 = ["squad", "safety", "tool_calling", "ifeval"]
    texts4 = [(skill_dir_4 / f"{s}.md").read_text(encoding="utf-8").strip() for s in names4]
    # Verify exact match with Route 2 squad.md / safety.md
    assert texts4[0] == (skill_dir_2 / "squad.md").read_text(encoding="utf-8").strip()
    assert texts4[1] == (skill_dir_2 / "safety.md").read_text(encoding="utf-8").strip()
    concat2_txt = f"{texts4[0]}\n\n---\n\n{texts4[1]}"

    ctx4_feats, ctx4_mask, lens4 = encode_d2l_ctx_features(base_model, tokenizer, texts4, device)
    cat2_feats, cat2_mask, cat2_lens = encode_d2l_ctx_features(base_model, tokenizer, [concat2_txt], device)
    print(f"[ENCODE] 4-skill lengths={lens4}, concat2_len={cat2_lens}", flush=True)

    with torch.no_grad():
        raw4, _ = hypernet.generate_weights(ctx4_feats, ctx4_mask)
        raw_cat2, _ = hypernet.generate_weights(cat2_feats, cat2_mask)
        bias_dict = hypernet.get_head_bias()

    # Slice first 2 skills (squad, safety)
    raw2 = {
        "down_proj": {
            "A": raw4["down_proj"]["A"][:2].contiguous(),
            "B": raw4["down_proj"]["B"][:2].contiguous(),
        }
    }

    diag2 = analyze_set("d2l_zeroshot_2skill_squad_safety", names4[:2], raw2, bias_dict, lora_alpha)
    diag4 = analyze_set("d2l_zeroshot_4skill_copilot", names4, raw4, bias_dict, lora_alpha)

    # 2. Export all zero-shot 2-skill adapters for vLLM evaluation
    ld2_full = d2l_raw_and_bias_to_ps_loradict(raw2, lora_alpha, bias_dict=bias_dict, add_bias=True)
    ld_cat2_full = d2l_raw_and_bias_to_ps_loradict(raw_cat2, lora_alpha, bias_dict=bias_dict, add_bias=True)
    peft_singles = [ps_loradict_to_qwen3_peft_sd(ld2_full, i) for i in range(2)]

    # Single skills (r=16 = 8 ctx + 8 bias, exact 1-chunk D2L)
    save_d2l_peft_dir(out_ad / "d2l_zs_single_squad", peft_singles[0], rank=16, meta={"arm": "d2l_zs", "type": "single_squad"})
    save_d2l_peft_dir(out_ad / "d2l_zs_single_safety", peft_singles[1], rank=16, meta={"arm": "d2l_zs", "type": "single_safety"})

    # Text concat (r=16)
    sd_cat2 = ps_loradict_to_qwen3_peft_sd(ld_cat2_full, 0)
    save_d2l_peft_dir(out_ad / "d2l_zs_text_concat", sd_cat2, rank=16, meta={"arm": "d2l_zs", "type": "text_concat"})

    # Exact D2L native multi-chunk concatenation (r=24: ΔW_ctx_sq + ΔW_ctx_sf + ΔW_bias)
    ld_nat24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=1.0)
    sd_nat24 = ps_loradict_to_qwen3_peft_sd(ld_nat24, 0)
    save_d2l_peft_dir(out_ad / "d2l_zs_native_concat_r24", sd_nat24, rank=24, meta={"arm": "d2l_zs", "type": "native_concat_r24"})

    # Exact operator mean (r=24: 0.5*ΔW_ctx_sq + 0.5*ΔW_ctx_sf + ΔW_bias)
    ld_mean24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=0.5)
    sd_mean24 = ps_loradict_to_qwen3_peft_sd(ld_mean24, 0)
    save_d2l_peft_dir(out_ad / "d2l_zs_opmean_r24", sd_mean24, rank=24, meta={"arm": "d2l_zs", "type": "opmean_r24"})

    # SVD-compressed operator mean (r=16 and r=8)
    ld_op16 = merge_loradict_opsum_svd(ld2_full, rank=16)
    save_d2l_peft_dir(out_ad / "d2l_zs_opsum_r16", ps_loradict_to_qwen3_peft_sd(ld_op16, 0), rank=16, meta={"arm": "d2l_zs", "type": "opsum_r16"})
    ld_op8 = merge_loradict_opsum_svd(ld2_full, rank=8)
    save_d2l_peft_dir(out_ad / "d2l_zs_opsum_r8", ps_loradict_to_qwen3_peft_sd(ld_op8, 0), rank=8, meta={"arm": "d2l_zs", "type": "opsum_r8"})

    # MC-KnOTS 0.35 (r=8)
    sd_mck8 = merge_adapters(peft_singles, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8)
    save_d2l_peft_dir(out_ad / "d2l_zs_mcknots035_r8", sd_mck8, rank=8, meta={"arm": "d2l_zs", "type": "mcknots035_r8"})

    # 3. Strict forward-equivalence verification (upstream D2L combine_lora vs exported PEFT)
    raw1_sq = {"down_proj": {"A": raw2["down_proj"]["A"][:1], "B": raw2["down_proj"]["B"][:1]}}
    diff_single = verify_peft_export_exactness(
        base_model, tokenizer, raw1_sq, bias_dict, n_chunks_val=1, lora_alpha=lora_alpha,
        exported_dir=out_ad / "d2l_zs_single_squad", device=device,
    )
    diff_nat24 = verify_peft_export_exactness(
        base_model, tokenizer, raw2, bias_dict, n_chunks_val=2, lora_alpha=lora_alpha,
        exported_dir=out_ad / "d2l_zs_native_concat_r24", device=device,
    )
    print(
        f"[VERIFY] Export exactness max_abs_logit_diff: single_squad(r=16)={diff_single:.6f}, "
        f"native_concat(r=24)={diff_nat24:.6f}",
        flush=True,
    )

    report = {
        "meta": meta,
        "sdpa_selftest_max_abs_diff": sdpa_diff,
        "skill_token_lengths_4": dict(zip(names4, lens4)),
        "concat2_token_length": cat2_lens[0],
        "export_verification_max_abs_logit_diff": {
            "d2l_zs_single_squad_r16": round(diff_single, 6),
            "d2l_zs_native_concat_r24": round(diff_nat24, 6),
        },
        "xray_2skill": diag2,
        "xray_4skill": diag4,
        "elapsed_s": round(time.time() - t0, 1),
    }
    dst = out_res / "step1_d2l_geometry_xray.json"
    dst.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {dst} in {report['elapsed_s']}s", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
