#!/usr/bin/env python3
"""Zero-training orthogonal-attenuation compensation ablation on saved Route 4 Doc-to-LoRA weights.

Tests the exact mechanistic prediction from Route 4:
  - In `d2l_r2a_opfrob_ma`, `pure_ctx_delta_r8` is genuinely orthogonal (`op_frob_cos = 0.0257`),
    so uniform averaging (`ctx_scale = 0.5`) attenuates context-delta norm by `1/sqrt(2)`
    (`norm_ratio = 0.7263`) while leaving shared `ΔW_bias` at `1.0x`.
  - Compensating the orthogonal context delta by `sqrt(2)` (`ctx_scale = 1/sqrt(2) ≈ 0.7071`,
    `bias_scale = 1.0`) should restore context-delta Frobenius norm to `~1.0x` without
    over-amplifying shared `ΔW_bias`, whereas naive full-adapter `sqrt(2)` scaling over-scales
    `ΔW_bias` by `1.414x`, and unscaled sum (`ctx_scale = 1.0`) over-amplifies context norm by `sqrt(2)`.
  - Negative control (`d2l_r1_flat_ma`, `pure_ctx op_frob_cos = 0.6992`): since context deltas
    are NOT orthogonal (`norm_ratio = 0.9228`), `ctx_scale = 1/sqrt(2)` overshoots single-skill norm.

Exports 9 PEFT adapters (zero training) + logs exact validation NLL and operator norms/SVD eloss:
  Primary (`d2l_r2a_opfrob_ma`):
    1. `d2l_r2a_opfrob_ma_ctx_sqrt2_r24`   (exact: 1/sqrt(2)*(ΔW_ctx^0 + ΔW_ctx^1) + ΔW_bias)
    2. `d2l_r2a_opfrob_ma_ctx_sqrt2_r16`   (SVD_16 of above)
    3. `d2l_r2a_opfrob_ma_ctx_sqrt2_r8`    (SVD_8  of above)
    4. `d2l_r2a_opfrob_ma_ctx_sum_r16`     (SVD_16 of 1.0*(ΔW_ctx^0 + ΔW_ctx^1) + ΔW_bias)
    5. `d2l_r2a_opfrob_ma_ctx_sum_r8`      (SVD_8  of 1.0*(ΔW_ctx^0 + ΔW_ctx^1) + ΔW_bias)
    6. `d2l_r2a_opfrob_ma_full_sqrt2_r16`  (naive sqrt(2) * SVD_16(0.5*(ΔW_0 + ΔW_1)))
    7. `d2l_r2a_opfrob_ma_full_sqrt2_r8`   (naive sqrt(2) * SVD_8 (0.5*(ΔW_0 + ΔW_1)))
  Negative control (`d2l_r1_flat_ma`):
    8. `d2l_r1_flat_ma_ctx_sqrt2_r16`      (SVD_16 of 1/sqrt(2)*(ΔW_ctx^0 + ΔW_ctx^1) + ΔW_bias)
    9. `d2l_r1_flat_ma_ctx_sqrt2_r8`       (SVD_8  of above)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader

sys.path[:0] = [
    "/data/liuchenyu/SkillMerge/scripts",
    "/data/liuchenyu/ParametricSkills/inference/skilleval",
    "/data/liuchenyu/ParametricSkills/inference/src",
]

from d2l_bridge import (  # noqa: E402
    attach_qwen3_downproj_loradict,
    d2l_native_concat_loradict,
    d2l_raw_and_bias_to_ps_loradict,
    encode_d2l_ctx_features,
    load_d2l_model_and_hypernet,
    ps_loradict_to_qwen3_peft_sd,
    save_d2l_peft_dir,
)
from harness import write_json_atomic  # noqa: E402
from parametric_skills.stage25_fix import merge_loradict_opsum_svd  # noqa: E402
from train_route4_d2l_hypernet import (  # noqa: E402
    Qwen3InstructCollator,
    TwoSkillConvDataset,
    masked_lm_ce_loss,
)

R4_WORK = Path("/data/liuchenyu/SkillMerge/work/route4_d2l")
RUN_ROOT = R4_WORK / "runs/d2l_qwen3_4b"
AD_OUT = R4_WORK / "adapters/d2l_qwen3_4b"
RES_DIR = R4_WORK / "results"
LOG_DIR = R4_WORK / "logs"


@torch.no_grad()
def _loradict_frob_stats(ld: dict, batch_idx: int = 0) -> Tuple[float, List[float]]:
    """Exact mean Frobenius norm across 36 down_proj layers without materializing (d_in x d_out)."""
    norms: List[float] = []
    for l in sorted(ld.keys()):
        fac = ld[l]["mlp"]["down_proj"]
        a = fac["A"][batch_idx].float()  # (d_in, r)
        b = fac["B"][batch_idx].float()  # (r, d_out)
        n2 = float(((a.T @ a) * (b @ b.T)).sum().clamp_min(1e-18).item())
        norms.append(math.sqrt(n2))
    return sum(norms) / len(norms), norms


@torch.no_grad()
def _svd_trunc_eloss(ld_full_24: dict, rank: int) -> float:
    """Mean Frobenius energy loss of rank-`rank` SVD truncation of a batch=1 loradict."""
    losses: List[float] = []
    for l in sorted(ld_full_24.keys()):
        fac = ld_full_24[l]["mlp"]["down_proj"]
        a = fac["A"][0].float()  # (d_in, r_in)
        b = fac["B"][0].float()  # (r_in, d_out)
        _, ra = torch.linalg.qr(a, mode="reduced")
        _, rb = torch.linalg.qr(b.T, mode="reduced")
        s = torch.linalg.svdvals(ra @ rb.T)
        s_sq = s.pow(2)
        tot = float(s_sq.sum().item())
        kept = float(s_sq[:rank].sum().item())
        losses.append(max(0.0, 1.0 - kept / max(1e-12, tot)))
    return sum(losses) / len(losses)


@torch.no_grad()
def _eval_loradict_val(base_model, loader: DataLoader, ld: dict, device: torch.device) -> Dict[str, float]:
    base_model.eval()
    tot_loss, tot_tok, tot_corr = 0.0, 0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with attach_qwen3_downproj_loradict(base_model, ld, doc_indices=None):
                out = base_model.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
            ce, ntok, corr = masked_lm_ce_loss(base_model.lm_head, out.last_hidden_state, batch["labels"])
        if ntok > 0:
            tot_loss += float(ce.item()) * ntok
            tot_tok += ntok
            tot_corr += corr
    return {"loss": round(tot_loss / max(1, tot_tok), 5), "tok_acc": round(tot_corr / max(1, tot_tok), 5)}


@torch.no_grad()
def _verify_saved_opsum_match(reconstructed_sd: Dict[str, torch.Tensor], saved_dir: Path) -> Dict[str, float]:
    saved_sd = load_file(str(saved_dir / "adapter_model.safetensors"))
    max_diff = 0.0
    cos_vals: List[float] = []
    for k in sorted(reconstructed_sd.keys()):
        a = reconstructed_sd[k].float().cpu()
        b = saved_sd[k].float().cpu()
        max_diff = max(max_diff, float((a - b).abs().max().item()))
        c = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())
        cos_vals.append(c)
    return {"max_abs_diff": round(max_diff, 6), "mean_tensor_cos": round(sum(cos_vals) / len(cos_vals), 6)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    ckpt_init = Path("/data/liuchenyu/models/doc-to-lora/qwen_4b_d2l/checkpoint-20000/pytorch_model.bin")
    base_path = Path("/data/liuchenyu/models/Qwen3-4B-Instruct-2507")
    skill_dir = Path("/data/liuchenyu/SkillMerge/configs/squad_safety_skills")
    conv_root = Path("/data/liuchenyu/SkillVec/work/conversations")

    print("[init] Loading Qwen3-4B-Instruct-2507 + D2L hypernet skeleton...", flush=True)
    base_model, tokenizer, hypernet, meta = load_d2l_model_and_hypernet(ckpt_init, base_path, device)
    lora_alpha = meta["lora_alpha"]

    squad_txt = (skill_dir / "squad.md").read_text(encoding="utf-8").strip()
    safety_txt = (skill_dir / "safety.md").read_text(encoding="utf-8").strip()
    ctx2_feats, ctx2_mask, lens2 = encode_d2l_ctx_features(base_model, tokenizer, [squad_txt, safety_txt], device)
    print(f"[cache] ctx2_feats={tuple(ctx2_feats.shape)} lens={lens2}", flush=True)

    val_ds = TwoSkillConvDataset(conv_root / "squad/validation.jsonl", conv_root / "safety/validation.jsonl")
    collator = Qwen3InstructCollator(tokenizer, max_length=1024)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collator, num_workers=0)

    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    report: Dict[str, dict] = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}
    eval_items: List[dict] = []

    arm_specs = [
        ("d2l_r2a_opfrob_ma", True),
        ("d2l_r1_flat_ma", False),
    ]

    for arm_tag, is_primary in arm_specs:
        pth = RUN_ROOT / arm_tag / "best_hypernet.pth"
        assert pth.exists(), f"Missing checkpoint: {pth}"
        sd = torch.load(str(pth), map_location="cpu", weights_only=True)
        hypernet.load_state_dict(sd, strict=True)
        hypernet.to(device=device, dtype=torch.float32)
        hypernet.eval()

        with torch.no_grad():
            raw2, _ = hypernet.generate_weights(ctx2_feats, ctx2_mask)
            bias_dict = hypernet.get_head_bias()

            ld2_ctx = d2l_raw_and_bias_to_ps_loradict(raw2, lora_alpha, bias_dict=None, add_bias=False)
            ld2_full = d2l_raw_and_bias_to_ps_loradict(raw2, lora_alpha, bias_dict=bias_dict, add_bias=True)
            # Bias-only loradict (set ctx_scale=0.0)
            ld_bias_only = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=0.0)

            n_ctx0, _ = _loradict_frob_stats(ld2_ctx, 0)
            n_ctx1, _ = _loradict_frob_stats(ld2_ctx, 1)
            n_full0, _ = _loradict_frob_stats(ld2_full, 0)
            n_full1, _ = _loradict_frob_stats(ld2_full, 1)
            n_bias, _ = _loradict_frob_stats(ld_bias_only, 0)
            mean_ctx = 0.5 * (n_ctx0 + n_ctx1)
            mean_full = 0.5 * (n_full0 + n_full1)

            # Verify bf16 checkpoint matches saved opsum_r16 on disk
            ld_op16_check = merge_loradict_opsum_svd(ld2_full, rank=16)
            match_info = _verify_saved_opsum_match(
                ps_loradict_to_qwen3_peft_sd(ld_op16_check, 0),
                AD_OUT / f"{arm_tag}_opsum_r16",
            )
            print(
                f"[{arm_tag}] norms: ctx0={n_ctx0:.2f} ctx1={n_ctx1:.2f} bias={n_bias:.2f} "
                f"full0={n_full0:.2f} full1={n_full1:.2f} | ckpt_match_opsum_r16={match_info}",
                flush=True,
            )

            # Reference operators
            ld_ctx_half_24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=0.5)
            ld_ctx_sqrt2_24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=inv_sqrt2)
            ld_ctx_sum_24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=1.0)

            # Context-only merged norm ratios (without bias) for diagnostic clarity
            ld_onlyctx_half = d2l_native_concat_loradict(raw2, None, lora_alpha, ctx_scale=0.5)
            ld_onlyctx_sqrt2 = d2l_native_concat_loradict(raw2, None, lora_alpha, ctx_scale=inv_sqrt2)
            ld_onlyctx_sum = d2l_native_concat_loradict(raw2, None, lora_alpha, ctx_scale=1.0)
            n_oc_half, _ = _loradict_frob_stats(ld_onlyctx_half, 0)
            n_oc_sqrt2, _ = _loradict_frob_stats(ld_onlyctx_sqrt2, 0)
            n_oc_sum, _ = _loradict_frob_stats(ld_onlyctx_sum, 0)

            arm_rec = {
                "ckpt_match_saved_opsum_r16": match_info,
                "component_norms": {
                    "ctx_squad": round(n_ctx0, 4),
                    "ctx_safety": round(n_ctx1, 4),
                    "bias_shared": round(n_bias, 4),
                    "full_squad": round(n_full0, 4),
                    "full_safety": round(n_full1, 4),
                    "pure_ctx_norm_ratio_scale050": round(n_oc_half / mean_ctx, 5),
                    "pure_ctx_norm_ratio_scale0707": round(n_oc_sqrt2 / mean_ctx, 5),
                    "pure_ctx_norm_ratio_scale100": round(n_oc_sum / mean_ctx, 5),
                },
                "variants": {},
            }

            # Evaluate existing reference opsum_r16 / opsum_r8 val NLL for apples-to-apples comparison
            for ref_name, ref_ld, ref_r, ref_parent in (
                ("ref_opmean_r24", ld_ctx_half_24, 24, ld_ctx_half_24),
                ("ref_opsum_r16", merge_loradict_opsum_svd(ld2_full, rank=16), 16, ld_ctx_half_24),
                ("ref_opsum_r8", merge_loradict_opsum_svd(ld2_full, rank=8), 8, ld_ctx_half_24),
                ("ref_native_concat_r24", ld_ctx_sum_24, 24, ld_ctx_sum_24),
            ):
                nf, _ = _loradict_frob_stats(ref_ld, 0)
                el = 0.0 if ref_r >= 24 else _svd_trunc_eloss(ref_parent, ref_r)
                val_m = _eval_loradict_val(base_model, val_loader, ref_ld, device)
                arm_rec["variants"][ref_name] = {
                    "rank": ref_r,
                    "full_norm": round(nf, 4),
                    "full_norm_ratio": round(nf / mean_full, 5),
                    "svd_eloss": round(el, 6),
                    "val": val_m,
                    "exported": False,
                }
                print(
                    f"  [REF] {arm_tag}/{ref_name}: norm_ratio={nf/mean_full:.4f} eloss={el:.4f} val={val_m}",
                    flush=True,
                )

            # Build new variants to export
            to_export: List[Tuple[str, dict, int, dict, dict]] = []
            if is_primary:
                to_export.extend([
                    (
                        f"{arm_tag}_ctx_sqrt2_r24",
                        ld_ctx_sqrt2_24,
                        24,
                        ld_ctx_sqrt2_24,
                        {"arm": arm_tag, "type": "ctx_sqrt2_r24", "ctx_scale": inv_sqrt2, "bias_scale": 1.0},
                    ),
                    (
                        f"{arm_tag}_ctx_sqrt2_r16",
                        merge_loradict_opsum_svd(ld_ctx_sqrt2_24, rank=16, weights=[1.0]),
                        16,
                        ld_ctx_sqrt2_24,
                        {"arm": arm_tag, "type": "ctx_sqrt2_r16", "ctx_scale": inv_sqrt2, "bias_scale": 1.0},
                    ),
                    (
                        f"{arm_tag}_ctx_sqrt2_r8",
                        merge_loradict_opsum_svd(ld_ctx_sqrt2_24, rank=8, weights=[1.0]),
                        8,
                        ld_ctx_sqrt2_24,
                        {"arm": arm_tag, "type": "ctx_sqrt2_r8", "ctx_scale": inv_sqrt2, "bias_scale": 1.0},
                    ),
                    (
                        f"{arm_tag}_ctx_sum_r16",
                        merge_loradict_opsum_svd(ld_ctx_sum_24, rank=16, weights=[1.0]),
                        16,
                        ld_ctx_sum_24,
                        {"arm": arm_tag, "type": "ctx_sum_r16", "ctx_scale": 1.0, "bias_scale": 1.0},
                    ),
                    (
                        f"{arm_tag}_ctx_sum_r8",
                        merge_loradict_opsum_svd(ld_ctx_sum_24, rank=8, weights=[1.0]),
                        8,
                        ld_ctx_sum_24,
                        {"arm": arm_tag, "type": "ctx_sum_r8", "ctx_scale": 1.0, "bias_scale": 1.0},
                    ),
                    (
                        f"{arm_tag}_full_sqrt2_r16",
                        merge_loradict_opsum_svd(ld2_full, rank=16, weights=[inv_sqrt2, inv_sqrt2]),
                        16,
                        ld_ctx_half_24,
                        {"arm": arm_tag, "type": "full_sqrt2_r16", "ctx_scale": inv_sqrt2, "bias_scale": math.sqrt(2.0)},
                    ),
                    (
                        f"{arm_tag}_full_sqrt2_r8",
                        merge_loradict_opsum_svd(ld2_full, rank=8, weights=[inv_sqrt2, inv_sqrt2]),
                        8,
                        ld_ctx_half_24,
                        {"arm": arm_tag, "type": "full_sqrt2_r8", "ctx_scale": inv_sqrt2, "bias_scale": math.sqrt(2.0)},
                    ),
                ])
            else:
                # Negative control on non-orthogonal d2l_r1_flat_ma
                to_export.extend([
                    (
                        f"{arm_tag}_ctx_sqrt2_r16",
                        merge_loradict_opsum_svd(ld_ctx_sqrt2_24, rank=16, weights=[1.0]),
                        16,
                        ld_ctx_sqrt2_24,
                        {"arm": arm_tag, "type": "ctx_sqrt2_r16", "ctx_scale": inv_sqrt2, "bias_scale": 1.0},
                    ),
                    (
                        f"{arm_tag}_ctx_sqrt2_r8",
                        merge_loradict_opsum_svd(ld_ctx_sqrt2_24, rank=8, weights=[1.0]),
                        8,
                        ld_ctx_sqrt2_24,
                        {"arm": arm_tag, "type": "ctx_sqrt2_r8", "ctx_scale": inv_sqrt2, "bias_scale": 1.0},
                    ),
                ])

            for tag, ld_v, rank, parent_ld, vmeta in to_export:
                out_dir = AD_OUT / tag
                peft_sd = ps_loradict_to_qwen3_peft_sd(ld_v, 0)
                save_d2l_peft_dir(out_dir, peft_sd, rank=rank, meta=vmeta)
                nf, _ = _loradict_frob_stats(ld_v, 0)
                el = 0.0 if rank >= 24 else _svd_trunc_eloss(parent_ld, rank)
                val_m = _eval_loradict_val(base_model, val_loader, ld_v, device)
                arm_rec["variants"][tag] = {
                    "rank": rank,
                    "full_norm": round(nf, 4),
                    "full_norm_ratio": round(nf / mean_full, 5),
                    "svd_eloss": round(el, 6),
                    "val": val_m,
                    "exported": True,
                    "adapter_dir": str(out_dir),
                }
                eval_items.append({"tag": tag, "adapter": str(out_dir)})
                print(
                    f"  [EXP] {tag}: rank={rank} norm_ratio={nf/mean_full:.4f} eloss={el:.4f} val={val_m}",
                    flush=True,
                )

            report["arms"][arm_tag] = arm_rec

    items_path = LOG_DIR / "eval_items_route4_sqrt2.json"
    items_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.write_text(json.dumps(eval_items, indent=2) + "\n", encoding="utf-8")
    report["eval_items_json"] = str(items_path)
    report["elapsed_s"] = round(time.time() - t0, 1)
    rep_path = RES_DIR / "route4_sqrt2_ablation_export.json"
    write_json_atomic(rep_path, report)
    print(f"[DONE] Exported {len(eval_items)} adapters in {report['elapsed_s']}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
