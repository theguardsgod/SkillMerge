#!/usr/bin/env python3
"""Route 4: Merge-Aware Hypernetwork Training & Export on Doc-to-LoRA (`qwen_4b_d2l`, Qwen3-4B-Instruct-2507).

Direct cross-architecture counterpart to Route 2 (`train_route2_squad_safety_hypernet.py`):
  - Exact same SQuAD + Safety split (`7,600` train / `400` val from `/data/liuchenyu/SkillVec/work/conversations/{squad,safety}`)
  - Exact same skill documents (`configs/squad_safety_skills/{squad,safety}.md`)
  - Frozen `Qwen3-4B-Instruct-2507` backbone + cached exact `PerLayerActivations`
  - Trains the 421M Perceiver `HyperLoRA` (`target_modules=['down_proj']`, `r=8` + shared `r=8` bias)

Supported controlled arms:
  - `none`    (`d2l_ce_only`):     Standard single-skill CE fine-tuning (decor_weight=0, ma=0)
  - `flat`    (`d2l_r1_flat_ma`):  Dual-branch flat A/B chordal decorrelation on ΔW_ctx + K=2 Merge-Aware CE (r=8)
  - `op_frob` (`d2l_r2a_opfrob_ma`): Gauge-invariant operator Frobenius chordal decorrelation on ΔW_ctx + K=2 Merge-Aware CE (r=8)

Exports 9 vLLM/PEFT adapters per arm (`r=8 / r=16 / r=24`):
  single_squad (r=16), single_safety (r=16), native_concat_r24 (r=24), opmean_r24 (r=24),
  opsum_r16 (r=16), opsum_r8 (r=8), mcknots035_r8 (r=8), ag_iso_cts_r8 (r=8), text_concat (r=16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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
from parametric_skills import merge_adapters  # noqa: E402
from parametric_skills.stage25_fix import (  # noqa: E402
    SkillDocBatchSampler,
    export_decor_loss,
    export_op_frob_decor_loss,
    flatten_lora_ab,
    merge_loradict_opsum_svd,
    operator_space_diagnostics,
    pairwise_adapter_cosine,
)


def log_line(msg: str, log_file: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


class TwoSkillConvDataset(Dataset):
    """Exact Stage-1 SkillVec conversations for SQuAD (doc_label=0) and Safety (doc_label=1)."""

    def __init__(self, squad_jsonl: Path, safety_jsonl: Path):
        self.items: List[Dict[str, Any]] = []
        for doc_id, path in ((0, squad_jsonl), (1, safety_jsonl)):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.items.append({"messages": row["messages"], "doc_label": doc_id})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


class Qwen3InstructCollator:
    """Assistant-only label masking collator using Qwen3-4B-Instruct-2507 native chat template."""

    def __init__(self, tokenizer, max_length: int = 1024):
        self.tok = tokenizer
        self.max_length = int(max_length)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        ids_list, labels_list, doc_labels = [], [], []
        for item in batch:
            msgs = item["messages"]
            assert msgs[-1]["role"] == "assistant"
            prompt_text = self.tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full_text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_ids = self.tok(prompt_text, add_special_tokens=False)["input_ids"]
            f_ids = self.tok(full_text, add_special_tokens=False)["input_ids"]
            if len(f_ids) > self.max_length:
                a_len = max(1, len(f_ids) - len(p_ids))
                if a_len < self.max_length - 64:
                    keep_p = self.max_length - a_len
                    f_ids = p_ids[:keep_p] + f_ids[len(p_ids) :]
                    p_len = keep_p
                else:
                    f_ids = f_ids[: self.max_length]
                    p_len = min(len(p_ids), self.max_length)
            else:
                p_len = len(p_ids)
            lbl = [-100] * p_len + f_ids[p_len:]
            ids_list.append(f_ids)
            labels_list.append(lbl)
            doc_labels.append(int(item["doc_label"]))

        max_l = ((max(len(x) for x in ids_list) + 7) // 8) * 8
        bsz = len(ids_list)
        input_ids = torch.full((bsz, max_l), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
        labels = torch.full((bsz, max_l), -100, dtype=torch.long)
        for i, (seq, lbl) in enumerate(zip(ids_list, labels_list)):
            ln = len(seq)
            # Right padding is standard for Qwen3 SDPA causal attention with attention_mask
            input_ids[i, :ln] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, :ln] = 1
            labels[i, :ln] = torch.tensor(lbl, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
            "doc_label": torch.tensor(doc_labels, dtype=torch.long),
        }


def masked_lm_ce_loss(lm_head: nn.Module, last_hidden: torch.Tensor, labels: torch.Tensor, chunk_tokens: int = 512):
    shift_h = last_hidden[:, :-1, :]
    shift_y = labels[:, 1:]
    valid = shift_y != -100
    vh, vy = shift_h[valid], shift_y[valid]
    n_tok = int(vy.numel())
    if n_tok == 0:
        return last_hidden.sum() * 0.0, 0, 0
    correct = 0
    loss_sum = None
    use_ckpt = bool(vh.requires_grad)

    def _chunk_sum(h_p: torch.Tensor, y_p: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cross_entropy(lm_head(h_p).float(), y_p, reduction="sum")

    for s in range(0, n_tok, chunk_tokens):
        ch_h, ch_y = vh[s : s + chunk_tokens], vy[s : s + chunk_tokens]
        if use_ckpt:
            ch_l = torch.utils.checkpoint.checkpoint(_chunk_sum, ch_h, ch_y, use_reentrant=False)
        else:
            logits = lm_head(ch_h).float()
            correct += int((logits.argmax(dim=-1) == ch_y).sum().item())
            ch_l = torch.nn.functional.cross_entropy(logits, ch_y, reduction="sum")
        loss_sum = ch_l if loss_sum is None else (loss_sum + ch_l)
    return loss_sum / n_tok, n_tok, correct


@torch.no_grad()
def evaluate_val(
    hypernet: nn.Module,
    base_model: nn.Module,
    loader: DataLoader,
    ctx_feats: torch.Tensor,
    ctx_mask: torch.Tensor,
    lora_alpha: float,
    device: torch.device,
    mode: str = "single",
) -> Dict[str, float]:
    was_train = hypernet.training
    hypernet.eval()
    base_model.eval()

    ld_eval = None
    if mode != "base":
        raw2, _ = hypernet.generate_weights(ctx_feats, ctx_mask)
        bias_dict = hypernet.get_head_bias()
        ld2_full = d2l_raw_and_bias_to_ps_loradict(raw2, lora_alpha, bias_dict=bias_dict, add_bias=True)
        if mode == "single":
            ld_eval = ld2_full
        elif mode == "merge2_r8":
            ld_eval = merge_loradict_opsum_svd(ld2_full, rank=8)
        elif mode == "native_r24":
            ld_eval = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=1.0)
        else:
            raise ValueError(f"Unknown eval mode: {mode}")

    tot_loss, tot_tok, tot_corr = 0.0, 0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if mode == "base":
                out = base_model.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                )
            elif mode == "single":
                with attach_qwen3_downproj_loradict(base_model, ld_eval, doc_indices=batch["doc_label"]):
                    out = base_model.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        use_cache=False,
                    )
            else:
                with attach_qwen3_downproj_loradict(base_model, ld_eval, doc_indices=None):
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

    if was_train:
        hypernet.train()
    return {"loss": round(tot_loss / max(1, tot_tok), 5), "tok_acc": round(tot_corr / max(1, tot_tok), 5)}


@torch.no_grad()
def export_arm_adapters(
    hypernet: nn.Module,
    ctx2_feats: torch.Tensor,
    ctx2_mask: torch.Tensor,
    cat2_feats: torch.Tensor,
    cat2_mask: torch.Tensor,
    lora_alpha: float,
    out_adapters: Path,
    arm_tag: str,
) -> dict:
    hypernet.eval()
    raw2, _ = hypernet.generate_weights(ctx2_feats, ctx2_mask)
    raw_cat, _ = hypernet.generate_weights(cat2_feats, cat2_mask)
    bias_dict = hypernet.get_head_bias()

    ld2_ctx = d2l_raw_and_bias_to_ps_loradict(raw2, lora_alpha, bias_dict=None, add_bias=False)
    ld2_full = d2l_raw_and_bias_to_ps_loradict(raw2, lora_alpha, bias_dict=bias_dict, add_bias=True)
    ld_cat_full = d2l_raw_and_bias_to_ps_loradict(raw_cat, lora_alpha, bias_dict=bias_dict, add_bias=True)

    peft_ctx = [ps_loradict_to_qwen3_peft_sd(ld2_ctx, i) for i in range(2)]
    peft_singles = [ps_loradict_to_qwen3_peft_sd(ld2_full, i) for i in range(2)]

    # 1-2. Single skills (r=16)
    save_d2l_peft_dir(out_adapters / f"{arm_tag}_single_squad", peft_singles[0], rank=16, meta={"arm": arm_tag, "type": "single_squad"})
    save_d2l_peft_dir(out_adapters / f"{arm_tag}_single_safety", peft_singles[1], rank=16, meta={"arm": arm_tag, "type": "single_safety"})

    # 3. Text concat (r=16)
    save_d2l_peft_dir(
        out_adapters / f"{arm_tag}_text_concat",
        ps_loradict_to_qwen3_peft_sd(ld_cat_full, 0),
        rank=16,
        meta={"arm": arm_tag, "type": "text_concat"},
    )

    # 4. D2L Native chunk-concat (r=24: ΔW_ctx_0 + ΔW_ctx_1 + ΔW_bias)
    ld_nat24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=1.0)
    save_d2l_peft_dir(
        out_adapters / f"{arm_tag}_native_concat_r24",
        ps_loradict_to_qwen3_peft_sd(ld_nat24, 0),
        rank=24,
        meta={"arm": arm_tag, "type": "native_concat_r24"},
    )

    # 5. Exact operator mean (r=24: 0.5*ΔW_ctx_0 + 0.5*ΔW_ctx_1 + ΔW_bias)
    ld_mean24 = d2l_native_concat_loradict(raw2, bias_dict, lora_alpha, ctx_scale=0.5)
    save_d2l_peft_dir(
        out_adapters / f"{arm_tag}_opmean_r24",
        ps_loradict_to_qwen3_peft_sd(ld_mean24, 0),
        rank=24,
        meta={"arm": arm_tag, "type": "opmean_r24"},
    )

    # 6-7. SVD-compressed operator mean (r=16 and r=8)
    ld_op16 = merge_loradict_opsum_svd(ld2_full, rank=16)
    save_d2l_peft_dir(
        out_adapters / f"{arm_tag}_opsum_r16",
        ps_loradict_to_qwen3_peft_sd(ld_op16, 0),
        rank=16,
        meta={"arm": arm_tag, "type": "opsum_r16"},
    )
    ld_op8 = merge_loradict_opsum_svd(ld2_full, rank=8)
    save_d2l_peft_dir(
        out_adapters / f"{arm_tag}_opsum_r8",
        ps_loradict_to_qwen3_peft_sd(ld_op8, 0),
        rank=8,
        meta={"arm": arm_tag, "type": "opsum_r8"},
    )

    # 8. MC-KnOTS 0.35 (r=8)
    sd_mck = merge_adapters(peft_singles, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8)
    save_d2l_peft_dir(out_adapters / f"{arm_tag}_mcknots035_r8", sd_mck, rank=8, meta={"arm": arm_tag, "type": "mcknots035_r8"})

    # 9. AG-IsoCTS (r=8)
    sd_ag = merge_adapters(peft_singles, method="ag_iso_cts", alpha=1.0, target_rank=8)
    save_d2l_peft_dir(out_adapters / f"{arm_tag}_ag_iso_cts_r8", sd_ag, rank=8, meta={"arm": arm_tag, "type": "ag_iso_cts_r8"})

    # Diagnostics on both pure context delta (r=8) and full single adapter (r=16)
    diag_ctx = pairwise_adapter_cosine(peft_ctx, skill_names=["squad", "safety"])
    diag_ctx["operator_space_r8"] = operator_space_diagnostics(peft_ctx, trunc_rank=8)
    diag_full = pairwise_adapter_cosine(peft_singles, skill_names=["squad", "safety"])
    diag_full["operator_space_r8"] = operator_space_diagnostics(peft_singles, trunc_rank=8)
    return {"pure_ctx_delta_r8": diag_ctx, "full_single_r16": diag_full}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-tag", required=True)
    ap.add_argument("--decor-mode", choices=["none", "flat", "op_frob"], required=True)
    ap.add_argument("--decor-weight", type=float, default=1.5)
    ap.add_argument("--decor-margin", type=float, default=0.05)
    ap.add_argument("--merge-aware-weight", type=float, default=0.5)
    ap.add_argument("--merge-rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--adapters-out", type=Path, required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / f"train_{args.arm_tag}.log"

    ckpt_path = Path("/data/liuchenyu/models/doc-to-lora/qwen_4b_d2l/checkpoint-20000/pytorch_model.bin")
    base_path = Path("/data/liuchenyu/models/Qwen3-4B-Instruct-2507")
    skill_dir = Path("/data/liuchenyu/SkillMerge/configs/squad_safety_skills")
    conv_root = Path("/data/liuchenyu/SkillVec/work/conversations")

    log_line(f"[init] {vars(args)}", log_file)
    base_model, tokenizer, hypernet, meta = load_d2l_model_and_hypernet(ckpt_path, base_path, device)
    lora_alpha = meta["lora_alpha"]

    # Cache exact PerLayerActivations for squad.md, safety.md, and text_concat once
    squad_txt = (skill_dir / "squad.md").read_text(encoding="utf-8").strip()
    safety_txt = (skill_dir / "safety.md").read_text(encoding="utf-8").strip()
    concat_txt = f"{squad_txt}\n\n---\n\n{safety_txt}"

    ctx2_feats, ctx2_mask, lens2 = encode_d2l_ctx_features(base_model, tokenizer, [squad_txt, safety_txt], device)
    cat2_feats, cat2_mask, cat_lens = encode_d2l_ctx_features(base_model, tokenizer, [concat_txt], device)
    log_line(f"[cache] ctx2_feats={tuple(ctx2_feats.shape)} lens={lens2} cat2_len={cat_lens}", log_file)

    # Enable gradient checkpointing + input grads so frozen backbone cleanly passes grads to down_proj LoRA
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    for p in base_model.parameters():
        p.requires_grad_(False)
    for p in hypernet.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in hypernet.parameters() if p.requires_grad)
    log_line(f"[params] trainable hypernet params = {n_train:,}", log_file)

    train_ds = TwoSkillConvDataset(conv_root / "squad/train.jsonl", conv_root / "safety/train.jsonl")
    val_ds = TwoSkillConvDataset(conv_root / "squad/validation.jsonl", conv_root / "safety/validation.jsonl")
    collator = Qwen3InstructCollator(tokenizer, max_length=args.max_len)
    sampler = SkillDocBatchSampler([x["doc_label"] for x in train_ds.items], batch_size=args.bs, min_docs=2, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collator, num_workers=0)

    # Initial step-0 validation
    val_base = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="base")
    val0_s = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="single")
    val0_m = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="merge2_r8")
    val0_n = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="native_r24")
    log_line(f"[eval@0] base={val_base} single={val0_s} merge2_r8={val0_m} native_r24={val0_n}", log_file)

    no_decay = ("bias", "layernorm", "LayerNorm", "norm", "scaler_")
    named_hp = list(hypernet.named_parameters())
    param_groups = [
        {"params": [p for n, p in named_hp if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in named_hp if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    total_opt_steps = args.epochs * max(1, math.ceil(len(train_loader) / max(1, args.accum)))
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup, num_training_steps=total_opt_steps)
    log_line(f"[setup] train={len(train_ds)} val={len(val_ds)} total_opt_steps={total_opt_steps}", log_file)

    select_key = "merge2_r8" if args.merge_aware_weight > 0 else "single"
    best_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    doc_ids_all = torch.tensor([0, 1], dtype=torch.long, device=device)
    w_merge = float(args.merge_aware_weight)
    w_single = 1.0 - w_merge

    t0 = time.time()
    step, opt_step = 0, 0
    ce_s_acc, ce_m_acc, dec_acc = [], [], []
    hypernet.train()
    base_model.train()

    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            # Detach generated deltas & bias into fp32 leaves so backbone backward never holds Perceiver graph
            with torch.no_grad():
                raw_det, _ = hypernet.generate_weights(ctx2_feats, ctx2_mask)
                a_ctx_det = raw_det["down_proj"]["A"].detach()
                b_ctx_det = raw_det["down_proj"]["B"].detach()
                a_bias_det = hypernet.bias_A["down_proj"].detach()
                b_bias_det = hypernet.bias_B["down_proj"].detach()

            a_ctx_leaf = a_ctx_det.float().requires_grad_(True)
            b_ctx_leaf = b_ctx_det.float().requires_grad_(True)
            a_bias_leaf = a_bias_det.float().requires_grad_(True)
            b_bias_leaf = b_bias_det.float().requires_grad_(True)
            a_dtype, b_dtype = a_ctx_det.dtype, b_ctx_det.dtype
            del raw_det, a_ctx_det, b_ctx_det, a_bias_det, b_bias_det

            raw_leaf = {"down_proj": {"A": a_ctx_leaf, "B": b_ctx_leaf}}
            bias_leaf = {"down_proj": {"A": a_bias_leaf, "B": b_bias_leaf}}

            # 1. Cross-skill decorrelation strictly on context-dependent skill deltas ΔW_ctx (r=8)
            if args.decor_mode != "none" and args.decor_weight > 0:
                with torch.autocast(device_type="cuda", enabled=False):
                    ld_ctx_dec = d2l_raw_and_bias_to_ps_loradict(raw_leaf, lora_alpha, bias_dict=None, add_bias=False)
                    if args.decor_mode == "op_frob":
                        dec_loss, _ = export_op_frob_decor_loss(
                            ld_ctx_dec, doc_ids_all, margin=args.decor_margin, chordal=True
                        )
                    else:
                        fa, fb = flatten_lora_ab(ld_ctx_dec)
                        dec_loss, _, _ = export_decor_loss(
                            fa, fb, doc_ids_all, margin=args.decor_margin, chordal=True
                        )
                    if dec_loss is not None and torch.isfinite(dec_loss):
                        dec_acc.append(float(dec_loss.detach().item()))
                        ((args.decor_weight * dec_loss) / max(1, args.accum)).backward()
                    del ld_ctx_dec, dec_loss

            # 2. Single-skill CE (ΔW_ctx^(k) + ΔW_bias, exact r=16 1-chunk D2L)
            # Keep `attach_qwen3_downproj_loradict` active through `.backward()` so gradient checkpoint
            # recomputation runs the exact same LoRA-patched `down_proj.forward`.
            if w_single > 0:
                ld_s = d2l_raw_and_bias_to_ps_loradict(raw_leaf, lora_alpha, bias_dict=bias_leaf, add_bias=True)
                with attach_qwen3_downproj_loradict(base_model, ld_s, doc_indices=batch["doc_label"]):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lm_s = base_model.model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            use_cache=False,
                        )
                        ce_s, ntok_s, _ = masked_lm_ce_loss(base_model.lm_head, lm_s.last_hidden_state, batch["labels"])
                    if ntok_s > 0 and torch.isfinite(ce_s):
                        ((w_single * ce_s) / max(1, args.accum)).backward()
                        ce_s_acc.append(float(ce_s.detach().item()))
                del ld_s, lm_s, ce_s

            # 3. Merge-Aware CE on deployed rank-r merged operator: SVD_r(0.5*ΔW_ctx^0 + 0.5*ΔW_ctx^1 + ΔW_bias)
            if w_merge > 0:
                with torch.autocast(device_type="cuda", enabled=False):
                    ld_full = d2l_raw_and_bias_to_ps_loradict(raw_leaf, lora_alpha, bias_dict=bias_leaf, add_bias=True)
                    ld_m1 = merge_loradict_opsum_svd(ld_full, rank=int(args.merge_rank))
                with attach_qwen3_downproj_loradict(base_model, ld_m1, doc_indices=None):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lm_m = base_model.model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            use_cache=False,
                        )
                        ce_m, ntok_m, _ = masked_lm_ce_loss(base_model.lm_head, lm_m.last_hidden_state, batch["labels"])
                    if ntok_m > 0 and torch.isfinite(ce_m):
                        ((w_merge * ce_m) / max(1, args.accum)).backward()
                        ce_m_acc.append(float(ce_m.detach().item()))
                del ld_full, ld_m1, lm_m, ce_m

            # 4. Sanity check on step 0 that gradients flowed through frozen Qwen3 checkpointing
            if step == 0:
                assert a_ctx_leaf.grad is not None and float(a_ctx_leaf.grad.abs().sum()) > 0, "Zero grad on a_ctx_leaf!"
                assert b_ctx_leaf.grad is not None and float(b_ctx_leaf.grad.abs().sum()) > 0, "Zero grad on b_ctx_leaf!"
                assert a_bias_leaf.grad is not None and float(a_bias_leaf.grad.abs().sum()) > 0, "Zero grad on a_bias_leaf!"
                log_line(
                    f"[grad_check@0] |g_a_ctx|={float(a_ctx_leaf.grad.norm()):.4e} "
                    f"|g_b_ctx|={float(b_ctx_leaf.grad.norm()):.4e} "
                    f"|g_a_bias|={float(a_bias_leaf.grad.norm()):.4e} "
                    f"|g_b_bias|={float(b_bias_leaf.grad.norm()):.4e}",
                    log_file,
                )

            # 5. Backprop leaf gradients into HyperLoRA (1 single live forward pass) + bias params
            if (
                a_ctx_leaf.grad is not None
                and b_ctx_leaf.grad is not None
                and torch.isfinite(a_ctx_leaf.grad).all()
                and torch.isfinite(b_ctx_leaf.grad).all()
            ):
                raw_live, _ = hypernet.generate_weights(ctx2_feats, ctx2_mask)
                torch.autograd.backward(
                    [raw_live["down_proj"]["A"], raw_live["down_proj"]["B"]],
                    [a_ctx_leaf.grad.to(dtype=a_dtype), b_ctx_leaf.grad.to(dtype=b_dtype)],
                )
                del raw_live
            if a_bias_leaf.grad is not None and torch.isfinite(a_bias_leaf.grad).all():
                p_ba = hypernet.bias_A["down_proj"]
                g_ba = a_bias_leaf.grad.to(dtype=p_ba.dtype)
                p_ba.grad = g_ba if p_ba.grad is None else (p_ba.grad + g_ba)
            if b_bias_leaf.grad is not None and torch.isfinite(b_bias_leaf.grad).all():
                p_bb = hypernet.bias_B["down_proj"]
                g_bb = b_bias_leaf.grad.to(dtype=p_bb.dtype)
                p_bb.grad = g_bb if p_bb.grad is None else (p_bb.grad + g_bb)

            del a_ctx_leaf, b_ctx_leaf, a_bias_leaf, b_bias_leaf, raw_leaf, bias_leaf
            step += 1

            if step % max(1, args.accum) == 0:
                torch.nn.utils.clip_grad_norm_(hypernet.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1

                if opt_step % 30 == 0:
                    rec = {
                        "ep": epoch,
                        "opt": opt_step,
                        "tot": total_opt_steps,
                        "ce_s": round(sum(ce_s_acc) / max(1, len(ce_s_acc)), 4),
                        "ce_m": round(sum(ce_m_acc) / max(1, len(ce_m_acc)), 4),
                        "dec": round(sum(dec_acc) / max(1, len(dec_acc)), 4),
                        "lr": round(scheduler.get_last_lr()[0], 7),
                        "sec": round(time.time() - t0, 1),
                    }
                    log_line(f"[train] {json.dumps(rec)}", log_file)
                    ce_s_acc.clear()
                    ce_m_acc.clear()
                    dec_acc.clear()

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    vs = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="single")
                    vm = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="merge2_r8")
                    vn = evaluate_val(hypernet, base_model, val_loader, ctx2_feats, ctx2_mask, lora_alpha, device, mode="native_r24")
                    log_line(f"[eval@{opt_step}] single={vs} merge2_r8={vm} native_r24={vn}", log_file)
                    cur_loss = vm["loss"] if select_key == "merge2_r8" else vs["loss"]
                    if cur_loss < best_loss:
                        best_loss = cur_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in hypernet.state_dict().items()}
                    hypernet.train()
                    base_model.train()

    if best_state is not None:
        hypernet.load_state_dict(best_state, strict=True)
        hypernet.to(device=device, dtype=torch.float32)

    torch.save({k: v.detach().cpu().to(torch.bfloat16) for k, v in hypernet.state_dict().items()}, args.out_dir / "best_hypernet.pth")
    cos_after = export_arm_adapters(
        hypernet, ctx2_feats, ctx2_mask, cat2_feats, cat2_mask, lora_alpha, args.adapters_out, args.arm_tag
    )
    summary = {
        "arm_tag": args.arm_tag,
        "decor_mode": args.decor_mode,
        "decor_weight": args.decor_weight,
        "merge_aware_weight": args.merge_aware_weight,
        "merge_rank": args.merge_rank,
        "lr": args.lr,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "wall_s": round(time.time() - t0, 1),
        "val_select_key": select_key,
        "val_base": val_base,
        "val0_single": val0_s,
        "val0_merge2_r8": val0_m,
        "val0_native_r24": val0_n,
        "best_val_selected_loss": best_loss,
        "cosine_and_opspace_after": cos_after,
    }
    write_json_atomic(args.out_dir / f"summary_{args.arm_tag}.json", summary)
    log_line(f"[DONE] {args.arm_tag} wall={summary['wall_s']}s best_{select_key}_loss={best_loss} cos={cos_after}", log_file)


if __name__ == "__main__":
    main()
