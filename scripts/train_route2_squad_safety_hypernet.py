#!/usr/bin/env python3
"""Route 2: Merge-Aware Hypernetwork Training & Export on SkillVec's Exact SQuAD + Safety Split (Qwen3.5-4B).

Strictly trains on the exact same 7,600 train / 400 val conversations produced by upstream
`skillvec.data.{squad,safety}` in Stage 1 (`/data/liuchenyu/SkillVec/work/conversations/{squad,safety}`),
with exact `enable_thinking=False` chat rendering and frozen `Qwen3.5-4B` backbone + `metalora`.

Supports both our Merge-Aware training arms:
  - `flat`:    dual-branch chordal decorrelation + K=2 exact rank-8 Merge-Aware CE (`R1` counterpart)
  - `op_frob`: gauge-invariant operator Frobenius chordal decorrelation + K=2 Merge-Aware CE (`R2A` counterpart)

After training (selecting `best_ckpt` by `val_merge2_r8`), exports clean vLLM-compatible PEFT adapters:
  single_squad (r=8), single_safety (r=8), opsum_r8 (r=8), opsum_r16 (r=16),
  mc_knots_035 (r=8), ag_iso_cts (r=8), text_concat (r=8).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.mha.set_fastpath_enabled(False)

PS_INFER = Path("/data/liuchenyu/ParametricSkills/inference")
sys.path[:0] = [str(PS_INFER / "skilleval"), str(PS_INFER / "src")]

from adapters import SKILL_TOKEN_LIMIT, peft_tensors  # noqa: E402
from harness import write_json_atomic  # noqa: E402
from parametric_skills import merge_adapters  # noqa: E402
from parametric_skills.checkpoint import (  # noqa: E402
    CONTROL_TOKENS,
    architecture_config,
    load_components,
    move_tree,
    release_metadata,
    restore_special_embeddings,
    sha256,
    validate_components,
)
from parametric_skills.hypernetwork import Metanetwork  # noqa: E402
from parametric_skills.qwen35 import LoraQwen35ForConditionalGeneration  # noqa: E402
from parametric_skills.runtime import configure_backbone  # noqa: E402
from parametric_skills.stage25_fix import (  # noqa: E402
    SkillDocBatchSampler,
    expand_loradict_batch,
    export_decor_loss,
    export_op_frob_decor_loss,
    flatten_lora_ab,
    merge_loradict_opsum_svd,
    operator_space_diagnostics,
    pairwise_adapter_cosine,
)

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


def save_peft_dir(out_dir: Path, sd: Dict[str, torch.Tensor], rank: int, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = {}
    for k, v in sorted(sd.items()):
        t = v.detach().cpu().to(torch.bfloat16).contiguous()
        assert torch.isfinite(t).all(), f"Non-finite tensor {k} in {out_dir}"
        clean[k] = t
    assert len(clean) == 496, f"Expected 496 tensors, got {len(clean)}"
    save_file(clean, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(vllm_adapter_cfg(rank), indent=2) + "\n")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def log_line(msg: str, log_file: Path) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


@torch.no_grad()
def encode_single_skill_memory(
    backbone: LoraQwen35ForConditionalGeneration,
    tokenizer,
    metalora: dict,
    text: str,
    device: torch.device,
) -> torch.Tensor:
    enc = tokenizer(
        [text],
        max_length=SKILL_TOKEN_LIMIT,
        truncation=True,
        return_tensors="pt",
        padding="longest",
        pad_to_multiple_of=8,
    )
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        enc_out = backbone(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            loradict=metalora,
            use_cache=False,
            logits_to_keep=1,
        )
    return enc_out.memory_states.detach().to(dtype=torch.bfloat16)


class TwoSkillConvDataset(Dataset):
    """Loads exact Stage-1 SkillVec conversations for SQuAD (doc_label=0) and Safety (doc_label=1)."""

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


class NonThinkSingleTurnCollator:
    """Exact enable_thinking=False assistant-only label masking collator (matching Stage-1 SkillVec)."""

    def __init__(self, tokenizer, max_length: int = 1024):
        self.tok = tokenizer
        self.max_length = int(max_length)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        ids_list, labels_list, doc_labels = [], [], []
        for item in batch:
            msgs = item["messages"]
            assert msgs[-1]["role"] == "assistant"
            prompt_text = self.tok.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_text = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            p_ids = self.tok(prompt_text, add_special_tokens=False)["input_ids"]
            f_ids = self.tok(full_text, add_special_tokens=False)["input_ids"]
            if len(f_ids) > self.max_length:
                # Preserve prompt tail + full assistant reply when possible
                a_len = max(1, len(f_ids) - len(p_ids))
                if a_len < self.max_length - 64:
                    keep_p = self.max_length - a_len
                    f_ids = p_ids[:keep_p] + f_ids[len(p_ids):]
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

        max_l = max(len(x) for x in ids_list)
        max_l = ((max_l + 7) // 8) * 8
        bsz = len(ids_list)
        input_ids = torch.full((bsz, max_l), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_l), dtype=torch.long)
        labels = torch.full((bsz, max_l), -100, dtype=torch.long)
        for i, (seq, lbl) in enumerate(zip(ids_list, labels_list)):
            L = len(seq)
            # Left padding consistent with ParametricSkills
            input_ids[i, max_l - L :] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, max_l - L :] = 1
            labels[i, max_l - L :] = torch.tensor(lbl, dtype=torch.long)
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
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    loader: DataLoader,
    doc_mem_cache: torch.Tensor,
    device: torch.device,
    mode: str = "single",
) -> Dict[str, float]:
    was_train = network.training
    network.eval()
    backbone.eval()
    ld_m1 = None
    if mode == "merge2":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p2 = network.metanetwork(doc_mem_cache)
            ld2 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p2)
        ld_m1 = merge_loradict_opsum_svd(ld2, rank=int(network.lora_r))

    tot_loss, tot_tok, tot_corr = 0.0, 0, 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bsz = int(batch["input_ids"].shape[0])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if mode == "base":
                lm_out = backbone.model.language_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    ignore_mem_token=True,
                    use_gradient_checkpoint=False,
                    use_cache=False,
                )
            elif mode == "single":
                p_sub = network.metanetwork(doc_mem_cache.index_select(0, batch["doc_label"]))
                ld = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_sub)
                lm_out = backbone.model.language_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    loradict=ld,
                    ignore_mem_token=True,
                    use_gradient_checkpoint=False,
                    use_cache=False,
                )
            else:
                ld_mb = expand_loradict_batch(ld_m1, bsz)
                lm_out = backbone.model.language_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    loradict=ld_mb,
                    ignore_mem_token=True,
                    use_gradient_checkpoint=False,
                    use_cache=False,
                )
            ce, ntok, corr = masked_lm_ce_loss(backbone.lm_head, lm_out.last_hidden_state, batch["labels"])
        if ntok > 0:
            tot_loss += float(ce.item()) * ntok
            tot_tok += ntok
            tot_corr += corr
    if was_train:
        network.train()
    return {"loss": round(tot_loss / max(1, tot_tok), 5), "tok_acc": round(tot_corr / max(1, tot_tok), 5)}


@torch.no_grad()
def export_arm_adapters(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    doc_mem_cache: torch.Tensor,
    concat_mem: torch.Tensor,
    out_adapters: Path,
    arm_tag: str,
) -> dict:
    network.eval()
    backbone.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        plain2 = network.metanetwork(doc_mem_cache)
        ld2 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain2)
        plain_cat = network.metanetwork(concat_mem)
        ld_cat = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_cat)

    # Single skill PEFT dicts (rank=8)
    peft_singles: List[Dict[str, torch.Tensor]] = []
    for idx, sk in enumerate(("squad", "safety")):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p_i = network.metanetwork(doc_mem_cache[idx : idx + 1])
            ld_i = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_i)
        sd_i = peft_tensors(ld_i)
        peft_singles.append(sd_i)
        save_peft_dir(out_adapters / f"{arm_tag}_single_{sk}", sd_i, rank=8, meta={"arm": arm_tag, "type": f"single_{sk}"})

    # Text Concat (rank=8)
    sd_cat = peft_tensors(ld_cat)
    save_peft_dir(out_adapters / f"{arm_tag}_text_concat", sd_cat, rank=8, meta={"arm": arm_tag, "type": "text_concat"})

    # Exact deployed opsum_r8 (rank=8, 0.5 * (W_squad + W_safety))
    ld_op8 = merge_loradict_opsum_svd(ld2, rank=8)
    sd_op8 = peft_tensors(ld_op8)
    save_peft_dir(out_adapters / f"{arm_tag}_opsum_r8", sd_op8, rank=8, meta={"arm": arm_tag, "type": "opsum_r8"})

    # Exact zero-truncation opsum_r16 (rank=16, exact 0.5 * ΔW_squad + 0.5 * ΔW_safety)
    sd_op16: Dict[str, torch.Tensor] = {}
    keys_a = sorted(k for k in peft_singles[0] if k.endswith(".lora_A.weight"))
    for ka in keys_a:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        a0, a1 = peft_singles[0][ka].float(), peft_singles[1][ka].float()
        b0, b1 = peft_singles[0][kb].float(), peft_singles[1][kb].float()
        sd_op16[ka] = torch.cat([a0, a1], dim=0)
        sd_op16[kb] = torch.cat([0.5 * b0, 0.5 * b1], dim=1)
    save_peft_dir(out_adapters / f"{arm_tag}_opsum_r16", sd_op16, rank=16, meta={"arm": arm_tag, "type": "opsum_r16"})

    # MC-KnOTS 0.35 damped (rank=8, alpha=1.0)
    sd_mck = merge_adapters(
        peft_singles,
        method="mc_knots",
        alpha=1.0,
        residual_strength=0.35,
        target_rank=8,
    )
    save_peft_dir(out_adapters / f"{arm_tag}_mcknots035", sd_mck, rank=8, meta={"arm": arm_tag, "type": "mc_knots_035"})

    # AG-IsoCTS (rank=8, alpha=1.0)
    sd_ag = merge_adapters(
        peft_singles,
        method="ag_iso_cts",
        alpha=1.0,
        target_rank=8,
    )
    save_peft_dir(out_adapters / f"{arm_tag}_ag_iso_cts", sd_ag, rank=8, meta={"arm": arm_tag, "type": "ag_iso_cts"})

    cos_info = pairwise_adapter_cosine(peft_singles, skill_names=["squad", "safety"])
    cos_info["operator_space"] = operator_space_diagnostics(peft_singles, trunc_rank=8)
    return cos_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-tag", required=True)
    ap.add_argument("--decor-mode", choices=["flat", "op_frob"], required=True)
    ap.add_argument("--decor-weight", type=float, default=1.5)
    ap.add_argument("--decor-margin", type=float, default=0.05)
    ap.add_argument("--merge-aware-weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export-zeroshot", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--adapters-out", type=Path, required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / f"train_{args.arm_tag}.log"

    src_ckpt = Path("/data/liuchenyu/models/ParametricSkills-Qwen3.5-4B")
    base_model = "/data/liuchenyu/models/Qwen3.5-4B"
    skill_dir = Path("/data/liuchenyu/SkillMerge/configs/squad_safety_skills")
    conv_root = Path("/data/liuchenyu/SkillVec/work/conversations")

    log_line(f"[init] {vars(args)}", log_file)
    metadata, components = load_components("Qwen3.5-4B", src_ckpt, local_files_only=True, strict_release=True)
    cfg = architecture_config("Qwen3.5-4B")
    source, config, kwargs = configure_backbone(metadata, base_model, local_files_only=True)

    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left", use_fast=True, **kwargs)
    tokenizer.add_tokens(list(CONTROL_TOKENS))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone, _ = LoraQwen35ForConditionalGeneration.from_pretrained(
        source,
        config=config,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        use_safetensors=True,
        output_loading_info=True,
        **kwargs,
    )
    backbone.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    restore_special_embeddings(backbone, tokenizer, components["special_token_embeddings.pt"])

    network = Metanetwork(backbone, cfg, backbone.lora_params_numel(cfg.model.lora_r))
    validate_components(backbone, network, metadata, components)
    network.metanetwork.load_state_dict(components["metanetwork.pth"], strict=True)
    network.metanetwork.to(device=device, dtype=torch.float32)
    backbone.model.language_model.mem_tokens = nn.Parameter(
        components["mem_tokens.pt"].detach().to(device=device, dtype=torch.float32)
    )
    backbone.config.use_cache = False
    backbone.config.text_config.use_cache = False
    for p in backbone.parameters():
        p.requires_grad_(False)
    for p in network.metanetwork.parameters():
        p.requires_grad_(True)

    metalora = move_tree(components["metalora.pth"], device, torch.bfloat16)
    del components
    torch.cuda.empty_cache()

    squad_txt = (skill_dir / "squad.md").read_text(encoding="utf-8").strip()
    safety_txt = (skill_dir / "safety.md").read_text(encoding="utf-8").strip()
    concat_txt = f"{squad_txt}\n\n---\n\n{safety_txt}"

    mem_sq = encode_single_skill_memory(backbone, tokenizer, metalora, squad_txt, device).squeeze(0)
    mem_sf = encode_single_skill_memory(backbone, tokenizer, metalora, safety_txt, device).squeeze(0)
    doc_mem_cache = torch.stack([mem_sq, mem_sf], dim=0).contiguous()
    concat_mem = encode_single_skill_memory(backbone, tokenizer, metalora, concat_txt, device)
    del metalora
    torch.cuda.empty_cache()
    log_line(f"[cache] doc_mem_cache={tuple(doc_mem_cache.shape)} concat_mem={tuple(concat_mem.shape)}", log_file)

    if args.export_zeroshot:
        zs_cos = export_arm_adapters(network, backbone, doc_mem_cache, concat_mem, args.adapters_out, "zeroshot")
        log_line(f"[zeroshot] exported 7 adapters; cos={zs_cos}", log_file)

    train_ds = TwoSkillConvDataset(conv_root / "squad/train.jsonl", conv_root / "safety/train.jsonl")
    val_ds = TwoSkillConvDataset(conv_root / "squad/validation.jsonl", conv_root / "safety/validation.jsonl")
    collator = NonThinkSingleTurnCollator(tokenizer, max_length=args.max_len)
    sampler = SkillDocBatchSampler([x["doc_label"] for x in train_ds.items], batch_size=args.bs, min_docs=2, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collator, num_workers=0)

    val_base = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="base")
    val0_s = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="single")
    val0_m = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="merge2")
    log_line(f"[eval@0] base={val_base} single={val0_s} merge2_r8={val0_m}", log_file)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight", "norm1", "norm2")
    named_meta = list(network.metanetwork.named_parameters())
    param_groups = [
        {"params": [p for n, p in named_meta if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in named_meta if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    total_opt_steps = args.epochs * max(1, math.ceil(len(train_loader) / max(1, args.accum)))
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup, num_training_steps=total_opt_steps)
    log_line(f"[setup] train={len(train_ds)} val={len(val_ds)} total_opt_steps={total_opt_steps}", log_file)

    best_loss = float("inf")
    best_state: Dict[str, torch.Tensor] | None = None
    doc_ids_all = torch.tensor([0, 1], dtype=torch.long, device=device)
    w_merge = float(args.merge_aware_weight)
    w_single = 1.0 - w_merge

    t0 = time.time()
    step, opt_step = 0, 0
    ce_s_acc, ce_m_acc, dec_acc = [], [], []
    network.train()
    backbone.train()

    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                plain_cache_det = network.metanetwork(doc_mem_cache)
            plain_leaf = plain_cache_det.float().requires_grad_(True)
            plain_dtype = plain_cache_det.dtype
            del plain_cache_det

            # 1. Decorrelation across K=2 skills
            with torch.autocast(device_type="cuda", enabled=False):
                ld2_dec = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                if args.decor_mode == "op_frob":
                    dec_loss, _ = export_op_frob_decor_loss(ld2_dec, doc_ids_all, margin=args.decor_margin, chordal=True)
                else:
                    fa, fb = flatten_lora_ab(ld2_dec)
                    dec_loss, _, _ = export_decor_loss(fa, fb, doc_ids_all, margin=args.decor_margin, chordal=True)
                if args.decor_weight > 0 and dec_loss is not None:
                    dec_acc.append(float(dec_loss.detach().item()))
                    ((args.decor_weight * dec_loss) / max(1, args.accum)).backward()
                del ld2_dec, dec_loss

            # 2. Single-skill CE
            if w_single > 0:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    p_sub = plain_leaf.index_select(0, batch["doc_label"])
                    ld_s = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_sub)
                    lm_s = backbone.model.language_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        loradict=ld_s,
                        ignore_mem_token=True,
                        use_gradient_checkpoint=True,
                        use_cache=False,
                    )
                    ce_s, ntok_s, _ = masked_lm_ce_loss(backbone.lm_head, lm_s.last_hidden_state, batch["labels"])
                if ntok_s > 0 and torch.isfinite(ce_s):
                    ((w_single * ce_s) / max(1, args.accum)).backward()
                    ce_s_acc.append(float(ce_s.detach().item()))
                del p_sub, ld_s, lm_s, ce_s

            # 3. Exact deployed K=2 Merge-Aware CE (rank-8 opsum SVD)
            if w_merge > 0:
                with torch.autocast(device_type="cuda", enabled=False):
                    ld2 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                    ld_m1 = merge_loradict_opsum_svd(ld2, rank=int(network.lora_r))
                    ld_mb = expand_loradict_batch(ld_m1, int(batch["input_ids"].shape[0]))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lm_m = backbone.model.language_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        loradict=ld_mb,
                        ignore_mem_token=True,
                        use_gradient_checkpoint=True,
                        use_cache=False,
                    )
                    ce_m, ntok_m, _ = masked_lm_ce_loss(backbone.lm_head, lm_m.last_hidden_state, batch["labels"])
                if ntok_m > 0 and torch.isfinite(ce_m):
                    ((w_merge * ce_m) / max(1, args.accum)).backward()
                    ce_m_acc.append(float(ce_m.detach().item()))
                del ld2, ld_m1, ld_mb, lm_m, ce_m

            # 4. Backprop leaf gradient into metanetwork
            if plain_leaf.grad is not None and torch.isfinite(plain_leaf.grad).all():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    p_live = network.metanetwork(doc_mem_cache)
                p_live.backward(plain_leaf.grad.to(dtype=plain_dtype))
                del p_live
            del plain_leaf
            step += 1

            if step % max(1, args.accum) == 0:
                torch.nn.utils.clip_grad_norm_(network.metanetwork.parameters(), 1.0)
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
                    ce_s_acc.clear(); ce_m_acc.clear(); dec_acc.clear()

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    vs = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="single")
                    vm = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="merge2")
                    log_line(f"[eval@{opt_step}] single={vs} merge2_r8={vm}", log_file)
                    if vm["loss"] < best_loss:
                        best_loss = vm["loss"]
                        best_state = {k: v.detach().cpu().clone() for k, v in network.metanetwork.state_dict().items()}
                    network.train()
                    backbone.train()

    if best_state is not None:
        network.metanetwork.load_state_dict(best_state, strict=True)
        network.metanetwork.to(device=device, dtype=torch.float32)

    torch.save({k: v.detach().cpu().to(torch.bfloat16) for k, v in network.metanetwork.state_dict().items()}, args.out_dir / "best_metanetwork.pth")
    cos_after = export_arm_adapters(network, backbone, doc_mem_cache, concat_mem, args.adapters_out, args.arm_tag)
    summary = {
        "arm_tag": args.arm_tag,
        "decor_mode": args.decor_mode,
        "decor_weight": args.decor_weight,
        "merge_aware_weight": args.merge_aware_weight,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "wall_s": round(time.time() - t0, 1),
        "val_base": val_base,
        "val0_single": val0_s,
        "val0_merge2_r8": val0_m,
        "best_val_merge2_r8_loss": best_loss,
        "cosine_and_opspace_after": cos_after,
    }
    write_json_atomic(args.out_dir / f"summary_{args.arm_tag}.json", summary)
    log_line(f"[DONE] {args.arm_tag} wall={summary['wall_s']}s best_merge2_loss={best_loss} cos={cos_after}", log_file)


if __name__ == "__main__":
    main()
