#!/usr/bin/env python3
"""Route 3: Merge-Aware Hypernetwork Training & Export on Enterprise Copilot 4-Skill Stack (Qwen3.5-4B).

Trains on the EXACT same pre-tokenized `15,200` train / `800` val sequences produced by upstream
`skillvec.examples.build` for all 4 skills (`squad`, `safety`, `tool_calling`, `ifeval`), ensuring
100% bit-for-bit tokenization and assistant-only label-masking parity with Native SFT (`SkillVec` + baselines).

Supports both Merge-Aware arms:
  - `r2a_opfrob_ma`: gauge-invariant operator Frobenius chordal decorrelation + K=4 Merge-Aware CE
  - `r1_flat_ma`:    dual-branch flattened chordal decorrelation + K=4 Merge-Aware CE

Selects best checkpoint by `val_merge4_r8` loss and exports clean vLLM-compatible PEFT adapters:
  single_{squad,safety,tool_calling,ifeval} (r=8), opsum_r8 (r=8), opsum_r32 (r=32),
  mcknots035 (r=8), ag_iso_cts (r=8), text_concat (r=8).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    restore_special_embeddings,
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

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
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


class PreTokenizedFourSkillDataset(Dataset):
    """Reads exact `skillvec.examples.build` tokenized JSONLs for all 4 skills."""

    def __init__(self, tok_root: Path, split: str):
        self.items: List[Dict[str, Any]] = []
        for doc_id, sk in enumerate(SKILLS):
            p = tok_root / sk / f"{split}.jsonl"
            for line in p.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                row = json.loads(line)
                self.items.append(
                    {
                        "input_ids": row["input_ids"],
                        "labels": row["labels"],
                        "doc_label": doc_id,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


class LeftPadTokenizedCollator:
    """Left-pads exact pre-tokenized sequences, safeguarding rare >max_len safety outliers."""

    def __init__(self, pad_id: int, max_length: int = 1536):
        self.pad_id = int(pad_id)
        self.max_length = int(max_length)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        ids_list, labels_list, doc_labels = [], [], []
        for item in batch:
            ids = item["input_ids"]
            lbl = item["labels"]
            if len(ids) > self.max_length:
                # Preserve supervised assistant tokens when capping rare long safety prompts
                first_sup = next((i for i, y in enumerate(lbl) if y != -100), len(ids))
                a_len = len(ids) - first_sup
                if 0 < a_len < self.max_length - 64:
                    keep_p = self.max_length - a_len
                    ids = ids[:keep_p] + ids[first_sup:]
                    lbl = lbl[:keep_p] + lbl[first_sup:]
                else:
                    ids = ids[: self.max_length]
                    lbl = lbl[: self.max_length]
            ids_list.append(ids)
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
    if mode == "merge4":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p4 = network.metanetwork(doc_mem_cache)
            ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p4)
        ld_m1 = merge_loradict_opsum_svd(ld4, rank=int(network.lora_r))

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
        plain4 = network.metanetwork(doc_mem_cache)
        ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain4)
        plain_cat = network.metanetwork(concat_mem)
        ld_cat = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_cat)

    peft_singles: List[Dict[str, torch.Tensor]] = []
    for idx, sk in enumerate(SKILLS):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p_i = network.metanetwork(doc_mem_cache[idx : idx + 1])
            ld_i = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_i)
        sd_i = peft_tensors(ld_i)
        peft_singles.append(sd_i)
        save_peft_dir(out_adapters / f"{arm_tag}_single_{sk}", sd_i, rank=8, meta={"arm": arm_tag, "type": f"single_{sk}"})

    # Text Concat (r=8)
    sd_cat = peft_tensors(ld_cat)
    save_peft_dir(out_adapters / f"{arm_tag}_text_concat", sd_cat, rank=8, meta={"arm": arm_tag, "type": "text_concat"})

    # Exact deployed opsum_r8 (r=8, 0.25 * sum B_k A_k)
    ld_op8 = merge_loradict_opsum_svd(ld4, rank=8)
    sd_op8 = peft_tensors(ld_op8)
    save_peft_dir(out_adapters / f"{arm_tag}_opsum_r8", sd_op8, rank=8, meta={"arm": arm_tag, "type": "opsum_r8"})

    # Exact zero-truncation opsum_r32 (r=32, exact 0.25 * sum B_k A_k)
    sd_op32: Dict[str, torch.Tensor] = {}
    keys_a = sorted(k for k in peft_singles[0] if k.endswith(".lora_A.weight"))
    for ka in keys_a:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        sd_op32[ka] = torch.cat([s[ka].float() for s in peft_singles], dim=0)
        sd_op32[kb] = torch.cat([0.25 * s[kb].float() for s in peft_singles], dim=1)
    save_peft_dir(out_adapters / f"{arm_tag}_opsum_r32", sd_op32, rank=32, meta={"arm": arm_tag, "type": "opsum_r32"})

    # MC-KnOTS 0.35 damped (r=8, alpha=1.0)
    sd_mck = merge_adapters(peft_singles, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8)
    save_peft_dir(out_adapters / f"{arm_tag}_mcknots035", sd_mck, rank=8, meta={"arm": arm_tag, "type": "mc_knots_035"})

    # AG-IsoCTS (r=8, alpha=1.0)
    sd_ag = merge_adapters(peft_singles, method="ag_iso_cts", alpha=1.0, target_rank=8)
    save_peft_dir(out_adapters / f"{arm_tag}_ag_iso_cts", sd_ag, rank=8, meta={"arm": arm_tag, "type": "ag_iso_cts"})

    cos_info = pairwise_adapter_cosine(peft_singles, skill_names=SKILLS)
    cos_info["operator_space"] = operator_space_diagnostics(peft_singles, trunc_rank=8)
    return cos_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-tag", required=True)
    ap.add_argument("--decor-mode", choices=["flat", "op_frob"], required=True)
    ap.add_argument("--decor-weight", type=float, default=1.5)
    ap.add_argument("--decor-margin", type=float, default=0.05)
    ap.add_argument("--merge-aware-weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=1536)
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
    skill_dir = Path("/data/liuchenyu/SkillMerge/configs/copilot4_skills")
    tok_root = Path("/data/liuchenyu/SkillMerge/work/route3_4skill/tokenized/qwen35_4b")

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

    doc_texts = [(skill_dir / f"{sk}.md").read_text(encoding="utf-8").strip() for sk in SKILLS]
    concat_txt = "\n\n---\n\n".join(doc_texts)
    mems = [encode_single_skill_memory(backbone, tokenizer, metalora, t, device).squeeze(0) for t in doc_texts]
    doc_mem_cache = torch.stack(mems, dim=0).contiguous()
    concat_mem = encode_single_skill_memory(backbone, tokenizer, metalora, concat_txt, device)
    del metalora
    torch.cuda.empty_cache()
    log_line(f"[cache] doc_mem_cache={tuple(doc_mem_cache.shape)} concat_mem={tuple(concat_mem.shape)}", log_file)

    if args.export_zeroshot:
        zs_cos = export_arm_adapters(network, backbone, doc_mem_cache, concat_mem, args.adapters_out, "zeroshot")
        log_line(f"[zeroshot] exported adapters; cos={zs_cos}", log_file)

    train_ds = PreTokenizedFourSkillDataset(tok_root, "train")
    val_ds = PreTokenizedFourSkillDataset(tok_root, "validation")
    # Sanity verify exact tokenizer ID alignment with SkillVec tokenized files
    im_start_id = tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
    assert train_ds.items[0]["input_ids"][0] == im_start_id, "Tokenizer ID mismatch with SkillVec tokenized data!"

    collator = LeftPadTokenizedCollator(tokenizer.pad_token_id, max_length=args.max_len)
    sampler = SkillDocBatchSampler([x["doc_label"] for x in train_ds.items], batch_size=args.bs, min_docs=4, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collator, num_workers=0)

    val_base = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="base")
    val0_s = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="single")
    val0_m = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="merge4")
    log_line(f"[eval@0] base={val_base} single={val0_s} merge4_r8={val0_m}", log_file)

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
    doc_ids_all = torch.arange(len(SKILLS), dtype=torch.long, device=device)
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

            # 1. Decorrelation across K=4 skills (6 pairwise constraints)
            with torch.autocast(device_type="cuda", enabled=False):
                ld4_dec = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                if args.decor_mode == "op_frob":
                    dec_loss, _ = export_op_frob_decor_loss(ld4_dec, doc_ids_all, margin=args.decor_margin, chordal=True)
                else:
                    fa, fb = flatten_lora_ab(ld4_dec)
                    dec_loss, _, _ = export_decor_loss(fa, fb, doc_ids_all, margin=args.decor_margin, chordal=True)
                if args.decor_weight > 0 and dec_loss is not None:
                    dec_acc.append(float(dec_loss.detach().item()))
                    ((args.decor_weight * dec_loss) / max(1, args.accum)).backward()
                del ld4_dec, dec_loss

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

            # 3. Exact deployed K=4 Merge-Aware CE (rank-8 opsum SVD)
            if w_merge > 0:
                with torch.autocast(device_type="cuda", enabled=False):
                    ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                    ld_m1 = merge_loradict_opsum_svd(ld4, rank=int(network.lora_r))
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
                del ld4, ld_m1, ld_mb, lm_m, ce_m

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

                if args.eval_every > 0 and opt_step % args.eval_every == 0:
                    vs = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="single")
                    vm = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="merge4")
                    log_line(f"[eval@{opt_step}] single={vs} merge4_r8={vm}", log_file)
                    if vm["loss"] < best_loss:
                        best_loss = vm["loss"]
                        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in network.metanetwork.state_dict().items()})

    # Final eval
    vs_end = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="single")
    vm_end = evaluate_val(network, backbone, val_loader, doc_mem_cache, device, mode="merge4")
    log_line(f"[eval@final] single={vs_end} merge4_r8={vm_end}", log_file)
    if vm_end["loss"] < best_loss or best_state is None:
        best_loss = vm_end["loss"]
        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in network.metanetwork.state_dict().items()})

    network.metanetwork.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    torch.save(best_state, args.out_dir / f"metanetwork_best_{args.arm_tag}.pth")
    cos_after = export_arm_adapters(network, backbone, doc_mem_cache, concat_mem, args.adapters_out, args.arm_tag)
    summary = {
        "arm_tag": args.arm_tag,
        "skills": SKILLS,
        "decor_mode": args.decor_mode,
        "decor_weight": args.decor_weight,
        "merge_aware_weight": args.merge_aware_weight,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "val_base": val_base,
        "val0_single": val0_s,
        "val0_merge4_r8": val0_m,
        "best_val_merge4_r8_loss": best_loss,
        "val_end_single": vs_end,
        "val_end_merge4_r8": vm_end,
        "cosine_and_opspace_after": cos_after,
        "wall_s": round(time.time() - t0, 1),
    }
    write_json_atomic(args.out_dir / f"summary_{args.arm_tag}.json", summary)
    log_line(f"[done] best_val_merge4_r8={best_loss} wall_s={summary['wall_s']} cos={cos_after['operator_space']}", log_file)


if __name__ == "__main__":
    main()
