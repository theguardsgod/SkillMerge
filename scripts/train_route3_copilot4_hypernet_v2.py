#!/usr/bin/env python3
"""Route 3 v2: Disciplined Merge-Aware Hypernetwork Training & Export (Qwen3.5-4B, 4-Skill Copilot).

Clean, modular, single-variable-toggleable upgrade over v1 (`train_route3_copilot4_hypernet.py`):
  1. `--sampler-mode balanced`: exact 2 samples per skill per micro-batch (bs=8 -> 1,900 batches / 950 exact
     opt steps per epoch, 100.0% of all 15,200 training sequences, fixing v1's 936-step early truncation).
  2. `--ce-balance {token, beta05, skill_equal}` + optional `--skill-ce-weights`: eliminates the 89%
     Safety+IFEval token-pooling dominance (v1 had SQ 1.57% / TL 9.47% / SF 42.50% / IF 46.47%).
  3. `--val-select {skill_equal, token}`: logs exact per-skill val loss & acc for all 4 skills and selects
     best checkpoint by equal-weighted 4-skill `merge4` loss (instead of 91% Safety+IFEval token average).
  4. `--in-loop-p`: exact differentiable common-input projection `A <- A - P (P^T A)` inside training,
     eval, and export so `Delta W P = 0` holds structurally while all 4 skills learn strictly outside P.
  5. `--op-norm-weight`: optional gauge-invariant per-skill operator Frobenius L2 penalty to prevent
     low-token skills from exploding in norm (`70.2 vs 32.7` in v1) and reduce spurious activation energy.
  6. `--kl-weight` & `--kl-skills`: optional targeted base-model KL preservation `KL(p_base || p_merged)`
     on specified skills only (e.g. `ifeval`), preserving base instruction-following without degrading Safety.
  7. `--merge-rank {8, 32}` & `--merge-scale` (default 0.25): supports exact r=32 or deployed r=8 merge CE.
  8. `--save-epoch-ckpts`: exports adapters at Epoch 1 boundary AND final best, giving 1-ep vs 2-ep for free.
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
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.mha.set_fastpath_enabled(False)

PS_INFER = Path("/data/liuchenyu/ParametricSkills/inference")
sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    str(PS_INFER / "skilleval"),
    str(PS_INFER / "src"),
]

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
from skillvec import common_inputs  # noqa: E402

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
SKILL_TO_ID = {s: i for i, s in enumerate(SKILLS)}
TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]
GROUP_TO_PEFT = {
    "attention": "self_attn",
    "linear_attention": "linear_attn",
    "mlp": "mlp",
}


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


def load_p_projectors(p_dir: Path, device: torch.device) -> Dict[tuple, torch.Tensor]:
    """Load SkillVec orthonormal common-input bases P keyed by `(layer_int, group_str, proj_name)`."""
    raw = common_inputs.load(p_dir)
    peft_to_group = {v: k for k, v in GROUP_TO_PEFT.items()}
    prefix = "base_model.model.model.language_model.layers."
    out: Dict[tuple, torch.Tensor] = {}
    for key, mat in raw.items():
        if not key.startswith(prefix):
            raise ValueError(f"Unexpected P key: {key}")
        rest = key[len(prefix):]
        layer_s, p_group, proj = rest.split(".", 2)
        group = peft_to_group[p_group]
        # P has shape (d_in, k_p) with orthonormal columns P^T P = I
        out[(int(layer_s), group, proj)] = mat.to(device=device, dtype=torch.float32).contiguous()
    assert len(out) == 248, f"Expected 248 P matrices, got {len(out)}"
    return out


def apply_in_loop_p(loradict: dict, p_map: Optional[Dict[tuple, torch.Tensor]]) -> dict:
    """Differentiably project input-side A <- A - P (P^T A) in ParametricSkills loradict convention.

    In ParametricSkills, forward is `(x @ A) @ B` where `A` has shape `(B_skills, d_in, r)` and
    `P` has shape `(d_in, k_p)`. Removing span(P) from rows of `A^T` is exact:
      `A_proj = A - P @ (P^T @ A)`  (in float32, cast back to A's dtype).
    """
    if p_map is None:
        return loradict
    out = {}
    for layer, groups in loradict.items():
        l_out = {}
        for group, modules in groups.items():
            g_out = {}
            for proj, fac in modules.items():
                a = fac["A"]
                p = p_map[(int(layer), group, proj)]
                a_f = a.float()
                # (B, d_in, r) -> coeff (B, k_p, r) = einsum('dk,bdr->bkr')
                coeff = torch.matmul(p.T.unsqueeze(0), a_f)
                a_proj = a_f - torch.matmul(p.unsqueeze(0), coeff)
                g_out[proj] = {"A": a_proj.to(dtype=a.dtype), "B": fac["B"], "C": fac.get("C")}
            l_out[group] = g_out
        out[layer] = l_out
    return out


def merge_loradict_exact_concat(loradict: dict, scale: float = 0.25) -> dict:
    """Exact zero-truncation K-skill operator sum as rank-(K*r) concatenated factors (differentiable)."""
    out = {}
    for layer, groups in loradict.items():
        l_out = {}
        for group, modules in groups.items():
            g_out = {}
            for proj, fac in modules.items():
                # A: (K, d_in, r) -> (1, d_in, K*r); B: (K, r, d_out) -> (1, K*r, d_out)
                a = fac["A"]
                b = fac["B"]
                k_cnt, d_in, r = a.shape
                d_out = b.shape[2]
                a_cat = a.permute(1, 0, 2).reshape(1, d_in, k_cnt * r).contiguous()
                b_cat = (b * float(scale)).reshape(1, k_cnt * r, d_out).contiguous()
                g_out[proj] = {"A": a_cat, "B": b_cat, "C": None}
            l_out[group] = g_out
        out[layer] = l_out
    return out


def merge_loradict_scaled_opsum_svd(loradict: dict, rank: int, scale: float = 0.25) -> dict:
    """Merge K-skill loradict with arbitrary scale (default 0.25 = average) and SVD truncation to `rank`."""
    if rank >= 32:
        return merge_loradict_exact_concat(loradict, scale=scale)
    ld_m1 = merge_loradict_opsum_svd(loradict, rank=rank)
    # `merge_loradict_opsum_svd` computes exact `1/K * sum`; adjust if `scale != 1/K`
    k_cnt = None
    for groups in loradict.values():
        for mods in groups.values():
            for fac in mods.values():
                k_cnt = int(fac["A"].shape[0])
                break
            if k_cnt is not None:
                break
        if k_cnt is not None:
            break
    ratio = float(scale) * float(k_cnt or 4)
    if abs(ratio - 1.0) < 1e-7:
        return ld_m1
    out = {}
    for layer, groups in ld_m1.items():
        out[layer] = {
            g: {p: {"A": fac["A"], "B": fac["B"] * ratio, "C": fac.get("C")} for p, fac in mods.items()}
            for g, mods in groups.items()
        }
    return out


def compute_op_frob_norm_loss(loradict: dict, target_frob: float = 0.0) -> tuple[torch.Tensor, List[float]]:
    """Gauge-invariant per-skill operator Frobenius norm penalty in O(r^2) via Gram matrices.

    If `target_frob > 0`, applies hinge `ReLU(||Delta W_k||_F - target_frob)^2` per skill;
    otherwise applies smooth mean squared Frobenius norm `mean_k ||Delta W_k||_F^2 / 1000.0`.
    """
    k_cnt = None
    for groups in loradict.values():
        for mods in groups.values():
            for fac in mods.values():
                k_cnt = int(fac["A"].shape[0])
                break
            if k_cnt is not None:
                break
        if k_cnt is not None:
            break
    assert k_cnt is not None
    dev = next(iter(next(iter(next(iter(loradict.values())).values())).values()))["A"].device
    skill_sq = torch.zeros(k_cnt, dtype=torch.float32, device=dev)
    with torch.autocast(device_type=dev.type, enabled=False):
        for groups in loradict.values():
            for mods in groups.values():
                for fac in mods.values():
                    a = fac["A"].float()  # (K, d_in, r)
                    b = fac["B"].float()  # (K, r, d_out)
                    ga = torch.bmm(a.transpose(1, 2), a)  # (K, r, r)
                    gb = torch.bmm(b, b.transpose(1, 2))  # (K, r, r)
                    skill_sq = skill_sq + (ga * gb).sum(dim=(1, 2)).clamp_min(0.0)
        skill_frob = torch.sqrt(skill_sq.clamp_min(1e-12))
        if target_frob > 0.0:
            loss = F.relu(skill_frob - float(target_frob)).pow(2).mean() / max(float(target_frob) ** 2, 1.0)
        else:
            loss = skill_sq.mean() / 1000.0
    return loss, [round(float(x), 3) for x in skill_frob.detach().cpu().tolist()]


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


class BalancedFourSkillBatchSampler(Sampler):
    """Exact stratified batch sampler: every batch has `bs // K` examples from EACH of the K skills.

    For K=4 skills with 3,800 samples each and bs=8: yields exactly 1,900 batches (100.0% coverage,
    zero dropped samples, zero skill-count jitter across batches).
    """

    def __init__(self, labels: Sequence[int], batch_size: int = 8, seed: int = 42):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.groups: Dict[int, List[int]] = {}
        for idx, lab in enumerate(labels):
            self.groups.setdefault(int(lab), []).append(idx)
        self.keys = sorted(self.groups.keys())
        self.k = len(self.keys)
        assert self.batch_size % self.k == 0, f"batch_size {self.batch_size} must be divisible by K={self.k}"
        self.per_skill = self.batch_size // self.k
        self.n_batches = min(len(v) // self.per_skill for v in self.groups.values())

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = random.Random(self.seed + 1000 * self.epoch)
        self.epoch += 1
        shuffled = {}
        for k in self.keys:
            lst = list(self.groups[k])
            rng.shuffle(lst)
            shuffled[k] = lst
        batches = []
        for b in range(self.n_batches):
            s = b * self.per_skill
            e = s + self.per_skill
            batch = []
            for k in self.keys:
                batch.extend(shuffled[k][s:e])
            rng.shuffle(batch)
            batches.append(batch)
        rng.shuffle(batches)
        return iter(batches)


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


def balanced_masked_lm_ce_loss(
    lm_head: nn.Module,
    last_hidden: torch.Tensor,
    labels: torch.Tensor,
    doc_labels: torch.Tensor,
    balance_mode: str = "skill_equal",
    skill_weights: Optional[Sequence[float]] = None,
    skill_mean_tokens: Optional[Sequence[float]] = None,
    chunk_tokens: int = 512,
):
    """Memory-efficient chunked masked LM CE supporting `token`, `beta05`, `skill_equal`, and `global_skill_equal`."""
    shift_h = last_hidden[:, :-1, :]
    shift_y = labels[:, 1:]
    bsz, seq_m1 = shift_y.shape
    valid = shift_y != -100
    n_per_seq = valid.sum(dim=1)  # (B,)
    tot_tok = int(n_per_seq.sum().item())
    if tot_tok == 0:
        return last_hidden.sum() * 0.0, 0

    sw = [1.0, 1.0, 1.0, 1.0] if skill_weights is None else [float(x) for x in skill_weights]

    # Build exact per-token weight vector aligned with `valid` positions
    seq_w = torch.zeros(bsz, dtype=torch.float32, device=last_hidden.device)
    if balance_mode == "token":
        for i in range(bsz):
            if n_per_seq[i] > 0:
                seq_w[i] = sw[int(doc_labels[i].item())]
        tok_weights = seq_w[:, None].expand(bsz, seq_m1)[valid]
        tok_weights = tok_weights / tok_weights.sum().clamp_min(1e-12)
    elif balance_mode == "beta05":
        # L_beta with beta=0.5: each token in sequence i has weight sw_i * n_i^{-0.5}
        for i in range(bsz):
            ni = int(n_per_seq[i].item())
            if ni > 0:
                seq_w[i] = sw[int(doc_labels[i].item())] * (float(ni) ** -0.5)
        tok_weights = seq_w[:, None].expand(bsz, seq_m1)[valid]
        tok_weights = tok_weights / tok_weights.sum().clamp_min(1e-12)
    elif balance_mode == "skill_equal":
        # Per-micro-batch skill normalization (can amplify short examples within a skill)
        present_skills = {}
        for i in range(bsz):
            ni = int(n_per_seq[i].item())
            if ni > 0:
                sk = int(doc_labels[i].item())
                present_skills[sk] = present_skills.get(sk, 0) + ni
        w_sum = sum(sw[sk] for sk in present_skills)
        for i in range(bsz):
            ni = int(n_per_seq[i].item())
            if ni > 0:
                sk = int(doc_labels[i].item())
                seq_w[i] = (sw[sk] / max(w_sum, 1e-12)) / float(present_skills[sk])
        tok_weights = seq_w[:, None].expand(bsz, seq_m1)[valid]
    elif balance_mode == "global_skill_equal":
        # Fixed dataset-level mean-token normalization: exact 25/25/25/25 epoch skill balance
        # with EXACT 1.0x intra-skill token proportionality (zero short-refusal amplification!).
        assert skill_mean_tokens is not None and len(skill_mean_tokens) == len(sw)
        w_sum = max(sum(sw), 1e-12)
        per_skill_cnt = max(1.0, float(bsz) / float(len(sw)))
        for i in range(bsz):
            ni = int(n_per_seq[i].item())
            if ni > 0:
                sk = int(doc_labels[i].item())
                seq_w[i] = (sw[sk] / w_sum) / (per_skill_cnt * max(float(skill_mean_tokens[sk]), 1e-6))
        tok_weights = seq_w[:, None].expand(bsz, seq_m1)[valid]
    else:
        raise ValueError(f"Unknown balance_mode: {balance_mode}")

    vh = shift_h[valid]
    vy = shift_y[valid]
    use_ckpt = bool(vh.requires_grad)

    def _chunk_weighted_ce(h_p: torch.Tensor, y_p: torch.Tensor, w_p: torch.Tensor) -> torch.Tensor:
        per_tok = F.cross_entropy(lm_head(h_p).float(), y_p, reduction="none")
        return (per_tok * w_p).sum()

    loss_sum = None
    for s in range(0, tot_tok, chunk_tokens):
        ch_h = vh[s : s + chunk_tokens]
        ch_y = vy[s : s + chunk_tokens]
        ch_w = tok_weights[s : s + chunk_tokens]
        if use_ckpt:
            ch_l = torch.utils.checkpoint.checkpoint(_chunk_weighted_ce, ch_h, ch_y, ch_w, use_reentrant=False)
        else:
            ch_l = _chunk_weighted_ce(ch_h, ch_y, ch_w)
        loss_sum = ch_l if loss_sum is None else (loss_sum + ch_l)
    return loss_sum, tot_tok


def targeted_base_kl_loss(
    lm_head: nn.Module,
    merged_hidden_sub: torch.Tensor,
    base_hidden_sub: torch.Tensor,
    labels_sub: torch.Tensor,
    chunk_tokens: int = 512,
):
    """Memory-efficient forward KL(p_base || p_merged) on assistant tokens of sliced KL-skill rows."""
    shift_hm = merged_hidden_sub[:, :-1, :]
    shift_hb = base_hidden_sub[:, :-1, :].detach()
    shift_y = labels_sub[:, 1:]
    valid = shift_y != -100
    n_tok = int(valid.sum().item())
    if n_tok == 0:
        return None, 0

    vm = shift_hm[valid]
    vb = shift_hb[valid]
    use_ckpt = bool(vm.requires_grad)

    def _chunk_kl(hm_p: torch.Tensor, hb_p: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            log_p_base = F.log_softmax(lm_head(hb_p).float(), dim=-1)
            p_base = log_p_base.exp()
        log_p_m = F.log_softmax(lm_head(hm_p).float(), dim=-1)
        return (p_base * (log_p_base - log_p_m)).sum(dim=-1).sum()

    kl_sum = None
    for s in range(0, n_tok, chunk_tokens):
        ch_m = vm[s : s + chunk_tokens]
        ch_b = vb[s : s + chunk_tokens]
        if use_ckpt:
            ch_k = torch.utils.checkpoint.checkpoint(_chunk_kl, ch_m, ch_b, use_reentrant=False)
        else:
            ch_k = _chunk_kl(ch_m, ch_b)
        kl_sum = ch_k if kl_sum is None else (kl_sum + ch_k)
    return kl_sum / float(n_tok), n_tok


@torch.no_grad()
def evaluate_val_per_skill(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    loader: DataLoader,
    doc_mem_cache: torch.Tensor,
    p_map: Optional[Dict[tuple, torch.Tensor]],
    device: torch.device,
    mode: str = "single",
    merge_rank: int = 8,
    merge_scale: float = 0.25,
) -> Dict[str, Any]:
    """Evaluates BOTH global token average AND exact per-skill loss/acc + 4-skill equal-weight mean."""
    was_train = network.training
    network.eval()
    backbone.eval()
    ld_m1 = None
    if mode == "merge4":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p4 = network.metanetwork(doc_mem_cache)
            ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p4)
            ld4 = apply_in_loop_p(ld4, p_map)
        ld_m1 = merge_loradict_scaled_opsum_svd(ld4, rank=merge_rank, scale=merge_scale)

    sk_loss = [0.0] * 4
    sk_tok = [0] * 4
    sk_corr = [0] * 4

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
                ld = apply_in_loop_p(ld, p_map)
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

            shift_h = lm_out.last_hidden_state[:, :-1, :]
            shift_y = batch["labels"][:, 1:]
            for i in range(bsz):
                valid_i = shift_y[i] != -100
                nt = int(valid_i.sum().item())
                if nt == 0:
                    continue
                sk = int(batch["doc_label"][i].item())
                vh = shift_h[i][valid_i]
                vy = shift_y[i][valid_i]
                # Chunk logits to keep eval VRAM flat
                l_sum = 0.0
                c_sum = 0
                for s in range(0, nt, 512):
                    logits = backbone.lm_head(vh[s : s + 512]).float()
                    y_c = vy[s : s + 512]
                    l_sum += float(F.cross_entropy(logits, y_c, reduction="sum").item())
                    c_sum += int((logits.argmax(dim=-1) == y_c).sum().item())
                sk_loss[sk] += l_sum
                sk_tok[sk] += nt
                sk_corr[sk] += c_sum

    if was_train:
        network.train()

    per_skill = {}
    eq_losses, eq_accs = [], []
    for idx, sk in enumerate(SKILLS):
        l_avg = sk_loss[idx] / max(1, sk_tok[idx])
        a_avg = sk_corr[idx] / max(1, sk_tok[idx])
        per_skill[sk] = {"loss": round(l_avg, 5), "tok_acc": round(a_avg, 5), "tokens": sk_tok[idx]}
        eq_losses.append(l_avg)
        eq_accs.append(a_avg)
    tot_tok = max(1, sum(sk_tok))
    return {
        "skill_eq_loss": round(sum(eq_losses) / 4.0, 5),
        "skill_eq_acc": round(sum(eq_accs) / 4.0, 5),
        "token_loss": round(sum(sk_loss) / tot_tok, 5),
        "token_acc": round(sum(sk_corr) / tot_tok, 5),
        "per_skill": per_skill,
    }


@torch.no_grad()
def export_arm_adapters(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    doc_mem_cache: torch.Tensor,
    concat_mem: torch.Tensor,
    p_map: Optional[Dict[tuple, torch.Tensor]],
    out_adapters: Path,
    export_tag: str,
    merge_scale: float = 0.25,
) -> dict:
    network.eval()
    backbone.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        plain4 = network.metanetwork(doc_mem_cache)
        ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain4)
        ld4 = apply_in_loop_p(ld4, p_map)
        plain_cat = network.metanetwork(concat_mem)
        ld_cat = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_cat)
        ld_cat = apply_in_loop_p(ld_cat, p_map)

    _, per_skill_frob = compute_op_frob_norm_loss(ld4, target_frob=0.0)

    peft_singles: List[Dict[str, torch.Tensor]] = []
    for idx, sk in enumerate(SKILLS):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            p_i = network.metanetwork(doc_mem_cache[idx : idx + 1])
            ld_i = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_i)
            ld_i = apply_in_loop_p(ld_i, p_map)
        sd_i = peft_tensors(ld_i)
        peft_singles.append(sd_i)
        save_peft_dir(out_adapters / f"{export_tag}_single_{sk}", sd_i, rank=8, meta={"arm": export_tag, "type": f"single_{sk}"})

    # Text Concat (r=8)
    sd_cat = peft_tensors(ld_cat)
    save_peft_dir(out_adapters / f"{export_tag}_text_concat", sd_cat, rank=8, meta={"arm": export_tag, "type": "text_concat"})

    # Deployed opsum_r8 (r=8)
    ld_op8 = merge_loradict_scaled_opsum_svd(ld4, rank=8, scale=merge_scale)
    sd_op8 = peft_tensors(ld_op8)
    save_peft_dir(out_adapters / f"{export_tag}_opsum_r8", sd_op8, rank=8, meta={"arm": export_tag, "type": "opsum_r8", "scale": merge_scale})

    # Zero-truncation opsum_r32 (r=32)
    sd_op32: Dict[str, torch.Tensor] = {}
    keys_a = sorted(k for k in peft_singles[0] if k.endswith(".lora_A.weight"))
    for ka in keys_a:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        sd_op32[ka] = torch.cat([s[ka].float() for s in peft_singles], dim=0)
        sd_op32[kb] = torch.cat([float(merge_scale) * s[kb].float() for s in peft_singles], dim=1)
    save_peft_dir(out_adapters / f"{export_tag}_opsum_r32", sd_op32, rank=32, meta={"arm": export_tag, "type": "opsum_r32", "scale": merge_scale})

    # MC-KnOTS 0.35 (r=8)
    sd_mck = merge_adapters(peft_singles, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8)
    save_peft_dir(out_adapters / f"{export_tag}_mcknots035", sd_mck, rank=8, meta={"arm": export_tag, "type": "mc_knots_035"})

    # AG-IsoCTS (r=8)
    sd_ag = merge_adapters(peft_singles, method="ag_iso_cts", alpha=1.0, target_rank=8)
    save_peft_dir(out_adapters / f"{export_tag}_ag_iso_cts", sd_ag, rank=8, meta={"arm": export_tag, "type": "ag_iso_cts"})

    cos_info = pairwise_adapter_cosine(peft_singles, skill_names=SKILLS)
    cos_info["operator_space"] = operator_space_diagnostics(peft_singles, trunc_rank=8)
    cos_info["per_skill_frob_norm"] = {SKILLS[i]: per_skill_frob[i] for i in range(4)}
    return cos_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-tag", required=True)
    ap.add_argument("--decor-mode", choices=["flat", "op_frob"], default="op_frob")
    ap.add_argument("--decor-proj-weighting", default="uniform")
    ap.add_argument("--decor-weight", type=float, default=1.5)
    ap.add_argument("--decor-margin", type=float, default=0.05)
    ap.add_argument("--merge-aware-weight", type=float, default=0.5)
    ap.add_argument("--merge-rank", type=int, default=8, choices=[8, 32])
    ap.add_argument("--merge-scale", type=float, default=0.25)
    ap.add_argument("--sampler-mode", choices=["balanced", "legacy"], default="balanced")
    ap.add_argument("--ce-balance", choices=["token", "beta05", "skill_equal", "global_skill_equal"], default="global_skill_equal")
    ap.add_argument("--skill-ce-weights", default="1.0,1.0,1.0,1.0")
    ap.add_argument("--val-select", choices=["skill_equal", "token"], default="skill_equal")
    ap.add_argument("--in-loop-p", action="store_true")
    ap.add_argument("--op-norm-weight", type=float, default=0.0)
    ap.add_argument("--op-norm-target", type=float, default=12.0)
    ap.add_argument("--kl-weight", type=float, default=0.0)
    ap.add_argument("--kl-skills", default="ifeval")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-epoch-ckpts", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--adapters-out", type=Path, required=True)
    args = ap.parse_args()

    skill_weights = [float(x) for x in args.skill_ce_weights.split(",")]
    assert len(skill_weights) == 4
    kl_skill_ids = {SKILL_TO_ID[s.strip()] for s in args.kl_skills.split(",") if s.strip()} if args.kl_weight > 0 else set()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / f"train_{args.arm_tag}.log"

    src_ckpt = Path("/data/liuchenyu/models/ParametricSkills-Qwen3.5-4B")
    base_model = "/data/liuchenyu/models/Qwen3.5-4B"
    skill_dir = Path("/data/liuchenyu/SkillMerge/configs/copilot4_skills")
    tok_root = Path("/data/liuchenyu/SkillMerge/work/route3_4skill/tokenized/qwen35_4b")
    p_dir = Path("/data/liuchenyu/SkillVec/work/common_inputs/qwen35_4b")

    log_line(f"[init] {vars(args)}", log_file)
    p_map = load_p_projectors(p_dir, device) if args.in_loop_p else None
    if p_map is not None:
        log_line(f"[in_loop_p] Loaded 248 orthonormal common-input bases P from {p_dir}", log_file)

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

    train_ds = PreTokenizedFourSkillDataset(tok_root, "train")
    val_ds = PreTokenizedFourSkillDataset(tok_root, "validation")
    im_start_id = tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
    assert train_ds.items[0]["input_ids"][0] == im_start_id

    # Compute exact dataset-level mean supervised token count per skill (under exact max_len truncation)
    sk_tok_sums = [0] * 4
    sk_cnts = [0] * 4
    for item in train_ds.items:
        ids, lbl = item["input_ids"], item["labels"]
        if len(ids) > args.max_len:
            first_sup = next((i for i, y in enumerate(lbl) if y != -100), len(ids))
            a_len = len(ids) - first_sup
            if 0 < a_len < args.max_len - 64:
                lbl = lbl[: args.max_len - a_len] + lbl[first_sup:]
            else:
                lbl = lbl[: args.max_len]
        sk_id = int(item["doc_label"])
        sk_tok_sums[sk_id] += sum(1 for y in lbl[1:] if y != -100)
        sk_cnts[sk_id] += 1
    skill_mean_tokens = [sk_tok_sums[k] / max(1, sk_cnts[k]) for k in range(4)]
    log_line(f"[ce_stats] skill_mean_tokens={ {SKILLS[k]: round(skill_mean_tokens[k], 3) for k in range(4)} }", log_file)

    collator = LeftPadTokenizedCollator(tokenizer.pad_token_id, max_length=args.max_len)
    if args.sampler_mode == "balanced":
        sampler = BalancedFourSkillBatchSampler([x["doc_label"] for x in train_ds.items], batch_size=args.bs, seed=args.seed)
    else:
        sampler = SkillDocBatchSampler([x["doc_label"] for x in train_ds.items], batch_size=args.bs, min_docs=4, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collator, num_workers=0)

    def pick_metric(val_dict: dict) -> float:
        return val_dict["skill_eq_loss"] if args.val_select == "skill_equal" else val_dict["token_loss"]

    val_base = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="base")
    val0_s = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
    val0_m = evaluate_val_per_skill(
        network, backbone, val_loader, doc_mem_cache, p_map, device,
        mode="merge4", merge_rank=args.merge_rank, merge_scale=args.merge_scale,
    )
    log_line(f"[eval@0] base={val_base}", log_file)
    log_line(f"[eval@0] single={val0_s}", log_file)
    log_line(f"[eval@0] merge4={val0_m}", log_file)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight", "norm1", "norm2")
    named_meta = list(network.metanetwork.named_parameters())
    param_groups = [
        {"params": [p for n, p in named_meta if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in named_meta if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    total_opt_steps = args.epochs * max(1, math.ceil(len(train_loader) / max(1, args.accum)))
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup, num_training_steps=total_opt_steps)
    log_line(f"[setup] train={len(train_ds)} val={len(val_ds)} batches/ep={len(train_loader)} total_opt_steps={total_opt_steps}", log_file)

    best_loss = float("inf")
    best_step = 0
    best_state: Dict[str, torch.Tensor] | None = None
    epoch_exports: Dict[str, Any] = {}
    doc_ids_all = torch.arange(len(SKILLS), dtype=torch.long, device=device)
    w_merge = float(args.merge_aware_weight)
    w_single = 1.0 - w_merge

    t0 = time.time()
    step, opt_step = 0, 0
    ce_s_acc, ce_m_acc, dec_acc, norm_acc, kl_acc = [], [], [], [], []
    last_frob = [0.0, 0.0, 0.0, 0.0]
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

            # 1. Operator decorrelation + optional operator norm regularization (after in-loop P)
            with torch.autocast(device_type="cuda", enabled=False):
                ld4_dec = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                ld4_dec = apply_in_loop_p(ld4_dec, p_map)
                reg_total = None
                if args.decor_weight > 0:
                    if args.decor_mode == "op_frob":
                        dec_loss, _ = export_op_frob_decor_loss(
                            ld4_dec, doc_ids_all, margin=args.decor_margin, chordal=True,
                            proj_weighting=args.decor_proj_weighting,
                        )
                    else:
                        fa, fb = flatten_lora_ab(ld4_dec)
                        dec_loss, _, _ = export_decor_loss(fa, fb, doc_ids_all, margin=args.decor_margin, chordal=True)
                    if dec_loss is not None:
                        dec_acc.append(float(dec_loss.detach().item()))
                        reg_total = args.decor_weight * dec_loss
                if args.op_norm_weight > 0:
                    n_loss, last_frob = compute_op_frob_norm_loss(ld4_dec, target_frob=args.op_norm_target)
                    norm_acc.append(float(n_loss.detach().item()))
                    term_n = args.op_norm_weight * n_loss
                    reg_total = term_n if reg_total is None else (reg_total + term_n)
                else:
                    with torch.no_grad():
                        _, last_frob = compute_op_frob_norm_loss(ld4_dec, target_frob=0.0)
                if reg_total is not None:
                    (reg_total / max(1, args.accum)).backward()
                del ld4_dec, reg_total

            # Optional frozen base hidden states sliced ONLY to KL-skill rows (4x faster!)
            kl_idx = None
            base_hidden_kl = None
            if args.kl_weight > 0 and kl_skill_ids:
                kl_rows = [i for i, d in enumerate(batch["doc_label"].tolist()) if d in kl_skill_ids]
                if kl_rows:
                    kl_idx = torch.tensor(kl_rows, dtype=torch.long, device=device)
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        base_out = backbone.model.language_model(
                            input_ids=batch["input_ids"].index_select(0, kl_idx),
                            attention_mask=batch["attention_mask"].index_select(0, kl_idx),
                            ignore_mem_token=True,
                            use_gradient_checkpoint=False,
                            use_cache=False,
                        )
                        base_hidden_kl = base_out.last_hidden_state.detach()
                        del base_out

            # 2. Single-skill balanced CE
            if w_single > 0:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    p_sub = plain_leaf.index_select(0, batch["doc_label"])
                    ld_s = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_sub)
                    ld_s = apply_in_loop_p(ld_s, p_map)
                    lm_s = backbone.model.language_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        loradict=ld_s,
                        ignore_mem_token=True,
                        use_gradient_checkpoint=True,
                        use_cache=False,
                    )
                    ce_s, ntok_s = balanced_masked_lm_ce_loss(
                        backbone.lm_head, lm_s.last_hidden_state, batch["labels"], batch["doc_label"],
                        balance_mode=args.ce_balance, skill_weights=skill_weights,
                        skill_mean_tokens=skill_mean_tokens,
                    )
                if ntok_s > 0 and torch.isfinite(ce_s):
                    ((w_single * ce_s) / max(1, args.accum)).backward()
                    ce_s_acc.append(float(ce_s.detach().item()))
                del p_sub, ld_s, lm_s, ce_s

            # 3. Deployed K=4 Merge-Aware CE (+ targeted Base KL on merged output)
            if w_merge > 0:
                with torch.autocast(device_type="cuda", enabled=False):
                    ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                    ld4 = apply_in_loop_p(ld4, p_map)
                    ld_m1 = merge_loradict_scaled_opsum_svd(ld4, rank=args.merge_rank, scale=args.merge_scale)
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
                    ce_m, ntok_m = balanced_masked_lm_ce_loss(
                        backbone.lm_head, lm_m.last_hidden_state, batch["labels"], batch["doc_label"],
                        balance_mode=args.ce_balance, skill_weights=skill_weights,
                        skill_mean_tokens=skill_mean_tokens,
                    )
                    merge_obj = w_merge * ce_m if (ntok_m > 0 and torch.isfinite(ce_m)) else None
                    if ntok_m > 0 and torch.isfinite(ce_m):
                        ce_m_acc.append(float(ce_m.detach().item()))
                    if base_hidden_kl is not None and kl_idx is not None and args.kl_weight > 0:
                        kl_l, ntok_kl = targeted_base_kl_loss(
                            backbone.lm_head,
                            lm_m.last_hidden_state.index_select(0, kl_idx),
                            base_hidden_kl,
                            batch["labels"].index_select(0, kl_idx),
                        )
                        if kl_l is not None and ntok_kl > 0 and torch.isfinite(kl_l):
                            kl_acc.append(float(kl_l.detach().item()))
                            term_kl = args.kl_weight * kl_l
                            merge_obj = term_kl if merge_obj is None else (merge_obj + term_kl)
                if merge_obj is not None:
                    (merge_obj / max(1, args.accum)).backward()
                del ld4, ld_m1, ld_mb, lm_m, ce_m, merge_obj
            del base_hidden_kl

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
                        "norm": round(sum(norm_acc) / max(1, len(norm_acc)), 4) if norm_acc else 0.0,
                        "kl": round(sum(kl_acc) / max(1, len(kl_acc)), 4) if kl_acc else 0.0,
                        "frob": last_frob,
                        "lr": round(scheduler.get_last_lr()[0], 7),
                        "sec": round(time.time() - t0, 1),
                    }
                    log_line(f"[train] {json.dumps(rec)}", log_file)
                    ce_s_acc.clear(); ce_m_acc.clear(); dec_acc.clear(); norm_acc.clear(); kl_acc.clear()

                if args.eval_every > 0 and opt_step % args.eval_every == 0:
                    vs = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
                    vm = evaluate_val_per_skill(
                        network, backbone, val_loader, doc_mem_cache, p_map, device,
                        mode="merge4", merge_rank=args.merge_rank, merge_scale=args.merge_scale,
                    )
                    log_line(f"[eval@{opt_step}] single_eq={vs['skill_eq_loss']} merge4_eq={vm['skill_eq_loss']} merge4_tok={vm['token_loss']} per_sk={vm['per_skill']}", log_file)
                    cur_m = pick_metric(vm)
                    if cur_m < best_loss:
                        best_loss = cur_m
                        best_step = opt_step
                        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in network.metanetwork.state_dict().items()})

        # End-of-epoch evaluation & optional epoch snapshot export
        vs_ep = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
        vm_ep = evaluate_val_per_skill(
            network, backbone, val_loader, doc_mem_cache, p_map, device,
            mode="merge4", merge_rank=args.merge_rank, merge_scale=args.merge_scale,
        )
        log_line(f"[eval@ep{epoch}_step{opt_step}] single_eq={vs_ep['skill_eq_loss']} merge4_eq={vm_ep['skill_eq_loss']} merge4_tok={vm_ep['token_loss']} per_sk={vm_ep['per_skill']}", log_file)
        cur_m = pick_metric(vm_ep)
        if cur_m < best_loss or best_state is None:
            best_loss = cur_m
            best_step = opt_step
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in network.metanetwork.state_dict().items()})

        if args.save_epoch_ckpts and epoch < args.epochs:
            ep_tag = f"{args.arm_tag}_ep{epoch}"
            ep_state = copy.deepcopy({k: v.detach().cpu() for k, v in network.metanetwork.state_dict().items()})
            torch.save(ep_state, args.out_dir / f"metanetwork_{ep_tag}.pth")
            ep_cos = export_arm_adapters(
                network, backbone, doc_mem_cache, concat_mem, p_map,
                args.adapters_out, ep_tag, merge_scale=args.merge_scale,
            )
            epoch_exports[ep_tag] = {"opt_step": opt_step, "val_merge4": vm_ep, "val_single": vs_ep, "geom": ep_cos}
            log_line(f"[export@{ep_tag}] frob={ep_cos['per_skill_frob_norm']} op_cos={ep_cos['operator_space']['mean_op_frob_cos']}", log_file)
            network.train()
            backbone.train()

    # Load best checkpoint overall and export final adapters
    assert best_state is not None
    network.metanetwork.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    torch.save(best_state, args.out_dir / f"metanetwork_best_{args.arm_tag}.pth")
    cos_after = export_arm_adapters(
        network, backbone, doc_mem_cache, concat_mem, p_map,
        args.adapters_out, args.arm_tag, merge_scale=args.merge_scale,
    )
    summary = {
        "arm_tag": args.arm_tag,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "skills": SKILLS,
        "opt_steps": opt_step,
        "best_step": best_step,
        "best_val_metric": best_loss,
        "val_base": val_base,
        "val0_single": val0_s,
        "val0_merge4": val0_m,
        "val_end_single": vs_ep,
        "val_end_merge4": vm_ep,
        "epoch_exports": epoch_exports,
        "cosine_and_opspace_after": cos_after,
        "wall_s": round(time.time() - t0, 1),
    }
    write_json_atomic(args.out_dir / f"summary_{args.arm_tag}.json", summary)
    log_line(f"[done] best_step={best_step} best_val={best_loss} frob={cos_after['per_skill_frob_norm']} wall_s={summary['wall_s']}", log_file)


if __name__ == "__main__":
    main()
