#!/usr/bin/env python3
"""Route 3 Mainline: R2 Stop-Grad Random-Subset 1.0x Sum + R1-B Out-of-Domain Silence Hypernetwork.

Strictly isolated brand-new trainer (zero modifications to legacy `train_route3_copilot4_hypernet*.py`).

Core innovations directly solving the two causal mechanisms proven in Step 0 (T0-T5):
  1. **R1-B Out-of-Domain Silence (`--r1b-kl-weight`, `--r1b-hid-weight`)**:
     - For every balanced micro-batch (exact 2 examples per skill), computes frozen base hidden states
       `h_base` (`loradict=None`, `no_grad`), then pairs each sample of skill `i` with a deterministically
       balanced deranged OOD adapter `j != i` (exact `[2, 2, 2, 2]` OOD counts per micro-batch; every
       directed pair `(i, j)` visited uniformly every 3 micro-batches).
     - Enforces out-of-domain silence via:
         (a) Per-sequence-equal forward `KL(p_base || p_ood)` on assistant tokens (`labels != -100`), and
         (b) Per-sequence-equal relative hidden-state L2 `||h_ood - h_base||^2 / (||h_base||^2 + 1e-6)`
             on ALL non-pad tokens (`attention_mask == 1`, pinning prompt KV/DeltaNet state + response!).
     - Gradient flows 100% exclusively to OOD adapter `j` (exact 0.0 to `i`). Breaks the pretrained 95%
       shared factor trunk and eliminates `1.0x sum` overshoot (`hit_max`) and off-diagonal damage.
  2. **R2 Stop-Grad Random-Subset 1.0x Sum Merge-Aware CE (`--r2-sg-sum-weight`)**:
     - Samples active subset size `K in {2, 3, 4}` (default probs `0.25 / 0.25 / 0.50`) and for each
       skill `i` constructs an exact zero-truncation rank-`(K*8)` `loradict` at **`scale=1.0`** by
       concatenating LIVE `(A_i, B_i)` with `.detach()`ed `(A_j, B_j)` for `K-1` other skills `j != i`.
     - Computes `global_skill_equal` CE in ONE batched forward pass.
     - Gradient from task-`i` CE flows 100% exclusively to adapter `i` and **EXACTLY 0.0** to all `j != i`,
       making cross-skill capability cloning mathematically impossible while optimizing true `1.0x` sum
       composability across all `K in {1, 2, 3, 4}`!
  3. **Built-in `--run-grad-unit-tests` Verification**:
     - Verifies exact IEEE 0.0 zero-leak gradients for both R2-SG-Sum and R1-B, algebraic equivalence of
       exact-concat sum, balanced derangement coverage, step-0 loss/grad magnitudes, and peak VRAM.
  4. **Self-Contained Exports + PushPlus Progress**:
     - Exports 4 singles, `sum_r32` (1.0x), `sum_r8` (1.0x SVD), `avg_r32` (0.25x), `mcknots035` (r=8),
       `ag_iso_cts` (r=8), `text_concat` (r=8), AND 4 Leave-One-Out 3-skill `1.0x` sums (`sum_QST/QSI/QTI/STI`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
SKILL_CODES = ["Q", "S", "T", "I"]
TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]
GROUP_TO_PEFT = {
    "attention": "self_attn",
    "linear_attention": "linear_attn",
    "mlp": "mlp",
}
NOTIFY_SCRIPT = Path("/data/liuchenyu/SkillMerge/scripts/pushplus_notify.py")


def pushplus_send(title: str, content: str, enabled: bool = True) -> None:
    if not enabled or not NOTIFY_SCRIPT.exists():
        return
    try:
        subprocess.run(
            ["python3", str(NOTIFY_SCRIPT), "--title", title, "--content", content],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
    except Exception:
        pass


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
        out[(int(layer_s), group, proj)] = mat.to(device=device, dtype=torch.float32).contiguous()
    assert len(out) == 248, f"Expected 248 P matrices, got {len(out)}"
    return out


def apply_in_loop_p(loradict: dict, p_map: Optional[Dict[tuple, torch.Tensor]]) -> dict:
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
                coeff = torch.matmul(p.T.unsqueeze(0), a_f)
                a_proj = a_f - torch.matmul(p.unsqueeze(0), coeff)
                g_out[proj] = {"A": a_proj.to(dtype=a.dtype), "B": fac["B"], "C": fac.get("C")}
            l_out[group] = g_out
        out[layer] = l_out
    return out


def merge_loradict_exact_concat(loradict: dict, scale: float = 1.0) -> dict:
    """Exact zero-truncation K-skill operator sum as rank-(K*r) concatenated factors."""
    out = {}
    for layer, groups in loradict.items():
        l_out = {}
        for group, modules in groups.items():
            g_out = {}
            for proj, fac in modules.items():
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


def merge_loradict_scaled_opsum_svd(loradict: dict, rank: int, scale: float = 1.0) -> dict:
    """Merge K-skill loradict with arbitrary scale and SVD truncation to `rank`."""
    if rank >= 32:
        return merge_loradict_exact_concat(loradict, scale=scale)
    ld_m1 = merge_loradict_opsum_svd(loradict, rank=rank)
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


def build_stopgrad_subset_sum_loradict(
    ld4: dict,
    doc_labels: torch.Tensor,
    subset_peers: List[List[int]],
    scale: float = 1.0,
) -> dict:
    """Build per-batch-item rank-(K*r) exact-concat sum where ONLY slot `i` has live grad.

    Args:
        ld4: 4-skill loradict with A `(4, d_in, r)`, B `(4, r, d_out)` derived from `plain_leaf`.
        doc_labels: `(bsz,)` skill index for each example in batch.
        subset_peers: length-4 list where `subset_peers[i]` lists the `K-1` distinct peer skill IDs `j != i`
            to concatenate (with `.detach()`) alongside live skill `i`. All 4 lists must have equal length `K-1`.
        scale: additive scaling factor (default `1.0` = exact unit sum!).

    Returns:
        Per-batch-item `loradict` with A `(bsz, d_in, K*r)` and B `(bsz, K*r, d_out)`.
        Backward from example `b` (with skill `i = doc_labels[b]`) sends gradient EXCLUSIVELY to skill `i`
        and exact IEEE 0.0 to all `j != i`.
    """
    assert len(subset_peers) == 4
    n_peers = len(subset_peers[0])
    for i, peers in enumerate(subset_peers):
        assert len(peers) == n_peers and i not in peers and len(set(peers)) == n_peers
    idx = doc_labels
    out = {}
    for layer, groups in ld4.items():
        l_out = {}
        for group, modules in groups.items():
            g_out = {}
            for proj, fac in modules.items():
                a_live = fac["A"]                 # (4, d_in, r), requires_grad=True
                b_live = fac["B"] * float(scale)  # (4, r, d_out), requires_grad=True
                a_det = a_live.detach()
                b_det = b_live.detach()
                a_slots = []
                b_slots = []
                for i in range(4):
                    a_parts = [a_live[i]] + [a_det[j] for j in subset_peers[i]]
                    b_parts = [b_live[i]] + [b_det[j] for j in subset_peers[i]]
                    a_slots.append(torch.cat(a_parts, dim=-1))  # (d_in, K*r)
                    b_slots.append(torch.cat(b_parts, dim=-2))  # (K*r, d_out)
                a_4 = torch.stack(a_slots, dim=0).index_select(0, idx).contiguous()
                b_4 = torch.stack(b_slots, dim=0).index_select(0, idx).contiguous()
                g_out[proj] = {"A": a_4, "B": b_4, "C": None}
            l_out[group] = g_out
        out[layer] = l_out
    return out


def sample_subset_peers(rng: random.Random, k_probs: Tuple[float, float, float]) -> Tuple[int, List[List[int]]]:
    """Sample subset size K in {2, 3, 4} according to `(p2, p3, p4)` and peer lists for each skill."""
    p2, p3, p4 = k_probs
    u = rng.random()
    if u < p2:
        k = 2
    elif u < p2 + p3:
        k = 3
    else:
        k = 4
    peers_all: List[List[int]] = []
    for i in range(4):
        others = [j for j in range(4) if j != i]
        if k == 4:
            peers_all.append(others)
        else:
            peers_all.append(rng.sample(others, k - 1))
    return k, peers_all


def build_balanced_deranged_ood_labels(doc_labels: torch.Tensor, step_idx: int) -> torch.Tensor:
    """Construct exact-balanced deranged OOD skill labels `ood != doc` for a balanced batch.

    For a balanced batch with `m` examples per skill (e.g. `m=2` for `bs=8`), the `c`-th occurrence
    (`c = 0..m-1`) of skill `i` is assigned OOD skill `(i + 1 + ((step_idx + c) % 3)) % 4`.
    Properties:
      1. Strictly deranged: `ood[b] != doc[b]` for every `b`.
      2. Exact balance: for any fixed `c`, `i -> (i + offset_c) % 4` is a bijection on `{0,1,2,3}`,
         so `ood_labels` has the EXACT same per-skill counts `[m, m, m, m]` as `doc_labels` in EVERY batch!
      3. Uniform pair coverage: across every 3 consecutive steps, every directed pair `(i, j)` (`i != j`)
         occurs exactly `m` times.
    """
    labels_cpu = doc_labels.detach().cpu().tolist()
    occ = [0, 0, 0, 0]
    ood = []
    for sk in labels_cpu:
        c = occ[sk]
        occ[sk] += 1
        offset = 1 + ((step_idx + c) % 3)
        ood.append((sk + offset) % 4)
    return torch.tensor(ood, dtype=torch.long, device=doc_labels.device)


def compute_op_frob_norm_loss(loradict: dict, target_frob: float = 0.0) -> tuple[torch.Tensor, List[float]]:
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
                    a = fac["A"].float()
                    b = fac["B"].float()
                    ga = torch.bmm(a.transpose(1, 2), a)
                    gb = torch.bmm(b, b.transpose(1, 2))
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
    def __init__(self, tok_root: Path, split: str):
        self.items: List[Dict[str, Any]] = []
        for doc_id, sk in enumerate(SKILLS):
            p = tok_root / sk / f"{split}.jsonl"
            assert p.is_file(), f"Missing tokenized split: {p}"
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
    def __init__(self, labels: Sequence[int], batch_size: int = 8, seed: int = 42):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.groups: Dict[int, List[int]] = {}
        for idx, lab in enumerate(labels):
            self.groups.setdefault(int(lab), []).append(idx)
        self.keys = sorted(self.groups.keys())
        self.k = len(self.keys)
        assert self.batch_size % self.k == 0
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
    balance_mode: str = "global_skill_equal",
    skill_weights: Optional[Sequence[float]] = None,
    skill_mean_tokens: Optional[Sequence[float]] = None,
    chunk_tokens: int = 512,
):
    shift_h = last_hidden[:, :-1, :]
    shift_y = labels[:, 1:]
    bsz, seq_m1 = shift_y.shape
    valid = shift_y != -100
    n_per_seq = valid.sum(dim=1)
    tot_tok = int(n_per_seq.sum().item())
    if tot_tok == 0:
        return last_hidden.sum() * 0.0, 0

    sw = [1.0, 1.0, 1.0, 1.0] if skill_weights is None else [float(x) for x in skill_weights]
    seq_w = torch.zeros(bsz, dtype=torch.float32, device=last_hidden.device)
    if balance_mode == "global_skill_equal":
        assert skill_mean_tokens is not None and len(skill_mean_tokens) == len(sw)
        w_sum = max(sum(sw), 1e-12)
        per_skill_cnt = max(1.0, float(bsz) / float(len(sw)))
        for i in range(bsz):
            ni = int(n_per_seq[i].item())
            if ni > 0:
                sk = int(doc_labels[i].item())
                seq_w[i] = (sw[sk] / w_sum) / (per_skill_cnt * max(float(skill_mean_tokens[sk]), 1e-6))
        tok_weights = seq_w[:, None].expand(bsz, seq_m1)[valid]
    elif balance_mode == "token":
        for i in range(bsz):
            if n_per_seq[i] > 0:
                seq_w[i] = sw[int(doc_labels[i].item())]
        tok_weights = seq_w[:, None].expand(bsz, seq_m1)[valid]
        tok_weights = tok_weights / tok_weights.sum().clamp_min(1e-12)
    else:
        raise ValueError(f"Unsupported balance_mode: {balance_mode}")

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


def compute_r1b_ood_silence_loss(
    lm_head: nn.Module,
    ood_hidden: torch.Tensor,
    base_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Per-sequence-equal R1-B Out-of-Domain Silence loss (KL on assistant + rel-L2 on ALL non-pad tokens).

    Because `BalancedFourSkillBatchSampler` + `build_balanced_deranged_ood_labels` guarantees exact
    equal counts per OOD skill in every batch, per-sequence equal averaging gives exact 25/25/25/25
    OOD silence pressure across all 4 adapters (never letting 200-token IFEval drown out 8-token SQuAD!).
    """
    bsz = int(ood_hidden.shape[0])
    base_det = base_hidden.detach()

    # 1. Relative hidden-state L2 on ALL non-pad tokens (prompt KV/DeltaNet state + assistant response)
    with torch.autocast(device_type=ood_hidden.device.type, enabled=False):
        h_o = ood_hidden.float()
        h_b = base_det.float()
        diff_sq = (h_o - h_b).pow(2).sum(dim=-1)          # (B, L)
        base_sq = h_b.pow(2).sum(dim=-1).clamp_min(1e-6)  # (B, L)
        rel_err = diff_sq / base_sq                       # (B, L)
        mask_f = attention_mask.float()                   # (B, L)
        seq_denom = mask_f.sum(dim=1).clamp_min(1.0)      # (B,)
        hid_per_seq = (rel_err * mask_f).sum(dim=1) / seq_denom
        hid_loss = hid_per_seq.mean()

    # 2. Forward KL(p_base || p_ood) on assistant tokens, weighted 1 / (n_active_seqs * n_tok_i) per sequence
    shift_ho = ood_hidden[:, :-1, :]
    shift_hb = base_det[:, :-1, :]
    shift_y = labels[:, 1:]
    valid = shift_y != -100
    n_per_seq = valid.sum(dim=1)
    active_seqs = int((n_per_seq > 0).sum().item())
    tot_tok = int(n_per_seq.sum().item())
    if tot_tok == 0 or active_seqs == 0:
        return ood_hidden.sum() * 0.0, hid_loss, 0

    seq_w = torch.zeros(bsz, dtype=torch.float32, device=ood_hidden.device)
    for i in range(bsz):
        ni = int(n_per_seq[i].item())
        if ni > 0:
            seq_w[i] = 1.0 / (float(active_seqs) * float(ni))
    tok_w = seq_w[:, None].expand(bsz, shift_y.shape[1])[valid]

    vo = shift_ho[valid]
    vb = shift_hb[valid]
    use_ckpt = bool(vo.requires_grad)

    def _chunk_weighted_kl(ho_p: torch.Tensor, hb_p: torch.Tensor, w_p: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            log_pb = F.log_softmax(lm_head(hb_p).float(), dim=-1)
            pb = log_pb.exp()
        log_po = F.log_softmax(lm_head(ho_p).float(), dim=-1)
        per_tok_kl = (pb * (log_pb - log_po)).sum(dim=-1)
        return (per_tok_kl * w_p).sum()

    kl_sum = None
    for s in range(0, tot_tok, chunk_tokens):
        ch_o = vo[s : s + chunk_tokens]
        ch_b = vb[s : s + chunk_tokens]
        ch_w = tok_w[s : s + chunk_tokens]
        if use_ckpt:
            ch_k = torch.utils.checkpoint.checkpoint(_chunk_weighted_kl, ch_o, ch_b, ch_w, use_reentrant=False)
        else:
            ch_k = _chunk_weighted_kl(ch_o, ch_b, ch_w)
        kl_sum = ch_k if kl_sum is None else (kl_sum + ch_k)
    return kl_sum, hid_loss, tot_tok


@torch.no_grad()
def evaluate_val_per_skill(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    loader: DataLoader,
    doc_mem_cache: torch.Tensor,
    p_map: Optional[Dict[tuple, torch.Tensor]],
    device: torch.device,
    mode: str = "single",
    merge_rank: int = 32,
    merge_scale: float = 1.0,
) -> Dict[str, Any]:
    was_train = network.training
    network.eval()
    backbone.eval()
    ld_m1 = None
    if mode == "sum4":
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
def evaluate_val_ood_silence(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    loader: DataLoader,
    doc_mem_cache: torch.Tensor,
    p_map: Optional[Dict[tuple, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate R1-B OOD silence (KL + relative hidden L2) on val set with fixed offset +1/+2/+3 cycling."""
    was_train = network.training
    network.eval()
    backbone.eval()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        plain4 = network.metanetwork(doc_mem_cache)

    kl_vals, hid_vals = [], []
    for b_idx, batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        ood_lbl = (batch["doc_label"] + 1 + (b_idx % 3)) % 4
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            base_out = backbone.model.language_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                ignore_mem_token=True,
                use_gradient_checkpoint=False,
                use_cache=False,
            )
            p_ood = plain4.index_select(0, ood_lbl)
            ld_ood = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_ood)
            ld_ood = apply_in_loop_p(ld_ood, p_map)
            ood_out = backbone.model.language_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                loradict=ld_ood,
                ignore_mem_token=True,
                use_gradient_checkpoint=False,
                use_cache=False,
            )
            kl_l, hid_l, n_tok = compute_r1b_ood_silence_loss(
                backbone.lm_head,
                ood_out.last_hidden_state,
                base_out.last_hidden_state,
                batch["attention_mask"],
                batch["labels"],
            )
        if n_tok > 0:
            kl_vals.append(float(kl_l.item()))
            hid_vals.append(float(hid_l.item()))

    if was_train:
        network.train()
    return {
        "ood_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "ood_rel_hid_l2": round(sum(hid_vals) / max(1, len(hid_vals)), 6),
    }


def concat_peft_singles(
    peft_singles: List[Dict[str, torch.Tensor]],
    indices: Sequence[int],
    scale: float,
) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    keys_a = sorted(k for k in peft_singles[0] if k.endswith(".lora_A.weight"))
    for ka in keys_a:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        sd[ka] = torch.cat([peft_singles[i][ka].float() for i in indices], dim=0)
        sd[kb] = torch.cat([float(scale) * peft_singles[i][kb].float() for i in indices], dim=1)
    return sd


@torch.no_grad()
def export_arm_adapters(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    doc_mem_cache: torch.Tensor,
    concat_mem: torch.Tensor,
    p_map: Optional[Dict[tuple, torch.Tensor]],
    out_adapters: Path,
    export_tag: str,
    export_loo: bool = True,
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

    # Text concat (r=8)
    save_peft_dir(out_adapters / f"{export_tag}_text_concat", peft_tensors(ld_cat), rank=8, meta={"arm": export_tag, "type": "text_concat"})

    # 1.0x Exact Sum (r=32) & 1.0x SVD Sum (r=8)
    sd_sum32 = concat_peft_singles(peft_singles, [0, 1, 2, 3], scale=1.0)
    save_peft_dir(out_adapters / f"{export_tag}_sum_r32", sd_sum32, rank=32, meta={"arm": export_tag, "type": "sum_r32", "scale": 1.0})

    ld_sum8 = merge_loradict_scaled_opsum_svd(ld4, rank=8, scale=1.0)
    save_peft_dir(out_adapters / f"{export_tag}_sum_r8", peft_tensors(ld_sum8), rank=8, meta={"arm": export_tag, "type": "sum_r8", "scale": 1.0})

    # 0.25x Exact Avg (r=32) for direct apples-to-apples comparison vs legacy opsum_r32
    sd_avg32 = concat_peft_singles(peft_singles, [0, 1, 2, 3], scale=0.25)
    save_peft_dir(out_adapters / f"{export_tag}_avg_r32", sd_avg32, rank=32, meta={"arm": export_tag, "type": "avg_r32", "scale": 0.25})

    # MC-KnOTS 0.35 (r=8) & AG-IsoCTS (r=8)
    sd_mck = merge_adapters(peft_singles, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8)
    save_peft_dir(out_adapters / f"{export_tag}_mcknots035", sd_mck, rank=8, meta={"arm": export_tag, "type": "mc_knots_035"})
    sd_ag = merge_adapters(peft_singles, method="ag_iso_cts", alpha=1.0, target_rank=8)
    save_peft_dir(out_adapters / f"{export_tag}_ag_iso_cts", sd_ag, rank=8, meta={"arm": export_tag, "type": "ag_iso_cts"})

    # Leave-One-Out 3-skill 1.0x exact sums (r=24) for direct M_i modularity audit
    if export_loo:
        loo_specs = [
            ("QST", [0, 1, 2]),
            ("QSI", [0, 1, 3]),
            ("QTI", [0, 2, 3]),
            ("STI", [1, 2, 3]),
        ]
        for code, idxs in loo_specs:
            sd_loo = concat_peft_singles(peft_singles, idxs, scale=1.0)
            save_peft_dir(
                out_adapters / f"{export_tag}_sum_{code}",
                sd_loo,
                rank=24,
                meta={"arm": export_tag, "type": f"loo_sum_{code}", "scale": 1.0, "skills": [SKILLS[i] for i in idxs]},
            )

    cos_info = pairwise_adapter_cosine(peft_singles, skill_names=SKILLS)
    cos_info["operator_space"] = operator_space_diagnostics(peft_singles, trunc_rank=8)
    cos_info["per_skill_frob_norm"] = {SKILLS[i]: per_skill_frob[i] for i in range(4)}
    return cos_info


def run_gradient_and_memory_unit_tests(
    network: Metanetwork,
    backbone: LoraQwen35ForConditionalGeneration,
    doc_mem_cache: torch.Tensor,
    p_map: Optional[Dict[tuple, torch.Tensor]],
    train_loader: DataLoader,
    skill_mean_tokens: List[float],
    args: argparse.Namespace,
    device: torch.device,
    log_file: Path,
) -> dict:
    """Strict pre-flight unit tests verifying zero gradient leak, exact sum math, and peak VRAM."""
    log_line("[UNIT_TEST] Starting 5 pre-flight verification tests...", log_file)
    network.train()
    backbone.train()
    batch = next(iter(train_loader))
    batch = {k: v.to(device) for k, v in batch.items()}
    bsz = int(batch["input_ids"].shape[0])

    # Test 5 (first, CPU-fast): Balanced derangement over 12 steps
    pair_counts = {(i, j): 0 for i in range(4) for j in range(4) if i != j}
    for s_idx in range(12):
        ood = build_balanced_deranged_ood_labels(batch["doc_label"], s_idx)
        assert bool((ood != batch["doc_label"]).all()), "Derangement violated!"
        cnts = [int((ood == k).sum().item()) for k in range(4)]
        assert cnts == [bsz // 4] * 4, f"OOD balance violated: {cnts}"
        for d_i, o_j in zip(batch["doc_label"].tolist(), ood.tolist()):
            pair_counts[(d_i, o_j)] += 1
    assert len(set(pair_counts.values())) == 1, f"Non-uniform OOD pair coverage: {pair_counts}"
    log_line(f"[UNIT_TEST 1/5 PASS] Derangement exact-balanced & uniform (each pair={next(iter(pair_counts.values()))}x in 12 steps)", log_file)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        plain_init = network.metanetwork(doc_mem_cache).float()

    # Test 2: Algebraic equivalence of K=4 exact-concat sum vs explicit sum of 4 single-adapter outputs
    with torch.no_grad():
        ld4_test = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_init)
        ld4_test = apply_in_loop_p(ld4_test, p_map)
        peers_k4 = [[j for j in range(4) if j != i] for i in range(4)]
        ld_sg_k4 = build_stopgrad_subset_sum_loradict(ld4_test, torch.tensor([0], device=device), peers_k4, scale=1.0)
        # Check on layer 0 mlp down_proj
        fac4 = ld4_test[0]["mlp"]["down_proj"]
        fac_sg = ld_sg_k4[0]["mlp"]["down_proj"]
        x_probe = torch.randn(1, 5, fac4["A"].shape[1], device=device, dtype=torch.float32)
        y_sum = sum((x_probe @ fac4["A"][i].float()) @ fac4["B"][i].float() for i in range(4))
        y_cat = (x_probe @ fac_sg["A"][0].float()) @ fac_sg["B"][0].float()
        max_alg_err = float((y_sum - y_cat).abs().max().item())
        assert max_alg_err < 1e-4, f"Algebraic sum mismatch: {max_alg_err}"
    log_line(f"[UNIT_TEST 2/5 PASS] K=4 exact-concat algebraic max_abs_err={max_alg_err:.2e}", log_file)

    # Test 3: Pure R2-SG-Sum zero cross-skill gradient leak (check skill 0 and skill 1 separately)
    r2_leak_results = {}
    for target_sk in (0, 1):
        rows = [idx for idx, d in enumerate(batch["doc_label"].tolist()) if d == target_sk]
        row_t = torch.tensor(rows, dtype=torch.long, device=device)
        pl = plain_init.clone().detach().requires_grad_(True)
        ld4 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl)
        ld4 = apply_in_loop_p(ld4, p_map)
        ld_sg = build_stopgrad_subset_sum_loradict(ld4, batch["doc_label"].index_select(0, row_t), peers_k4, scale=1.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lm = backbone.model.language_model(
                input_ids=batch["input_ids"].index_select(0, row_t),
                attention_mask=batch["attention_mask"].index_select(0, row_t),
                loradict=ld_sg,
                ignore_mem_token=True,
                use_gradient_checkpoint=True,
                use_cache=False,
            )
            ce, _ = balanced_masked_lm_ce_loss(
                backbone.lm_head,
                lm.last_hidden_state,
                batch["labels"].index_select(0, row_t),
                batch["doc_label"].index_select(0, row_t),
                balance_mode="global_skill_equal",
                skill_mean_tokens=skill_mean_tokens,
            )
        ce.backward()
        gnorms = [float(pl.grad[k].norm().item()) for k in range(4)]
        other_max = max(float(pl.grad[k].abs().max().item()) for k in range(4) if k != target_sk)
        assert gnorms[target_sk] > 0.0, f"Target skill {target_sk} grad is zero!"
        assert other_max == 0.0, f"R2-SG-Sum LEAKED gradient to other skills: max={other_max}"
        r2_leak_results[SKILLS[target_sk]] = {"target_norm": round(gnorms[target_sk], 6), "other_max_abs": other_max}
        del pl, ld4, ld_sg, lm, ce
    log_line(f"[UNIT_TEST 3/5 PASS] Pure R2-SG-Sum zero cross-skill leak: {r2_leak_results}", log_file)

    # Test 4: Pure R1-B zero in-domain gradient leak (skill-0 inputs with OOD skill 1)
    rows0 = [idx for idx, d in enumerate(batch["doc_label"].tolist()) if d == 0]
    row0_t = torch.tensor(rows0, dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        bh0 = backbone.model.language_model(
            input_ids=batch["input_ids"].index_select(0, row0_t),
            attention_mask=batch["attention_mask"].index_select(0, row0_t),
            ignore_mem_token=True,
            use_gradient_checkpoint=False,
            use_cache=False,
        ).last_hidden_state.detach()
    pl = plain_init.clone().detach().requires_grad_(True)
    ood_idx = torch.full((len(rows0),), 1, dtype=torch.long, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        ld_ood = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl.index_select(0, ood_idx))
        ld_ood = apply_in_loop_p(ld_ood, p_map)
        lm_ood = backbone.model.language_model(
            input_ids=batch["input_ids"].index_select(0, row0_t),
            attention_mask=batch["attention_mask"].index_select(0, row0_t),
            loradict=ld_ood,
            ignore_mem_token=True,
            use_gradient_checkpoint=True,
            use_cache=False,
        )
        kl_0, hid_0, _ = compute_r1b_ood_silence_loss(
            backbone.lm_head,
            lm_ood.last_hidden_state,
            bh0,
            batch["attention_mask"].index_select(0, row0_t),
            batch["labels"].index_select(0, row0_t),
        )
    (kl_0 + hid_0).backward()
    gnorms_r1b = [float(pl.grad[k].norm().item()) for k in range(4)]
    other_r1b_max = max(float(pl.grad[k].abs().max().item()) for k in (0, 2, 3))
    assert gnorms_r1b[1] > 0.0, "R1-B OOD target grad is zero!"
    assert other_r1b_max == 0.0, f"R1-B LEAKED gradient to non-OOD skills: max={other_r1b_max}"
    log_line(f"[UNIT_TEST 4/5 PASS] Pure R1-B zero in-domain leak: ood1_norm={gnorms_r1b[1]:.6f}, other_max_abs={other_r1b_max}", log_file)
    del pl, ld_ood, lm_ood, bh0, kl_0, hid_0

    # Test 5: Full worst-case K=4 micro-batch loss/grad-norm calibration & peak VRAM check
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_step = time.time()
    doc_ids_all = torch.arange(4, dtype=torch.long, device=device)

    def measure_term(fn) -> Tuple[float, float]:
        pl_t = plain_init.clone().detach().requires_grad_(True)
        val = fn(pl_t)
        val.backward()
        gn = float(pl_t.grad.norm().item())
        return float(val.detach().item()), gn

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        base_h_full = backbone.model.language_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            ignore_mem_token=True,
            use_gradient_checkpoint=False,
            use_cache=False,
        ).last_hidden_state.detach()

    # Measure each raw (unweighted) loss value & gradient norm on plain_leaf
    def _term_decor(pl_t):
        with torch.autocast(device_type="cuda", enabled=False):
            ld = apply_in_loop_p(backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl_t), p_map)
            dl, _ = export_op_frob_decor_loss(ld, doc_ids_all, margin=args.decor_margin, chordal=True)
            return dl

    def _term_norm(pl_t):
        with torch.autocast(device_type="cuda", enabled=False):
            ld = apply_in_loop_p(backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl_t), p_map)
            nl, _ = compute_op_frob_norm_loss(ld, target_frob=args.op_norm_target)
            return nl

    def _term_single(pl_t):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ld = apply_in_loop_p(backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl_t.index_select(0, batch["doc_label"])), p_map)
            lm = backbone.model.language_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], loradict=ld,
                ignore_mem_token=True, use_gradient_checkpoint=True, use_cache=False,
            )
            ce, _ = balanced_masked_lm_ce_loss(
                backbone.lm_head, lm.last_hidden_state, batch["labels"], batch["doc_label"],
                balance_mode="global_skill_equal", skill_mean_tokens=skill_mean_tokens,
            )
            return ce

    ood_lbl = build_balanced_deranged_ood_labels(batch["doc_label"], 0)

    def _term_r1b_kl(pl_t):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ld = apply_in_loop_p(backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl_t.index_select(0, ood_lbl)), p_map)
            lm = backbone.model.language_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], loradict=ld,
                ignore_mem_token=True, use_gradient_checkpoint=True, use_cache=False,
            )
            kl, _, _ = compute_r1b_ood_silence_loss(backbone.lm_head, lm.last_hidden_state, base_h_full, batch["attention_mask"], batch["labels"])
            return kl

    def _term_r1b_hid(pl_t):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ld = apply_in_loop_p(backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl_t.index_select(0, ood_lbl)), p_map)
            lm = backbone.model.language_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], loradict=ld,
                ignore_mem_token=True, use_gradient_checkpoint=True, use_cache=False,
            )
            _, hid, _ = compute_r1b_ood_silence_loss(backbone.lm_head, lm.last_hidden_state, base_h_full, batch["attention_mask"], batch["labels"])
            return hid

    def _term_r2_sg_sum(pl_t):
        with torch.autocast(device_type="cuda", enabled=False):
            ld4 = apply_in_loop_p(backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=pl_t), p_map)
            ld_sg = build_stopgrad_subset_sum_loradict(ld4, batch["doc_label"], peers_k4, scale=args.merge_scale)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lm = backbone.model.language_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], loradict=ld_sg,
                ignore_mem_token=True, use_gradient_checkpoint=True, use_cache=False,
            )
            ce, _ = balanced_masked_lm_ce_loss(
                backbone.lm_head, lm.last_hidden_state, batch["labels"], batch["doc_label"],
                balance_mode="global_skill_equal", skill_mean_tokens=skill_mean_tokens,
            )
            return ce

    calib = {}
    for name, fn in [
        ("decor", _term_decor),
        ("op_norm", _term_norm),
        ("single_ce", _term_single),
        ("r1b_kl", _term_r1b_kl),
        ("r1b_hid", _term_r1b_hid),
        ("r2_sg_sum_k4_ce", _term_r2_sg_sum),
    ]:
        val, gn = measure_term(fn)
        calib[name] = {"raw_loss": round(val, 6), "plain_grad_norm": round(gn, 6)}
    del base_h_full
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    res = {
        "all_passed": True,
        "batch_seq_len": int(batch["input_ids"].shape[1]),
        "max_alg_err": max_alg_err,
        "r2_zero_leak": r2_leak_results,
        "r1b_zero_leak": {"ood1_norm": round(gnorms_r1b[1], 6), "other_max_abs": other_r1b_max},
        "step0_calibration": calib,
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_res_gb, 3),
        "elapsed_s": round(time.time() - t_step, 2),
    }
    log_line(f"[UNIT_TEST 5/5 PASS] Calibration & VRAM: {json.dumps(res, indent=2)}", log_file)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-tag", required=True)
    ap.add_argument("--tok-root", type=Path, default=Path("/data/liuchenyu/SkillMerge/work/route3_4skill/tokenized_v2_clean_if/qwen35_4b"))
    ap.add_argument("--w-single", type=float, default=0.5)
    ap.add_argument("--w-r2-sg-sum", type=float, default=0.5)
    ap.add_argument("--r2-warmup-steps", type=int, default=100, help="Linear warmup steps for R2-SG-Sum weight")
    ap.add_argument("--r2-k-probs", default="0.25,0.25,0.50", help="Probs for K=2,3,4 in R2-SG-Sum")
    ap.add_argument("--merge-scale", type=float, default=1.0)
    ap.add_argument("--w-r1b-kl", type=float, default=0.5)
    ap.add_argument("--w-r1b-hid", type=float, default=1.0)
    ap.add_argument("--decor-mode", choices=["flat", "op_frob"], default="op_frob")
    ap.add_argument("--decor-weight", type=float, default=1.5)
    ap.add_argument("--decor-margin", type=float, default=0.05)
    ap.add_argument("--op-norm-weight", type=float, default=0.05)
    ap.add_argument("--op-norm-target", type=float, default=12.0)
    ap.add_argument("--in-loop-p", action="store_true")
    ap.add_argument("--skill-ce-weights", default="1.0,1.0,1.0,1.0")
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
    ap.add_argument("--run-grad-unit-tests", action="store_true", help="Run 5 unit tests + calibration and exit")
    ap.add_argument("--pushplus", action="store_true")
    args = ap.parse_args()

    skill_weights = [float(x) for x in args.skill_ce_weights.split(",")]
    assert len(skill_weights) == 4
    k_probs_list = [float(x) for x in args.r2_k_probs.split(",")]
    assert len(k_probs_list) == 3 and abs(sum(k_probs_list) - 1.0) < 1e-6
    k_probs = (k_probs_list[0], k_probs_list[1], k_probs_list[2])

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / f"train_{args.arm_tag}.log"

    src_ckpt = Path("/data/liuchenyu/models/ParametricSkills-Qwen3.5-4B")
    base_model = "/data/liuchenyu/models/Qwen3.5-4B"
    skill_dir = Path("/data/liuchenyu/SkillMerge/configs/copilot4_skills")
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

    train_ds = PreTokenizedFourSkillDataset(args.tok_root, "train")
    val_ds = PreTokenizedFourSkillDataset(args.tok_root, "validation")
    im_start_id = tokenizer.encode("<|im_start|>", add_special_tokens=False)[0]
    assert train_ds.items[0]["input_ids"][0] == im_start_id

    # Compute exact dataset-level mean supervised token count per skill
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
    sampler = BalancedFourSkillBatchSampler([x["doc_label"] for x in train_ds.items], batch_size=args.bs, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collator, num_workers=0)

    if args.run_grad_unit_tests:
        res = run_gradient_and_memory_unit_tests(
            network, backbone, doc_mem_cache, p_map, train_loader, skill_mean_tokens, args, device, log_file
        )
        write_json_atomic(args.out_dir / f"unit_test_{args.arm_tag}.json", res)
        return

    # Initial step-0 validation
    val_base = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="base")
    val0_s = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
    val0_sum4 = evaluate_val_per_skill(
        network, backbone, val_loader, doc_mem_cache, p_map, device,
        mode="sum4", merge_rank=32, merge_scale=args.merge_scale,
    )
    val0_ood = evaluate_val_ood_silence(network, backbone, val_loader, doc_mem_cache, p_map, device)
    log_line(f"[eval@0] base={val_base}", log_file)
    log_line(f"[eval@0] single={val0_s}", log_file)
    log_line(f"[eval@0] sum4_r32={val0_sum4}", log_file)
    log_line(f"[eval@0] ood_silence={val0_ood}", log_file)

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
    val_history: List[dict] = []
    doc_ids_all = torch.arange(len(SKILLS), dtype=torch.long, device=device)
    subset_rng = random.Random(args.seed + 7777)

    use_r1b = (args.w_r1b_kl > 0.0) or (args.w_r1b_hid > 0.0)
    use_r2 = args.w_r2_sg_sum > 0.0
    total_ce_w = float(args.w_single) + float(args.w_r2_sg_sum)

    t0 = time.time()
    step, opt_step = 0, 0
    ce_s_acc, ce_r2_acc, r1b_kl_acc, r1b_hid_acc, dec_acc, norm_acc = [], [], [], [], [], []
    k_hist = {2: 0, 3: 0, 4: 0}
    last_frob = [0.0, 0.0, 0.0, 0.0]
    network.train()
    backbone.train()

    for epoch in range(1, args.epochs + 1):
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            if use_r2:
                ramp = min(1.0, float(opt_step) / float(max(1, args.r2_warmup_steps))) if args.r2_warmup_steps > 0 else 1.0
                w_r2_eff = float(args.w_r2_sg_sum) * ramp
                w_single_eff = max(0.0, total_ce_w - w_r2_eff)
            else:
                w_r2_eff = 0.0
                w_single_eff = float(args.w_single)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                plain_cache_det = network.metanetwork(doc_mem_cache)
            plain_leaf = plain_cache_det.float().requires_grad_(True)
            plain_dtype = plain_cache_det.dtype
            del plain_cache_det

            # 1. Operator decorrelation + Frobenius norm regularization
            with torch.autocast(device_type="cuda", enabled=False):
                ld4_dec = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                ld4_dec = apply_in_loop_p(ld4_dec, p_map)
                reg_total = None
                if args.decor_weight > 0:
                    if args.decor_mode == "op_frob":
                        dec_loss, _ = export_op_frob_decor_loss(ld4_dec, doc_ids_all, margin=args.decor_margin, chordal=True)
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

            # 2. Single-skill balanced CE (K=1)
            if w_single_eff > 0.0:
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
                        balance_mode="global_skill_equal", skill_weights=skill_weights,
                        skill_mean_tokens=skill_mean_tokens,
                    )
                if ntok_s > 0 and torch.isfinite(ce_s):
                    ((w_single_eff * ce_s) / max(1, args.accum)).backward()
                    ce_s_acc.append(float(ce_s.detach().item()))
                del p_sub, ld_s, lm_s, ce_s

            # 3. R1-B Out-of-Domain Silence Constraint (KL on assistant + rel-L2 on ALL non-pad tokens)
            if use_r1b:
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    base_h = backbone.model.language_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        ignore_mem_token=True,
                        use_gradient_checkpoint=False,
                        use_cache=False,
                    ).last_hidden_state.detach()
                ood_lbl = build_balanced_deranged_ood_labels(batch["doc_label"], step)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    p_ood = plain_leaf.index_select(0, ood_lbl)
                    ld_ood = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=p_ood)
                    ld_ood = apply_in_loop_p(ld_ood, p_map)
                    lm_ood = backbone.model.language_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        loradict=ld_ood,
                        ignore_mem_token=True,
                        use_gradient_checkpoint=True,
                        use_cache=False,
                    )
                    r1b_kl, r1b_hid, ntok_r1b = compute_r1b_ood_silence_loss(
                        backbone.lm_head,
                        lm_ood.last_hidden_state,
                        base_h,
                        batch["attention_mask"],
                        batch["labels"],
                    )
                    r1b_obj = None
                    if args.w_r1b_kl > 0.0 and ntok_r1b > 0 and torch.isfinite(r1b_kl):
                        r1b_kl_acc.append(float(r1b_kl.detach().item()))
                        r1b_obj = args.w_r1b_kl * r1b_kl
                    if args.w_r1b_hid > 0.0 and torch.isfinite(r1b_hid):
                        r1b_hid_acc.append(float(r1b_hid.detach().item()))
                        term_h = args.w_r1b_hid * r1b_hid
                        r1b_obj = term_h if r1b_obj is None else (r1b_obj + term_h)
                if r1b_obj is not None:
                    (r1b_obj / max(1, args.accum)).backward()
                del base_h, p_ood, ld_ood, lm_ood, r1b_kl, r1b_hid, r1b_obj

            # 4. R2 Stop-Grad Random-Subset 1.0x Sum Merge-Aware CE (zero cross-skill gradient leak!)
            if w_r2_eff > 0.0:
                k_sub, peers = sample_subset_peers(subset_rng, k_probs)
                k_hist[k_sub] += 1
                with torch.autocast(device_type="cuda", enabled=False):
                    ld4_r2 = backbone.generate_lora_dict(network.lora_r, scale=network.scale, plain_tensor=plain_leaf)
                    ld4_r2 = apply_in_loop_p(ld4_r2, p_map)
                    ld_sg = build_stopgrad_subset_sum_loradict(ld4_r2, batch["doc_label"], peers, scale=args.merge_scale)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lm_r2 = backbone.model.language_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        loradict=ld_sg,
                        ignore_mem_token=True,
                        use_gradient_checkpoint=True,
                        use_cache=False,
                    )
                    ce_r2, ntok_r2 = balanced_masked_lm_ce_loss(
                        backbone.lm_head, lm_r2.last_hidden_state, batch["labels"], batch["doc_label"],
                        balance_mode="global_skill_equal", skill_weights=skill_weights,
                        skill_mean_tokens=skill_mean_tokens,
                    )
                if ntok_r2 > 0 and torch.isfinite(ce_r2):
                    ((w_r2_eff * ce_r2) / max(1, args.accum)).backward()
                    ce_r2_acc.append(float(ce_r2.detach().item()))
                del ld4_r2, ld_sg, lm_r2, ce_r2

            # 5. Backprop accumulated leaf grad into metanetwork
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
                        "ce_s": round(sum(ce_s_acc) / max(1, len(ce_s_acc)), 4) if ce_s_acc else 0.0,
                        "ce_r2": round(sum(ce_r2_acc) / max(1, len(ce_r2_acc)), 4) if ce_r2_acc else 0.0,
                        "r1b_kl": round(sum(r1b_kl_acc) / max(1, len(r1b_kl_acc)), 4) if r1b_kl_acc else 0.0,
                        "r1b_hid": round(sum(r1b_hid_acc) / max(1, len(r1b_hid_acc)), 5) if r1b_hid_acc else 0.0,
                        "dec": round(sum(dec_acc) / max(1, len(dec_acc)), 4) if dec_acc else 0.0,
                        "norm": round(sum(norm_acc) / max(1, len(norm_acc)), 4) if norm_acc else 0.0,
                        "frob": last_frob,
                        "lr": round(scheduler.get_last_lr()[0], 7),
                        "sec": round(time.time() - t0, 1),
                    }
                    log_line(f"[train] {json.dumps(rec)}", log_file)
                    ce_s_acc.clear(); ce_r2_acc.clear(); r1b_kl_acc.clear(); r1b_hid_acc.clear(); dec_acc.clear(); norm_acc.clear()

                if args.eval_every > 0 and opt_step % args.eval_every == 0:
                    vs = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
                    vm = evaluate_val_per_skill(
                        network, backbone, val_loader, doc_mem_cache, p_map, device,
                        mode="sum4", merge_rank=32, merge_scale=args.merge_scale,
                    )
                    vo = evaluate_val_ood_silence(network, backbone, val_loader, doc_mem_cache, p_map, device)
                    log_line(
                        f"[eval@{opt_step}] single_eq={vs['skill_eq_loss']} sum4_eq={vm['skill_eq_loss']} "
                        f"ood_kl={vo['ood_kl']} ood_hid={vo['ood_rel_hid_l2']} per_sk_sum4={vm['per_skill']}",
                        log_file,
                    )
                    val_history.append({"opt_step": opt_step, "epoch": epoch, "single": vs, "sum4_r32": vm, "ood": vo})
                    cur_m = vm["skill_eq_loss"]
                    if cur_m < best_loss:
                        best_loss = cur_m
                        best_step = opt_step
                        best_state = copy.deepcopy({k: v.detach().cpu() for k, v in network.metanetwork.state_dict().items()})

        # End-of-epoch eval
        vs_ep = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
        vm_ep = evaluate_val_per_skill(
            network, backbone, val_loader, doc_mem_cache, p_map, device,
            mode="sum4", merge_rank=32, merge_scale=args.merge_scale,
        )
        vo_ep = evaluate_val_ood_silence(network, backbone, val_loader, doc_mem_cache, p_map, device)
        log_line(
            f"[eval@ep{epoch}_step{opt_step}] single_eq={vs_ep['skill_eq_loss']} sum4_eq={vm_ep['skill_eq_loss']} "
            f"ood_kl={vo_ep['ood_kl']} ood_hid={vo_ep['ood_rel_hid_l2']} per_sk_sum4={vm_ep['per_skill']}",
            log_file,
        )
        val_history.append({"opt_step": opt_step, "epoch": epoch, "single": vs_ep, "sum4_r32": vm_ep, "ood": vo_ep})
        cur_m = vm_ep["skill_eq_loss"]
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
                args.adapters_out, ep_tag, export_loo=False,
            )
            epoch_exports[ep_tag] = {"opt_step": opt_step, "val_sum4_r32": vm_ep, "val_single": vs_ep, "val_ood": vo_ep, "geom": ep_cos}
            log_line(
                f"[export@{ep_tag}] frob={ep_cos['per_skill_frob_norm']} "
                f"a_cos={ep_cos['mean_a_offdiag_cos']} b_cos={ep_cos['mean_b_offdiag_cos']} "
                f"op_cos={ep_cos['operator_space']['mean_op_frob_cos']}",
                log_file,
            )
            pushplus_send(
                f"[SkillMerge] {args.arm_tag} Epoch {epoch}/{args.epochs} 完成",
                f"- **Arm**: `{args.arm_tag}` (step `{opt_step}/{total_opt_steps}`, `{round((time.time()-t0)/60, 1)} min`)\n"
                f"- **Val Single EqLoss**: `{vs_ep['skill_eq_loss']}` | **Val Sum4(1.0x) EqLoss**: `{vm_ep['skill_eq_loss']}`\n"
                f"- **Val OOD Silence**: `KL={vo_ep['ood_kl']}`, `RelHidL2={vo_ep['ood_rel_hid_l2']}`\n"
                f"- **Geom**: `a_cos={ep_cos['mean_a_offdiag_cos']}`, `b_cos={ep_cos['mean_b_offdiag_cos']}`, `op_cos={ep_cos['operator_space']['mean_op_frob_cos']}`\n"
                f"- **Frob**: `{ep_cos['per_skill_frob_norm']}`",
                enabled=args.pushplus,
            )
            network.train()
            backbone.train()

    # Export best checkpoint (with all 4 LOO 3-skill 1.0x sums!)
    assert best_state is not None
    network.metanetwork.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    torch.save(best_state, args.out_dir / f"metanetwork_best_{args.arm_tag}.pth")
    cos_after = export_arm_adapters(
        network, backbone, doc_mem_cache, concat_mem, p_map,
        args.adapters_out, args.arm_tag, export_loo=True,
    )
    val_best_s = evaluate_val_per_skill(network, backbone, val_loader, doc_mem_cache, p_map, device, mode="single")
    val_best_sum4 = evaluate_val_per_skill(
        network, backbone, val_loader, doc_mem_cache, p_map, device,
        mode="sum4", merge_rank=32, merge_scale=args.merge_scale,
    )
    val_best_ood = evaluate_val_ood_silence(network, backbone, val_loader, doc_mem_cache, p_map, device)

    summary = {
        "arm_tag": args.arm_tag,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "skills": SKILLS,
        "skill_mean_tokens": {SKILLS[k]: round(skill_mean_tokens[k], 3) for k in range(4)},
        "opt_steps": opt_step,
        "best_step": best_step,
        "best_val_sum4_eq_loss": best_loss,
        "k_hist": k_hist,
        "val_base": val_base,
        "val0_single": val0_s,
        "val0_sum4_r32": val0_sum4,
        "val0_ood": val0_ood,
        "val_best_single": val_best_s,
        "val_best_sum4_r32": val_best_sum4,
        "val_best_ood": val_best_ood,
        "val_end_single": vs_ep,
        "val_end_sum4_r32": vm_ep,
        "val_end_ood": vo_ep,
        "val_history": val_history,
        "epoch_exports": epoch_exports,
        "cosine_and_opspace_after": cos_after,
        "wall_s": round(time.time() - t0, 1),
    }
    write_json_atomic(args.out_dir / f"summary_{args.arm_tag}.json", summary)
    log_line(
        f"[done] best_step={best_step} best_sum4_eq={best_loss} "
        f"a_cos={cos_after['mean_a_offdiag_cos']} b_cos={cos_after['mean_b_offdiag_cos']} "
        f"op_cos={cos_after['operator_space']['mean_op_frob_cos']} "
        f"frob={cos_after['per_skill_frob_norm']} wall_s={summary['wall_s']}",
        log_file,
    )
    pushplus_send(
        f"[SkillMerge] {args.arm_tag} 训练完成 ({round(summary['wall_s']/60, 1)} min)",
        f"- **Arm**: `{args.arm_tag}` (`best_step={best_step}/{opt_step}`)\n"
        f"- **Val Best Single EqLoss**: `{val_best_s['skill_eq_loss']}` | **Val Best Sum4(1.0x) EqLoss**: `{val_best_sum4['skill_eq_loss']}`\n"
        f"- **Val Best OOD Silence**: `KL={val_best_ood['ood_kl']}`, `RelHidL2={val_best_ood['ood_rel_hid_l2']}`\n"
        f"- **Geom**: `a_cos={cos_after['mean_a_offdiag_cos']}`, `b_cos={cos_after['mean_b_offdiag_cos']}`, `op_cos={cos_after['operator_space']['mean_op_frob_cos']}`\n"
        f"- **Frob**: `{cos_after['per_skill_frob_norm']}`",
        enabled=args.pushplus,
    )


if __name__ == "__main__":
    main()
