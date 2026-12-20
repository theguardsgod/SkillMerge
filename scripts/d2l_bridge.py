#!/usr/bin/env python3
"""Clean, verified bridge between SakanaAI/doc-to-lora (Perceiver HyperLoRA) and SkillMerge.

Features:
  1. `patch_idefics2_sdpa()`: Drop-in PyTorch 2.11 SDPA replacement for `flash_attn` inside
     `ctx_to_lora.modeling.idefics2` (exact non-causal cross-attention & self-attention with
     varlen `cu_seq_lens_k`, verified against explicit per-sample attention).
  2. `load_d2l_model_and_hypernet()`: Loads frozen `Qwen/Qwen3-4B-Instruct-2507` + pretrained
     `qwen_4b_d2l` `HyperLoRA` (fp32, strict=True) with exact scaling (`lora_alpha = 8**1.5 * 2`).
  3. `encode_d2l_ctx_features()`: Exact `tokenize_ctx_text` + exact `PerLayerActivations`
     (matching upstream `layers[:-1]` + final RMSNorm on layer 35 bit-for-bit, without loading
     a second copy of the 4B backbone).
  4. Differentiable conversion between D2L's `(A, B)` tensors, ParametricSkills' `loradict`
     convention (so `stage25_fix.py` losses/mergers run 100% verbatim), and vLLM/PEFT
     `adapter_model.safetensors` (`r=rank, lora_alpha=rank`, scaling folded via `sqrt(alpha)`).
  5. Differentiable in-place `down_proj` LoRA hook context manager for training & validation,
     plus strict PEFT/vLLM export forward-equivalence verification (`max_abs_logit_diff`).
"""
from __future__ import annotations

import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

D2L_SRC = "/data/liuchenyu/doc-to-lora/src"
D2L_PYDEPS = "/data/liuchenyu/SkillMerge/work/route4_d2l/pydeps"
for _p in (D2L_SRC, D2L_PYDEPS):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _sdpa_unpad_input(hidden_states: Tensor, attention_mask: Tensor):
    """Pure-PyTorch exact equivalent of `flash_attn.bert_padding.unpad_input`."""
    # hidden_states: (bsz, seq_len, dim), attention_mask: (bsz, seq_len) in {0, 1}
    mask_bool = attention_mask.to(dtype=torch.bool)
    seqlens = mask_bool.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(mask_bool.flatten(), as_tuple=False).flatten()
    max_seqlen = int(seqlens.max().item())
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    bsz, seq_len = hidden_states.shape[:2]
    flat = hidden_states.reshape(bsz * seq_len, *hidden_states.shape[2:])
    unpadded = flat.index_select(0, indices)
    return unpadded, indices, cu_seqlens, max_seqlen, seqlens


def _sdpa_flash_attention_forward(
    query_states: Tensor,
    key_states: Tensor,
    value_states: Tensor,
    attention_mask: Optional[Tensor],
    query_length: int,
    is_causal: bool = False,
    dropout: float = 0.0,
    position_ids: Optional[Tensor] = None,
    sliding_window: Optional[int] = None,
    use_top_left_mask: bool = False,
    cu_seq_lens_q: Optional[Tensor] = None,
    cu_seq_lens_k: Optional[Tensor] = None,
    max_length_q: Optional[int] = None,
    max_length_k: Optional[int] = None,
    **kwargs,
) -> Tensor:
    """Exact differentiable PyTorch SDPA replacement for `_flash_attention_forward` in Idefics2Perceiver.

    Handles:
      - query_states: (bsz, q_len, n_heads, head_dim)
      - key_states, value_states:
          * Case A (unpacked): (bsz, k_len, n_heads, head_dim)
          * Case B (packed varlen): (1, total_k, n_heads, head_dim) with `cu_seq_lens_k` of shape (bsz+1,)
    Returns:
      attn_output: (bsz, q_len, n_heads, head_dim)
    """
    bsz, q_len, n_heads, head_dim = query_states.shape
    drop_p = float(dropout) if dropout else 0.0

    # Case A: already unpacked along batch dimension
    if key_states.shape[0] == bsz and (cu_seq_lens_k is None or key_states.shape[0] > 1 or int(cu_seq_lens_k[-1].item()) == key_states.shape[1]):
        if key_states.shape[0] == bsz:
            q = query_states.transpose(1, 2)  # (B, H, Q, D)
            k = key_states.transpose(1, 2)    # (B, H, K, D)
            v = value_states.transpose(1, 2)  # (B, H, K, D)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=is_causal)
            return out.transpose(1, 2)

    # Case B: packed varlen keys/values (1, total_k, H, D) with cu_seq_lens_k (bsz + 1,)
    assert key_states.shape[0] == 1 and cu_seq_lens_k is not None, (
        f"Unexpected shapes: q={tuple(query_states.shape)}, k={tuple(key_states.shape)}, cu_k={cu_seq_lens_k}"
    )
    seqlens_k = (cu_seq_lens_k[1:] - cu_seq_lens_k[:-1]).tolist()
    assert len(seqlens_k) == bsz, f"cu_seq_lens_k length {len(seqlens_k)} != bsz {bsz}"

    # Fast path when all batch items have identical key length (e.g. single doc repeated across 36 layers)
    if len(set(seqlens_k)) == 1:
        k_len = int(seqlens_k[0])
        q = query_states.transpose(1, 2)
        k = key_states.view(bsz, k_len, n_heads, head_dim).transpose(1, 2)
        v = value_states.view(bsz, k_len, n_heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=is_causal)
        return out.transpose(1, 2)

    # General varlen path: pad to max_k with exact boolean attention mask
    max_k = int(max(seqlens_k))
    k_flat = key_states.squeeze(0)    # (total_k, H, D)
    v_flat = value_states.squeeze(0)  # (total_k, H, D)
    k_pad = k_flat.new_zeros((bsz, max_k, n_heads, head_dim))
    v_pad = v_flat.new_zeros((bsz, max_k, n_heads, head_dim))
    valid_mask = torch.zeros((bsz, 1, 1, max_k), dtype=torch.bool, device=query_states.device)
    starts = cu_seq_lens_k[:-1].tolist()
    ends = cu_seq_lens_k[1:].tolist()
    for b, (s, e) in enumerate(zip(starts, ends)):
        ln = e - s
        k_pad[b, :ln] = k_flat[s:e]
        v_pad[b, :ln] = v_flat[s:e]
        valid_mask[b, 0, 0, :ln] = True

    q = query_states.transpose(1, 2)      # (B, H, Q, D)
    k = k_pad.transpose(1, 2)             # (B, H, max_k, D)
    v = v_pad.transpose(1, 2)             # (B, H, max_k, D)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid_mask, dropout_p=drop_p, is_causal=is_causal)
    return out.transpose(1, 2)


def patch_idefics2_sdpa() -> None:
    """Inject pure-PyTorch SDPA hooks into `ctx_to_lora.modeling.idefics2` (idempotent)."""
    import ctx_to_lora.modeling.idefics2 as id2

    id2.unpad_input = _sdpa_unpad_input
    id2._flash_attention_forward = _sdpa_flash_attention_forward
    # Transformers 5.x checks `_check_and_adjust_attn_implementation` before constructing modules;
    # keep `"flash_attention_2"` dispatched to `Idefics2PerceiverFlashAttention2` (which now calls our exact SDPA).
    id2.Idefics2PreTrainedModel._supports_flash_attn = True
    id2.Idefics2PreTrainedModel._supports_flash_attn_2 = True
    id2.Idefics2PreTrainedModel._check_and_adjust_attn_implementation = (
        lambda self, attn_implementation, **kwargs: "flash_attention_2"
    )


def selftest_sdpa_varlen() -> float:
    """Verify varlen SDPA matches exact per-sample eager attention to < 1e-5."""
    torch.manual_seed(0)
    bsz, q_len, n_heads, head_dim = 4, 8, 8, 64
    lens = [11, 27, 15, 27]
    q = torch.randn(bsz, q_len, n_heads, head_dim, dtype=torch.float32)
    ks = [torch.randn(L, n_heads, head_dim, dtype=torch.float32) for L in lens]
    vs = [torch.randn(L, n_heads, head_dim, dtype=torch.float32) for L in lens]
    k_pack = torch.cat(ks, dim=0).unsqueeze(0)
    v_pack = torch.cat(vs, dim=0).unsqueeze(0)
    cu_k = torch.tensor([0, 11, 38, 53, 80], dtype=torch.int32)
    out_sdpa = _sdpa_flash_attention_forward(q, k_pack, v_pack, None, q_len, cu_seq_lens_k=cu_k)
    refs = []
    for b in range(bsz):
        qb = q[b : b + 1].transpose(1, 2)
        kb = ks[b].unsqueeze(0).transpose(1, 2)
        vb = vs[b].unsqueeze(0).transpose(1, 2)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) / math.sqrt(head_dim)
        probs = F.softmax(scores, dim=-1)
        refs.append(torch.matmul(probs, vb).transpose(1, 2))
    out_ref = torch.cat(refs, dim=0)
    diff = float((out_sdpa - out_ref).abs().max().item())
    assert diff < 1e-5, f"SDPA varlen mismatch: {diff}"
    return diff


def load_d2l_model_and_hypernet(
    ckpt_path: Path,
    base_model_path: Path,
    device: torch.device,
) -> Tuple[nn.Module, AutoTokenizer, nn.Module, dict]:
    """Load frozen Qwen3-4B-Instruct-2507 + pretrained Doc-to-LoRA HyperLoRA (fp32, strict=True)."""
    patch_idefics2_sdpa()
    from ctx_to_lora.modeling.hypernet import HyperLoRA

    raw_sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    base_name = raw_sd.pop("base_model_name_or_path")
    hypernet_config = raw_sd.pop("hypernet_config")
    ctx_encoder_args = raw_sd.pop("ctx_encoder_args")

    # Strip optional torch.compile prefix
    clean_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("_orig_mod."):
            clean_sd[k[len("_orig_mod.") :]] = v
        else:
            clean_sd[k] = v

    # Ensure layer_indices buffer is on target device
    hypernet_config.layer_indices = torch.arange(len(hypernet_config.layer_indices), device=device)

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_path), local_files_only=True, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)
    base_model.config.use_cache = False
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    hypernet = HyperLoRA(hypernet_config).to(device=device, dtype=torch.float32)
    missing, unexpected = hypernet.load_state_dict(clean_sd, strict=True)
    assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"
    hypernet.eval()

    meta = {
        "ckpt_base_model_name": base_name,
        "lora_r": int(hypernet_config.lora_config.r),
        "lora_alpha": float(hypernet_config.lora_config.lora_alpha),
        "target_modules": sorted(list(hypernet_config.lora_config.target_modules)),
        "use_bias": bool(hypernet_config.use_bias),
        "num_layers": int(len(hypernet_config.layer_indices)),
        "ctx_encoder_type": str(ctx_encoder_args.ctx_encoder_type),
        "quantize_ctx_encoder": bool(ctx_encoder_args.quantize_ctx_encoder),
    }
    return base_model, tokenizer, hypernet, meta


@torch.no_grad()
def encode_d2l_ctx_features(
    base_model: nn.Module,
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    device: torch.device,
) -> Tuple[Tensor, Tensor, List[int]]:
    """Extract exact `PerLayerActivations` (matching upstream `ctx_encoder.py` bit-for-bit).

    Upstream `PerLayerActivations` removes the last transformer block (`layers[:-1]`) and calls
    `base_model.model(..., output_hidden_states=True)` -> returns 36 tensors:
    `[embeddings, after_L0, ..., after_L33, final_norm(after_L34)]`.
    Each document is encoded individually (no padding artifacts!) and then right-padded to a
    shared batch tensor with exact `ctx_attn_mask`.
    """
    from ctx_to_lora.data.processing import tokenize_ctx_text

    inner = base_model.model
    orig_layers = inner.layers
    per_doc_feats: List[Tensor] = []
    lengths: List[int] = []
    try:
        inner.layers = orig_layers[:-1]
        for txt in texts:
            ids = tokenize_ctx_text({"context": [txt]}, tokenizer)["ctx_ids"][0]
            lengths.append(len(ids))
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.ones_like(inp)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = inner(input_ids=inp, attention_mask=mask, output_hidden_states=True, use_cache=False)
            # (1, num_layers, seq_len, hidden_size)
            feat = torch.stack(out.hidden_states, dim=1).detach().to(dtype=torch.bfloat16)
            per_doc_feats.append(feat)
    finally:
        inner.layers = orig_layers

    max_len = max(lengths)
    n_docs = len(per_doc_feats)
    num_layers = per_doc_feats[0].shape[1]
    hidden_size = per_doc_feats[0].shape[3]
    ctx_features = torch.zeros((n_docs, num_layers, max_len, hidden_size), dtype=torch.bfloat16, device=device)
    ctx_attn_mask = torch.zeros((n_docs, max_len), dtype=torch.long, device=device)
    for i, (feat, ln) in enumerate(zip(per_doc_feats, lengths)):
        ctx_features[i, :, :ln, :] = feat[0]
        ctx_attn_mask[i, :ln] = 1
    return ctx_features, ctx_attn_mask, lengths


def d2l_raw_and_bias_to_ps_loradict(
    lora_dict: dict,
    lora_alpha: float,
    bias_dict: Optional[dict] = None,
    add_bias: bool = False,
    ctx_scale: float = 1.0,
) -> Dict[int, Dict[str, Dict[str, Dict[str, Tensor]]]]:
    """Convert D2L generated `lora_dict` into ParametricSkills `loradict` layout with exact scaling folded.

    In D2L:
      delta_y = lora_alpha * (x @ A^T) @ B, where A is (K, L, r, d_in) and B is (K, L, r, d_out).
    In ParametricSkills `loradict`:
      delta_y = (x @ A_ps) @ B_ps, where A_ps is (K, d_in, r_eff) and B_ps is (K, r_eff, d_out).
    Folding `sqrt(lora_alpha)` evenly into A_ps and B_ps preserves the exact linear operator while
    keeping A and B well-conditioned for SVD, MC-KnOTS, and flat cosine diagnostics.
    """
    sqrt_s = math.sqrt(float(lora_alpha))
    a_ctx = lora_dict["down_proj"]["A"]  # (K, L, r, d_in)
    b_ctx = lora_dict["down_proj"]["B"]  # (K, L, r, d_out)
    k_cnt, n_layers = a_ctx.shape[0], a_ctx.shape[1]

    if add_bias and bias_dict is not None:
        a_b = bias_dict["down_proj"]["A"].unsqueeze(0).expand(k_cnt, -1, -1, -1)  # (K, L, r, d_in)
        b_b = bias_dict["down_proj"]["B"].unsqueeze(0).expand(k_cnt, -1, -1, -1)  # (K, L, r, d_out)
        a_cat = torch.cat([a_ctx * sqrt_s, a_b * sqrt_s], dim=2)
        b_cat = torch.cat([b_ctx * (sqrt_s * float(ctx_scale)), b_b * sqrt_s], dim=2)
    else:
        a_cat = a_ctx * sqrt_s
        b_cat = b_ctx * (sqrt_s * float(ctx_scale))

    out: Dict[int, Dict[str, Dict[str, Dict[str, Tensor]]]] = {}
    for l in range(n_layers):
        out[l] = {
            "mlp": {
                "down_proj": {
                    "A": a_cat[:, l].transpose(1, 2).contiguous(),  # (K, d_in, r_eff)
                    "B": b_cat[:, l].contiguous(),                  # (K, r_eff, d_out)
                    "C": None,
                }
            }
        }
    return out


def d2l_native_concat_loradict(
    lora_dict: dict,
    bias_dict: Optional[dict],
    lora_alpha: float,
    ctx_scale: float = 1.0,
) -> Dict[int, Dict[str, Dict[str, Dict[str, Tensor]]]]:
    """Build exact rank-((K+1)*r) D2L multi-chunk concatenation: sum_k ctx_scale*ΔW_ctx^(k) + ΔW_bias."""
    sqrt_s = math.sqrt(float(lora_alpha))
    a_ctx = lora_dict["down_proj"]["A"]  # (K, L, r, d_in)
    b_ctx = lora_dict["down_proj"]["B"]  # (K, L, r, d_out)
    k_cnt, n_layers, r, d_in = a_ctx.shape
    d_out = b_ctx.shape[-1]

    # Stack all K context chunks along rank dim -> (1, L, K*r, d)
    a_all = a_ctx.permute(1, 0, 2, 3).reshape(1, n_layers, k_cnt * r, d_in) * sqrt_s
    b_all = b_ctx.permute(1, 0, 2, 3).reshape(1, n_layers, k_cnt * r, d_out) * (sqrt_s * float(ctx_scale))
    if bias_dict is not None:
        a_b = bias_dict["down_proj"]["A"].unsqueeze(0) * sqrt_s
        b_b = bias_dict["down_proj"]["B"].unsqueeze(0) * sqrt_s
        a_all = torch.cat([a_all, a_b], dim=2)
        b_all = torch.cat([b_all, b_b], dim=2)

    out: Dict[int, Dict[str, Dict[str, Dict[str, Tensor]]]] = {}
    for l in range(n_layers):
        out[l] = {
            "mlp": {
                "down_proj": {
                    "A": a_all[:, l].transpose(1, 2).contiguous(),  # (1, d_in, r_tot)
                    "B": b_all[:, l].contiguous(),                  # (1, r_tot, d_out)
                    "C": None,
                }
            }
        }
    return out


def ps_loradict_to_qwen3_peft_sd(
    loradict: Dict[int, Dict[str, Dict[str, Dict[str, Tensor]]]],
    batch_idx: int = 0,
) -> Dict[str, Tensor]:
    """Convert single-item ParametricSkills `loradict` to PEFT/vLLM state_dict for Qwen3ForCausalLM."""
    sd: Dict[str, Tensor] = {}
    for l in sorted(loradict.keys()):
        fac = loradict[l]["mlp"]["down_proj"]
        # A_ps: (B, d_in, r) -> PEFT lora_A.weight: (r, d_in)
        # B_ps: (B, r, d_out) -> PEFT lora_B.weight: (d_out, r)
        a_peft = fac["A"][batch_idx].transpose(0, 1).detach().cpu().float().contiguous()
        b_peft = fac["B"][batch_idx].transpose(0, 1).detach().cpu().float().contiguous()
        prefix = f"base_model.model.model.layers.{l}.mlp.down_proj"
        sd[f"{prefix}.lora_A.weight"] = a_peft
        sd[f"{prefix}.lora_B.weight"] = b_peft
    return sd


def save_d2l_peft_dir(out_dir: Path, peft_sd: Dict[str, Tensor], rank: int, meta: dict) -> None:
    """Save vLLM/PEFT-compatible `down_proj` adapter (`r=rank, lora_alpha=rank`, exact scaling=1.0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean: Dict[str, Tensor] = {}
    for k, v in sorted(peft_sd.items()):
        t = v.detach().cpu().to(torch.bfloat16).contiguous()
        assert torch.isfinite(t).all(), f"Non-finite tensor {k} in {out_dir}"
        clean[k] = t
    assert len(clean) == 72, f"Expected 72 down_proj tensors (36 layers x A/B), got {len(clean)}"
    save_file(clean, str(out_dir / "adapter_model.safetensors"))
    cfg = {
        "base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "lora_alpha": int(rank),
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": int(rank),
        "target_modules": ["down_proj"],
        "task_type": "CAUSAL_LM",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


@contextlib.contextmanager
def attach_qwen3_downproj_loradict(
    base_model: nn.Module,
    loradict: Dict[int, Dict[str, Dict[str, Dict[str, Tensor]]]],
    doc_indices: Optional[Tensor] = None,
):
    """Differentiably attach `loradict` (with scaling already folded!) to `model.layers[l].mlp.down_proj`.

    If `loradict` has batch dim 1 (merged adapter), broadcasts to all samples in `x`.
    If `doc_indices` is provided (shape `(bsz,)`), selects per-sample `(A, B)` cleanly via `index_select`.
    Always restores original `.forward` on exit.
    """
    layers = base_model.model.layers
    saved: List[Tuple[nn.Module, object]] = []

    def _make_forward(orig_fn, a_mat: Tensor, b_mat: Tensor):
        # a_mat: (K, d_in, r), b_mat: (K, r, d_out)
        def _fwd(x: Tensor) -> Tensor:
            base_out = orig_fn(x)
            if doc_indices is not None:
                a_use = a_mat.index_select(0, doc_indices).to(dtype=x.dtype)
                b_use = b_mat.index_select(0, doc_indices).to(dtype=x.dtype)
                delta = torch.bmm(torch.bmm(x, a_use), b_use)
            elif a_mat.shape[0] == 1:
                a_use = a_mat[0].to(dtype=x.dtype)
                b_use = b_mat[0].to(dtype=x.dtype)
                delta = torch.matmul(torch.matmul(x, a_use), b_use)
            else:
                a_use = a_mat.to(dtype=x.dtype)
                b_use = b_mat.to(dtype=x.dtype)
                delta = torch.bmm(torch.bmm(x, a_use), b_use)
            return base_out + delta

        return _fwd

    try:
        for l, groups in loradict.items():
            fac = groups["mlp"]["down_proj"]
            mod = layers[l].mlp.down_proj
            saved.append((mod, mod.forward))
            mod.forward = _make_forward(mod.forward, fac["A"], fac["B"])
        yield
    finally:
        for mod, orig_fn in saved:
            mod.forward = orig_fn


@torch.no_grad()
def verify_peft_export_exactness(
    base_model: nn.Module,
    tokenizer: AutoTokenizer,
    d2l_lora_dict: dict,
    bias_dict: Optional[dict],
    n_chunks_val: int,
    lora_alpha: float,
    exported_dir: Path,
    device: torch.device,
) -> float:
    """Verify exact logit equivalence between upstream D2L `combine_lora + lora_forward` and exported PEFT dir."""
    from ctx_to_lora.modeling.lora_merger import combine_lora
    from peft import PeftModel

    sample_ids = tokenizer("Explain the capital of France in one sentence.", return_tensors="pt").to(device)

    # 1. Exact upstream D2L forward (via combine_lora + manual upstream formula)
    n_chunks = torch.tensor([n_chunks_val], dtype=torch.long, device=device)
    comb = combine_lora(d2l_lora_dict, n_chunks, lora_bias=bias_dict)
    a_comb = comb["down_proj"]["A"][0]  # (36, r_tot, d_in)
    b_comb = comb["down_proj"]["B"][0]  # (36, r_tot, d_out)

    layers = base_model.model.layers
    saved = []
    try:
        for l in range(len(layers)):
            mod = layers[l].mlp.down_proj
            saved.append((mod, mod.forward))
            a_l = a_comb[l]
            b_l = b_comb[l]

            def _mk(orig_fn, al, bl):
                def _f(x):
                    bo = orig_fn(x)
                    xf = x.to(al.dtype)
                    dx = torch.einsum("rd,bsd->bsr", al, xf)
                    dx = torch.einsum("ro,bsr->bso", bl, dx) * float(lora_alpha)
                    return (bo + dx).to(bo.dtype)
                return _f

            mod.forward = _mk(mod.forward, a_l, b_l)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits_d2l = base_model(**sample_ids).logits.float()
    finally:
        for mod, orig_fn in saved:
            mod.forward = orig_fn

    # 2. Load exported PEFT adapter on top of base_model and compare
    peft_model = PeftModel.from_pretrained(base_model, str(exported_dir), is_trainable=False)
    peft_model.eval()
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits_peft = peft_model(**sample_ids).logits.float()
    finally:
        # Unload cleanly so base_model stays pristine
        peft_model.unload()

    max_diff = float((logits_d2l - logits_peft).abs().max().item())
    return max_diff
