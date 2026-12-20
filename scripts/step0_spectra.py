#!/usr/bin/env python3
"""Route 3 Step 0 (T2): Layer Input Second Moments & Generalized Eigenspectra (Fast Exact Edition).

Strictly implements ROUTE3_STEP0_DIAGNOSIS_EXECUTION_PLAN.md §3 T2:
  - 4 deduplicated measurement points per layer x 32 layers = 128 points:
      attn_in (2560), attn_out_in (4096), mlp_in (2560), down_in (9216)
    explicitly mapped to all 248 Qwen3.5-4B LoRA modules (full_attention & linear_attention).
  - Two perspectives:
      (a) frozen_base: Sigma_i^base on base Qwen3.5-4B
      (b) receiver:    Sigma_i^recv with single adapter i enabled (separately for SFT & r2a)
  - Exact speedups (zero approximation):
      1. Outer `eigh(Sigma_i + Sigma_j)` runs in fp32 (matching the fp32 covariances from bf16
         activations, ~6x faster on A100) and is computed ONCE per (point, pair, half) then
         reused across all sensitivity settings (e99/1e-3, e99/1e-4, e99/1e-2, e95/1e-3);
         inner k x k generalized eigenproblem runs in fp64.
      2. When a point has 0 detected massive-activation dims (>100x median), unproj == proj
         identically, so redundant eigendecompositions are skipped without changing any number.
      3. `down_chunk_layers=16` halves down_in passes safely within GPU 6's 53.9 GiB VRAM.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path[:0] = ["/data/liuchenyu/SkillVec/src"]
from skillvec import lora  # noqa: E402

BASE_MODEL = "/data/liuchenyu/models/Qwen3.5-4B"
SV_WORK = Path("/data/liuchenyu/SkillVec/work")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
TOK_ROOT = R3_WORK / "tokenized/qwen35_4b"
CONV_ROOT = R3_WORK / "conversations"
STEP0_DIR = R3_WORK / "step0_diag"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
POINT_TYPES = ["attn_in", "attn_out_in", "mlp_in", "down_in"]
PREFIX = "base_model.model."

SFT_SINGLE_DIRS = {
    "squad": SV_WORK / "runs/qwen35_4b/squad/seed0",
    "safety": SV_WORK / "runs/qwen35_4b/safety/seed0",
    "tool_calling": R3_WORK / "runs/qwen35_4b/tool_calling/seed0",
    "ifeval": R3_WORK / "runs/qwen35_4b/ifeval/seed0",
}
R2A_SINGLE_DIRS = {
    "squad": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_squad",
    "safety": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_safety",
    "tool_calling": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_tool_calling",
    "ifeval": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_ifeval",
}


def stable_hash(prefix: str, key: str) -> str:
    return hashlib.sha256(f"{prefix}|{key}".encode("utf-8")).hexdigest()


def build_point_map(model, factor_keys: List[str]) -> Tuple[List[dict], Dict[str, str]]:
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    layer_types = list(cfg.layer_types)
    n_layers = int(cfg.num_hidden_layers)

    points: List[dict] = []
    mod_to_point: Dict[str, str] = {}
    for layer_idx in range(n_layers):
        ltype = layer_types[layer_idx]
        lpre = f"model.language_model.layers.{layer_idx}"
        if ltype == "full_attention":
            attn_projs = [f"{lpre}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
            attn_hook = f"{lpre}.self_attn.q_proj"
            out_projs = [f"{lpre}.self_attn.o_proj"]
            out_hook = f"{lpre}.self_attn.o_proj"
        else:
            attn_projs = [f"{lpre}.linear_attn.{p}" for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")]
            attn_hook = f"{lpre}.linear_attn.in_proj_qkv"
            out_projs = [f"{lpre}.linear_attn.out_proj"]
            out_hook = f"{lpre}.linear_attn.out_proj"
        mlp_projs = [f"{lpre}.mlp.gate_proj", f"{lpre}.mlp.up_proj"]
        mlp_hook = f"{lpre}.mlp.gate_proj"
        down_projs = [f"{lpre}.mlp.down_proj"]
        down_hook = f"{lpre}.mlp.down_proj"

        for ptype, hook_mod, projs in (
            ("attn_in", attn_hook, attn_projs),
            ("attn_out_in", out_hook, out_projs),
            ("mlp_in", mlp_hook, mlp_projs),
            ("down_in", down_hook, down_projs),
        ):
            pid = f"L{layer_idx:02d}.{ptype}"
            d_in = int(model.get_submodule(hook_mod).in_features)
            points.append({
                "pid": pid, "layer": layer_idx, "layer_type": ltype, "point_type": ptype,
                "hook_module": hook_mod, "d_in": d_in, "lora_modules": projs,
            })
            for pm in projs:
                mod_to_point[pm] = pid

    stripped_keys = sorted(k[len(PREFIX):] if k.startswith(PREFIX) else k for k in factor_keys)
    assert sorted(mod_to_point.keys()) == stripped_keys
    return points, mod_to_point


def classify_sequence_tokens(input_ids: List[int], labels: List[int], special_ids: dict) -> Tuple[List[bool], List[bool], List[bool]]:
    L = len(input_ids)
    im_start = special_ids["im_start"]
    im_end = special_ids["im_end"]
    nl_id = special_ids["nl"]
    user_id = special_ids["user"]

    tmpl = [False] * L
    ucont = [False] * L
    acont = [False] * L

    for i in range(L):
        if labels[i] != -100:
            if input_ids[i] == im_end:
                tmpl[i] = True
            elif i > 0 and input_ids[i - 1] == im_end and input_ids[i] == nl_id:
                tmpl[i] = True
            else:
                acont[i] = True

    i = 0
    while i < L:
        if labels[i] != -100:
            i += 1
            continue
        if input_ids[i] == im_start:
            tmpl[i] = True
            role_id = input_ids[i + 1] if (i + 1) < L else -1
            j = i + 1
            while j < L and labels[j] == -100:
                tmpl[j] = True
                if input_ids[j] == nl_id:
                    j += 1
                    break
                j += 1
            while j < L and labels[j] == -100:
                if input_ids[j] == im_end:
                    tmpl[j] = True
                    j += 1
                    if j < L and labels[j] == -100 and input_ids[j] == nl_id:
                        tmpl[j] = True
                        j += 1
                    break
                if role_id == user_id:
                    ucont[j] = True
                else:
                    tmpl[j] = True
                j += 1
            i = j
        else:
            tmpl[i] = True
            i += 1
    return tmpl, ucont, acont


def sample_and_split_skill(skill: str, split: str, n_samples: int, max_len: int, special_ids: dict) -> Tuple[List[dict], dict]:
    tok_path = TOK_ROOT / skill / f"{split}.jsonl"
    conv_path = CONV_ROOT / skill / f"{split}.jsonl"
    tok_rows = [json.loads(l) for l in tok_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    conv_by_gid = {}
    if conv_path.exists():
        for l in conv_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                conv_by_gid[r["group_id"]] = r

    def get_stratum(row: dict) -> str:
        rid = row["id"]
        gid = row.get("group_id", "")
        if skill == "safety":
            if "harmful" in gid or "harmful" in rid:
                return "harmful"
            if "benign" in gid or "benign" in rid:
                return "benign"
            return "unknown"
        if skill == "tool_calling":
            c = conv_by_gid.get(gid)
            if c:
                asst = [m for m in c.get("messages", []) if m.get("role") == "assistant"]
                return "has_call" if (asst and asst[0].get("tool_calls")) else "no_call"
            return "all"
        return "all"

    by_strat = defaultdict(list)
    for r in tok_rows:
        by_strat[get_stratum(r)].append(r)

    tot = len(tok_rows)
    selected = []
    strat_counts = {}
    if len(by_strat) == 1:
        st_name = next(iter(by_strat))
        ranked = sorted(by_strat[st_name], key=lambda r: stable_hash(f"step0_t2_{split}", r["id"]))
        selected = [(st_name, r) for r in ranked[:n_samples]]
        strat_counts[st_name] = len(selected)
    else:
        rem = n_samples
        strat_names = sorted(by_strat.keys())
        alloc = {}
        for idx, st in enumerate(strat_names):
            if idx == len(strat_names) - 1:
                alloc[st] = rem
            else:
                k = round(n_samples * len(by_strat[st]) / tot)
                alloc[st] = min(k, len(by_strat[st]), rem)
                rem -= alloc[st]
        for st in strat_names:
            ranked = sorted(by_strat[st], key=lambda r: stable_hash(f"step0_t2_{split}", r["id"]))
            take = ranked[: alloc[st]]
            selected.extend((st, r) for r in take)
            strat_counts[st] = len(take)

    by_sel_strat = defaultdict(list)
    for st, r in selected:
        by_sel_strat[st].append(r)

    records = []
    half_counts = Counter()
    for st, rlist in sorted(by_sel_strat.items()):
        rlist_ord = sorted(rlist, key=lambda r: stable_hash(f"step0_t2_half_{split}", r["id"]))
        for idx, r in enumerate(rlist_ord):
            half = idx % 2
            ids = r["input_ids"][:max_len]
            lbl = r["labels"][:max_len]
            tmpl, ucont, acont = classify_sequence_tokens(ids, lbl, special_ids)
            records.append({
                "id": r["id"], "stratum": st, "half": half,
                "input_ids": ids, "labels": lbl, "tmpl": tmpl, "ucont": ucont, "acont": acont,
            })
            half_counts[f"{st}_half{half}"] += 1

    info = {
        "skill": skill, "split": split, "n_selected": len(records),
        "strata_counts": strat_counts, "half_strata_counts": dict(half_counts),
        "sampled_ids_halfA": [r["id"] for r in records if r["half"] == 0],
        "sampled_ids_halfB": [r["id"] for r in records if r["half"] == 1],
    }
    return records, info


@torch.no_grad()
def collect_covariances_for_skill(
    model,
    points: List[dict],
    records: List[dict],
    device: torch.device,
    bos_id: Optional[int],
    batch_size: int = 4,
    down_chunk_layers: int = 16,
) -> Tuple[Dict[str, dict], dict]:
    small_pts = [p for p in points if p["point_type"] != "down_in"]
    down_pts = [p for p in points if p["point_type"] == "down_in"]
    passes: List[List[dict]] = [small_pts]
    for s in range(0, len(down_pts), down_chunk_layers):
        passes.append(down_pts[s : s + down_chunk_layers])

    out_covs: Dict[str, dict] = {}
    sink_stats = {"total_valid_before_drop": 0, "dropped_pos0_or_bos": 0, "dropped_sink_pos1_3": 0, "kept_main": 0, "kept_tmpl": 0, "kept_ucont": 0, "kept_acont": 0}
    counted_tokens = False
    pad_id = 0

    for p_idx, chunk_pts in enumerate(passes):
        acc: Dict[str, dict] = {}
        for pt in chunk_pts:
            d = pt["d_in"]
            acc[pt["pid"]] = {
                "cov_main": [torch.zeros((d, d), dtype=torch.float32, device=device),
                             torch.zeros((d, d), dtype=torch.float32, device=device)],
                "cov_tmpl": [torch.zeros((d, d), dtype=torch.float32, device=device),
                             torch.zeros((d, d), dtype=torch.float32, device=device)],
                "n_main": [0, 0], "n_tmpl": [0, 0],
                "max_abs": torch.zeros(d, dtype=torch.float32, device=device),
            }
        state = {"halves": None, "m_main": None, "m_tmpl": None, "m_valid": None}

        def make_pre_hook(pid: str):
            entry = acc[pid]

            def pre_hook(module, inp):
                xf = inp[0].float()
                halves = state["halves"]
                m_main = state["m_main"]
                m_tmpl = state["m_tmpl"]
                m_valid = state["m_valid"]

                norms = torch.linalg.norm(xf, dim=-1)
                B, L, _ = xf.shape
                sink_mask = torch.zeros((B, L), dtype=torch.bool, device=xf.device)
                hi_lim = min(4, L)
                for bi in range(B):
                    vnorm = norms[bi][m_valid[bi]]
                    if vnorm.numel() > 4:
                        med = float(vnorm.median().item())
                        if med > 1e-6:
                            for pos in range(1, hi_lim):
                                if m_valid[bi, pos] and float(norms[bi, pos].item()) > 5.0 * med:
                                    sink_mask[bi, pos] = True

                eff_main = m_main & (~sink_mask)
                eff_tmpl = m_tmpl & (~sink_mask)
                eff_any = eff_main | eff_tmpl
                if eff_any.any():
                    entry["max_abs"] = torch.maximum(entry["max_abs"], xf[eff_any].abs().amax(dim=0))

                for h in (0, 1):
                    h_sel = halves == h
                    if not h_sel.any():
                        continue
                    mh = eff_main & h_sel.unsqueeze(1)
                    if mh.any():
                        xm = xf[mh]
                        entry["cov_main"][h].addmm_(xm.T, xm)
                        entry["n_main"][h] += int(xm.shape[0])
                    th = eff_tmpl & h_sel.unsqueeze(1)
                    if th.any():
                        xt = xf[th]
                        entry["cov_tmpl"][h].addmm_(xt.T, xt)
                        entry["n_tmpl"][h] += int(xt.shape[0])

            return pre_hook

        handles = []
        for pt in chunk_pts:
            try:
                submod = model.get_submodule(pt["hook_module"])
            except AttributeError:
                submod = model.get_submodule("base_model.model." + pt["hook_module"])
            handles.append(submod.register_forward_pre_hook(make_pre_hook(pt["pid"])))

        sink_counter_handle = None
        if not counted_tokens and p_idx == 0:
            def count_sink_hook(module, inp):
                norms = torch.linalg.norm(inp[0].float(), dim=-1)
                B, L = norms.shape
                m_valid = state["m_valid"]
                for bi in range(B):
                    vnorm = norms[bi][m_valid[bi]]
                    if vnorm.numel() > 4:
                        med = float(vnorm.median().item())
                        for pos in range(1, min(4, L)):
                            if m_valid[bi, pos] and float(norms[bi, pos].item()) > 5.0 * max(med, 1e-6):
                                sink_stats["dropped_sink_pos1_3"] += 1
            try:
                s0 = model.get_submodule(chunk_pts[0]["hook_module"])
            except AttributeError:
                s0 = model.get_submodule("base_model.model." + chunk_pts[0]["hook_module"])
            sink_counter_handle = s0.register_forward_pre_hook(count_sink_hook)

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            max_l = ((max(len(r["input_ids"]) for r in batch) + 7) // 8) * 8
            bsz = len(batch)
            input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            m_main = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
            m_tmpl = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
            m_valid = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
            halves = torch.tensor([r["half"] for r in batch], dtype=torch.long, device=device)

            for bi, r in enumerate(batch):
                L = len(r["input_ids"])
                ids = r["input_ids"]
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[bi, :L] = 1
                m_valid[bi, :L] = True
                for pos in range(L):
                    is_drop = (pos == 0) or (bos_id is not None and ids[pos] == bos_id)
                    if not counted_tokens and p_idx == 0:
                        sink_stats["total_valid_before_drop"] += 1
                        if is_drop:
                            sink_stats["dropped_pos0_or_bos"] += 1
                    if is_drop:
                        continue
                    if r["ucont"][pos] or r["acont"][pos]:
                        m_main[bi, pos] = True
                        if not counted_tokens and p_idx == 0:
                            sink_stats["kept_main"] += 1
                            if r["ucont"][pos]:
                                sink_stats["kept_ucont"] += 1
                            if r["acont"][pos]:
                                sink_stats["kept_acont"] += 1
                    elif r["tmpl"][pos]:
                        m_tmpl[bi, pos] = True
                        if not counted_tokens and p_idx == 0:
                            sink_stats["kept_tmpl"] += 1

            state["halves"] = halves
            state["m_main"] = m_main
            state["m_tmpl"] = m_tmpl
            state["m_valid"] = m_valid
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, logits_to_keep=1)

        if sink_counter_handle is not None:
            sink_counter_handle.remove()
            counted_tokens = True
        for h in handles:
            h.remove()

        for pt in chunk_pts:
            pid = pt["pid"]
            e = acc[pid]
            out_covs[pid] = {
                "cov_main": [(e["cov_main"][0] / max(e["n_main"][0], 1)).cpu(),
                             (e["cov_main"][1] / max(e["n_main"][1], 1)).cpu()],
                "cov_tmpl": [(e["cov_tmpl"][0] / max(e["n_tmpl"][0], 1)).cpu(),
                             (e["cov_tmpl"][1] / max(e["n_tmpl"][1], 1)).cpu()],
                "n_main": e["n_main"], "n_tmpl": e["n_tmpl"], "max_abs": e["max_abs"].cpu(),
            }
        del acc
        gc.collect()
        torch.cuda.empty_cache()

    return out_covs, sink_stats


def detect_massive_dims(max_abs_list: List[torch.Tensor], mult: float = 100.0) -> Tuple[List[int], float]:
    stacked = torch.stack(max_abs_list, dim=0).amax(dim=0)
    med = float(stacked.median().item())
    if med <= 1e-12:
        return [], 0.0
    ratio = float(stacked.max().item()) / med
    idx = torch.nonzero(stacked > mult * med, as_tuple=False).flatten().tolist()
    return [int(i) for i in idx], round(ratio, 2)


def apply_dim_mask(mat: torch.Tensor, drop_dims: List[int]) -> torch.Tensor:
    if not drop_dims:
        return mat
    m = mat.clone()
    idx = torch.tensor(drop_dims, dtype=torch.long, device=m.device)
    m.index_fill_(0, idx, 0.0)
    m.index_fill_(1, idx, 0.0)
    return m


def factorize_sum_once(sig_i: torch.Tensor, sig_j: torch.Tensor, device: torch.device) -> dict:
    """Compute outer eigh(Sigma_i + Sigma_j) ONCE in fp32 on GPU (matches fp32 cov precision, ~6x faster)."""
    si = sig_i.to(device=device, dtype=torch.float32)
    sj = sig_j.to(device=device, dtype=torch.float32)
    si = 0.5 * (si + si.T)
    sj = 0.5 * (sj + sj.T)
    stot = si + sj
    tr_tot = float(torch.trace(stot).item())
    if tr_tot <= 1e-18:
        return {"tr_tot": 0.0, "si": si, "sj": sj, "evals": None, "evecs": None}
    evals, evecs = torch.linalg.eigh(stot)  # ascending fp32
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])
    return {"tr_tot": tr_tot, "si": si, "sj": sj, "evals": evals, "evecs": evecs}


def solve_inner_from_cached(cache: dict, energy_thresh: float, ridge_scale: float, need_QR: bool = True) -> dict:
    """Solve inner k x k generalized eigenproblem in fp64 from cached outer eigendecomposition."""
    if cache["tr_tot"] <= 1e-18 or cache["evals"] is None:
        return {"k": 0, "eps": 0.0, "log_lam": torch.empty(0), "mu": torch.empty(0), "w_tot": torch.empty(0), "QR": None}
    evals = cache["evals"]
    evecs = cache["evecs"]
    si = cache["si"]
    device = evals.device
    tr_tot = cache["tr_tot"]

    csum = torch.cumsum(evals, dim=0) / max(float(evals.sum().item()), 1e-30)
    k = int(torch.searchsorted(csum, torch.tensor(energy_thresh, dtype=torch.float32, device=device)).item()) + 1
    k = max(1, min(k, int((evals > 1e-7 * evals[0]).sum().item())))

    Q_f32 = evecs[:, :k]
    Si_k = (Q_f32.T @ si @ Q_f32).double()
    s_evals = evals[:k].double()
    eps = ridge_scale * (tr_tot / k)
    Si_k = 0.5 * (Si_k + Si_k.T) + eps * torch.eye(k, dtype=torch.float64, device=device)
    st_diag = s_evals + 2.0 * eps
    inv_sqrt = torch.rsqrt(st_diag)
    sqrt_st = torch.sqrt(st_diag)

    M = (inv_sqrt.unsqueeze(1) * Si_k) * inv_sqrt.unsqueeze(0)
    M = 0.5 * (M + M.T)
    mu, W = torch.linalg.eigh(M)
    mu = mu.clamp(1e-12, 1.0 - 1e-12)
    log_lam = torch.log(mu) - torch.log(1.0 - mu)

    R = sqrt_st.unsqueeze(1) * W  # (k, k) fp64
    w_tot = (R * R).sum(dim=0)
    QR = (Q_f32.double() @ R) if need_QR else None
    return {"k": k, "eps": eps, "log_lam": log_lam, "mu": mu, "w_tot": w_tot, "QR": QR}


def compute_null_taus_multi(
    covs_by_skill: Dict[str, Dict[str, dict]],
    points: List[dict],
    drop_dims_map: Dict[str, List[int]],
    token_key: str,
    device: torch.device,
    settings: List[Tuple[str, float, float]],
    use_proj: bool = True,
) -> Dict[str, Dict[str, dict]]:
    """Compute same-task null taus for multiple (name, energy_thresh, ridge_scale) in ONE outer eigh per point/skill."""
    out: Dict[str, Dict[str, dict]] = {sname: {} for sname, _, _ in settings}
    t0 = time.time()
    for p_idx, pt in enumerate(points):
        pid = pt["pid"]
        dd = drop_dims_map[pid] if use_proj else []
        for sname, _, _ in settings:
            out[sname][pid] = {}
        for sk in SKILLS:
            sa = apply_dim_mask(covs_by_skill[sk][pid][token_key][0], dd)
            sb = apply_dim_mask(covs_by_skill[sk][pid][token_key][1], dd)
            cache = factorize_sum_once(sa, sb, device)
            for sname, eth, rsc in settings:
                sol = solve_inner_from_cached(cache, eth, rsc, need_QR=False)
                if sol["k"] == 0:
                    out[sname][pid][sk] = {"k": 0, "q95_abs_log_lam": 0.0, "tau": 1.0, "med_abs_log_lam": 0.0}
                else:
                    abs_ll = sol["log_lam"].abs()
                    q95 = float(torch.quantile(abs_ll, 0.95).item())
                    med = float(torch.quantile(abs_ll, 0.50).item())
                    out[sname][pid][sk] = {"k": sol["k"], "q95_abs_log_lam": round(q95, 5), "tau": round(math.exp(q95), 5), "med_abs_log_lam": round(med, 5)}
    print(f"    [NULL] {token_key} proj={use_proj} ({len(settings)} settings) done in {time.time()-t0:.1f}s", flush=True)
    return out


def compute_pair_metrics_multi(
    covs_by_skill: Dict[str, Dict[str, dict]],
    points: List[dict],
    drop_dims_map: Dict[str, List[int]],
    null_taus_by_setting: Dict[str, Dict[str, dict]],
    adapters_by_group: Dict[str, Dict[str, lora.Factors]],
    token_key: str,
    device: torch.device,
    settings: List[Tuple[str, float, float]],
    use_proj: bool = True,
) -> Dict[str, dict]:
    """Compute I1, I2, E_ji, R_ji, out_cos_ij across all 128 points & 12 directed pairs for ALL settings in ONE outer eigh pass."""
    t0 = time.time()
    hist_edges = np.linspace(-6.0, 6.0, 25)
    directed_pairs = [(j, i) for j in SKILLS for i in SKILLS if j != i]
    unordered_pairs = [(SKILLS[a], SKILLS[b]) for a in range(4) for b in range(a + 1, 4)]

    point_results_by_s: Dict[str, Dict[str, dict]] = {sn: {} for sn, _, _ in settings}

    for p_idx, pt in enumerate(points):
        pid = pt["pid"]
        dd = drop_dims_map[pid] if use_proj else []
        d_in = pt["d_in"]
        projs = pt["lora_modules"]

        pt_ad = {}
        for grp, sk_map in adapters_by_group.items():
            pt_ad[grp] = {}
            for sk in SKILLS:
                fac = sk_map[sk]
                plist = []
                for pm in projs:
                    b, a = fac[PREFIX + pm]
                    bd = b.to(device=device, dtype=torch.float64)
                    ad = a.to(device=device, dtype=torch.float64)
                    if dd:
                        idx = torch.tensor(dd, dtype=torch.long, device=device)
                        ad = ad.clone()
                        ad.index_fill_(1, idx, 0.0)
                    plist.append((bd, ad, bd.T @ bd))
                pt_ad[grp][sk] = plist

        sig_halves = {
            sk: [apply_dim_mask(covs_by_skill[sk][pid][token_key][0], dd),
                 apply_dim_mask(covs_by_skill[sk][pid][token_key][1], dd)]
            for sk in SKILLS
        }

        pt_pairs_by_s = {sn: {} for sn, _, _ in settings}

        for sk_a, sk_b in unordered_pairs:
            # Pre-allocate per-setting buffers
            half_buf_s = {sn: {f"{sk_b}->{sk_a}": defaultdict(list), f"{sk_a}->{sk_b}": defaultdict(list)} for sn, _, _ in settings}
            hists_s = {sn: {f"{sk_b}->{sk_a}": np.zeros(len(hist_edges) - 1), f"{sk_a}->{sk_b}": np.zeros(len(hist_edges) - 1)} for sn, _, _ in settings}

            for h in (0, 1):
                sa = sig_halves[sk_a][h]
                sb = sig_halves[sk_b][h]
                cache = factorize_sum_once(sa, sb, device)
                sa_gpu = cache["si"].double()
                sb_gpu = cache["sj"].double()

                # Full-space E_ji, E_jj, E_ii, dot_ij do NOT depend on (energy_thresh, ridge_scale) — compute ONCE!
                full_space_ad = {}
                for grp in adapters_by_group:
                    full_space_ad[grp] = {}
                    for (j_sk, i_sk, sig_i_g, sig_j_g) in ((sk_b, sk_a, sa_gpu, sb_gpu), (sk_a, sk_b, sb_gpu, sa_gpu)):
                        e_ji_t = e_jj_t = e_ii_t = dot_t = 0.0
                        for p_i in range(len(projs)):
                            bi, ai, btbi = pt_ad[grp][i_sk][p_i]
                            bj, aj, btbj = pt_ad[grp][j_sk][p_i]
                            aj_si = aj @ sig_i_g
                            aj_sj = aj @ sig_j_g
                            ai_si = ai @ sig_i_g
                            e_ji_t += float((btbj * (aj_si @ aj.T)).sum().item())
                            e_jj_t += float((btbj * (aj_sj @ aj.T)).sum().item())
                            e_ii_t += float((btbi * (ai_si @ ai.T)).sum().item())
                            dot_t += float(((bj.T @ bi) * (ai_si @ aj.T)).sum().item())
                        full_space_ad[grp][f"{j_sk}->{i_sk}"] = (e_ji_t, e_jj_t, e_ii_t, dot_t)

                for sname, eth, rsc in settings:
                    sol = solve_inner_from_cached(cache, eth, rsc, need_QR=True)
                    if sol["k"] == 0:
                        continue
                    nt = null_taus_by_setting[sname][pid]
                    log_tau = max(nt[sk_a]["q95_abs_log_lam"], nt[sk_b]["q95_abs_log_lam"])
                    ll = sol["log_lam"]
                    mu = sol["mu"]
                    nu = 1.0 - mu
                    w_tot = sol["w_tot"]
                    QR = sol["QR"]
                    w_sum = float(w_tot.sum().item())

                    m_shared = ll.abs() <= log_tau
                    m_a_priv = ll > log_tau
                    m_b_priv = ll < -log_tau

                    i1_sh = float(w_tot[m_shared].sum().item()) / max(w_sum, 1e-30)
                    i1_ap = float(w_tot[m_a_priv].sum().item()) / max(w_sum, 1e-30)
                    i1_bp = float(w_tot[m_b_priv].sum().item()) / max(w_sum, 1e-30)

                    if sname == settings[0][0]:
                        ll_np = ll.cpu().numpy()
                        wt_np = (w_tot / max(w_sum, 1e-30)).cpu().numpy()
                        h_ab, _ = np.histogram(ll_np, bins=hist_edges, weights=wt_np)
                        h_ba, _ = np.histogram(-ll_np, bins=hist_edges, weights=wt_np)
                        hists_s[sname][f"{sk_b}->{sk_a}"] += 0.5 * h_ab
                        hists_s[sname][f"{sk_a}->{sk_b}"] += 0.5 * h_ba

                    hb_s = half_buf_s[sname]
                    for dkey, (sh_f, ip_f, jp_f) in ((f"{sk_b}->{sk_a}", (i1_sh, i1_ap, i1_bp)), (f"{sk_a}->{sk_b}", (i1_sh, i1_bp, i1_ap))):
                        hb_s[dkey]["k"].append(sol["k"])
                        hb_s[dkey]["eps"].append(sol["eps"])
                        hb_s[dkey]["I1_shared_frac"].append(sh_f)
                        hb_s[dkey]["I1_iprivate_frac"].append(ip_f)
                        hb_s[dkey]["I1_jprivate_frac"].append(jp_f)

                    for grp in adapters_by_group:
                        for (j_sk, i_sk, j_share, m_ip, m_jp) in (
                            (sk_b, sk_a, nu, m_a_priv, m_b_priv),
                            (sk_a, sk_b, mu, m_b_priv, m_a_priv),
                        ):
                            dkey = f"{j_sk}->{i_sk}"
                            e_ji_t, e_jj_t, e_ii_t, dot_t = full_space_ad[grp][dkey]
                            mode_e_sh = mode_e_ip = mode_e_jp = mode_e_all = 0.0
                            for p_i in range(len(projs)):
                                _, aj, btbj = pt_ad[grp][j_sk][p_i]
                                aqr = aj @ QR
                                mode_en = j_share * ((btbj @ aqr) * aqr).sum(dim=0)
                                mode_e_all += float(mode_en.sum().item())
                                mode_e_sh += float(mode_en[m_shared].sum().item())
                                mode_e_ip += float(mode_en[m_ip].sum().item())
                                mode_e_jp += float(mode_en[m_jp].sum().item())
                            denom_m = max(mode_e_all, 1e-30)
                            hb_s[dkey][f"{grp}:E_ji"].append(e_ji_t)
                            hb_s[dkey][f"{grp}:E_jj"].append(e_jj_t)
                            hb_s[dkey][f"{grp}:E_ii"].append(e_ii_t)
                            hb_s[dkey][f"{grp}:dot_ij"].append(dot_t)
                            hb_s[dkey][f"{grp}:R_ji"].append(e_ji_t / max(e_jj_t, 1e-30))
                            hb_s[dkey][f"{grp}:out_cos_ij"].append(dot_t / math.sqrt(max(e_ii_t * e_ji_t, 1e-30)))
                            hb_s[dkey][f"{grp}:I2_shared"].append(mode_e_sh / denom_m)
                            hb_s[dkey][f"{grp}:I2_iprivate"].append(mode_e_ip / denom_m)
                            hb_s[dkey][f"{grp}:I2_jprivate"].append(mode_e_jp / denom_m)
                            hb_s[dkey][f"{grp}:subspace_Ejj_cov"].append(mode_e_all / max(e_jj_t, 1e-30))

            for sname, _, _ in settings:
                nt = null_taus_by_setting[sname][pid]
                log_tau = max(nt[sk_a]["q95_abs_log_lam"], nt[sk_b]["q95_abs_log_lam"])
                tau = math.exp(log_tau)
                for dkey in (f"{sk_b}->{sk_a}", f"{sk_a}->{sk_b}"):
                    hb = half_buf_s[sname][dkey]
                    rec = {
                        "k": round(float(np.mean(hb["k"])), 2) if hb["k"] else 0,
                        "tau": round(tau, 5), "log_tau": round(log_tau, 5),
                        "eps": float(np.mean(hb["eps"])) if hb["eps"] else 0.0,
                        "I1_shared_frac": round(float(np.mean(hb["I1_shared_frac"])), 6) if hb["I1_shared_frac"] else None,
                        "I1_iprivate_frac": round(float(np.mean(hb["I1_iprivate_frac"])), 6) if hb["I1_iprivate_frac"] else None,
                        "I1_jprivate_frac": round(float(np.mean(hb["I1_jprivate_frac"])), 6) if hb["I1_jprivate_frac"] else None,
                    }
                    if sname == settings[0][0]:
                        rec["I1_loglam_hist24"] = [round(float(x), 5) for x in hists_s[sname][dkey].tolist()]
                    for grp in adapters_by_group:
                        rec[grp] = {
                            "E_ji": float(np.mean(hb[f"{grp}:E_ji"])),
                            "E_jj": float(np.mean(hb[f"{grp}:E_jj"])),
                            "E_ii": float(np.mean(hb[f"{grp}:E_ii"])),
                            "dot_ij": float(np.mean(hb[f"{grp}:dot_ij"])),
                            "R_ji": round(float(np.mean(hb[f"{grp}:R_ji"])), 6),
                            "out_cos_ij": round(float(np.mean(hb[f"{grp}:out_cos_ij"])), 6),
                            "I2_shared": round(float(np.mean(hb[f"{grp}:I2_shared"])), 6),
                            "I2_iprivate": round(float(np.mean(hb[f"{grp}:I2_iprivate"])), 6),
                            "I2_jprivate": round(float(np.mean(hb[f"{grp}:I2_jprivate"])), 6),
                            "subspace_Ejj_cov": round(float(np.mean(hb[f"{grp}:subspace_Ejj_cov"])), 5),
                        }
                    pt_pairs_by_s[sname][dkey] = rec

        for sname, _, _ in settings:
            point_results_by_s[sname][pid] = {
                "layer": pt["layer"], "layer_type": pt["layer_type"], "point_type": pt["point_type"],
                "d_in": d_in, "n_dropped_massive_dims": len(dd), "pairs": pt_pairs_by_s[sname],
            }
        if (p_idx + 1) % 32 == 0:
            print(f"    [SPECTRA] {token_key} proj={use_proj}: {p_idx+1}/{len(points)} pts ({time.time()-t0:.1f}s)", flush=True)

    # Summarize per setting
    final_by_s = {}
    for sname, eth, rsc in settings:
        pr = point_results_by_s[sname]
        summary_pairs = {}
        for j_sk, i_sk in directed_pairs:
            dkey = f"{j_sk}->{i_sk}"
            i1_vals = [pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"] for p in points if pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"] is not None]
            sp_entry = {
                "I1_shared_mean_unweighted": round(float(np.mean(i1_vals)), 6),
                "I1_shared_by_point_type": {
                    ptype: round(float(np.mean([
                        pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"]
                        for p in points if p["point_type"] == ptype and pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"] is not None
                    ])), 6)
                    for ptype in POINT_TYPES
                },
                "I1_shared_by_layer": [
                    round(float(np.mean([
                        pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"]
                        for p in points if p["layer"] == L and pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"] is not None
                    ])), 6)
                    for L in range(32)
                ],
            }
            for grp in adapters_by_group:
                e_jj_sum = sum(pr[p["pid"]]["pairs"][dkey][grp]["E_jj"] for p in points)
                e_ji_sum = sum(pr[p["pid"]]["pairs"][dkey][grp]["E_ji"] for p in points)
                e_ii_sum = sum(pr[p["pid"]]["pairs"][dkey][grp]["E_ii"] for p in points)
                dot_sum = sum(pr[p["pid"]]["pairs"][dkey][grp]["dot_ij"] for p in points)
                w_denom = max(e_jj_sum, 1e-30)
                i1_w = sum(pr[p["pid"]]["pairs"][dkey]["I1_shared_frac"] * pr[p["pid"]]["pairs"][dkey][grp]["E_jj"] for p in points) / w_denom
                i2_sh_w = sum(pr[p["pid"]]["pairs"][dkey][grp]["I2_shared"] * pr[p["pid"]]["pairs"][dkey][grp]["E_jj"] for p in points) / w_denom
                i2_ip_w = sum(pr[p["pid"]]["pairs"][dkey][grp]["I2_iprivate"] * pr[p["pid"]]["pairs"][dkey][grp]["E_jj"] for p in points) / w_denom
                i2_jp_w = sum(pr[p["pid"]]["pairs"][dkey][grp]["I2_jprivate"] * pr[p["pid"]]["pairs"][dkey][grp]["E_jj"] for p in points) / w_denom
                sp_entry[grp] = {
                    "E_ji_total": round(e_ji_sum, 6), "E_jj_total": round(e_jj_sum, 6), "E_ii_total": round(e_ii_sum, 6),
                    "R_ji_total": round(e_ji_sum / w_denom, 6),
                    "out_cos_ij_global": round(dot_sum / math.sqrt(max(e_ii_sum * e_ji_sum, 1e-30)), 6),
                    "I1_shared_Ejj_weighted": round(i1_w, 6),
                    "I2_shared_Ejj_weighted": round(i2_sh_w, 6),
                    "I2_iprivate_Ejj_weighted": round(i2_ip_w, 6),
                    "I2_jprivate_Ejj_weighted": round(i2_jp_w, 6),
                    "I2_leak_band_sum": round(i2_sh_w + i2_ip_w, 6),
                }
            summary_pairs[dkey] = sp_entry

        final_by_s[sname] = {
            "energy_thresh": eth, "ridge_scale": rsc, "use_massive_act_proj": use_proj,
            "token_key": token_key, "hist_edges": hist_edges.tolist(),
            "summary_pairs": summary_pairs, "points": pr,
        }
    return final_by_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--down-chunk-layers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    STEP0_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    special_ids = {
        "im_start": tokenizer.encode("<|im_start|>", add_special_tokens=False)[0],
        "im_end": tokenizer.encode("<|im_end|>", add_special_tokens=False)[0],
        "nl": tokenizer.encode("\n", add_special_tokens=False)[0],
        "user": tokenizer.encode("user", add_special_tokens=False)[0],
        "system": tokenizer.encode("system", add_special_tokens=False)[0],
        "assistant": tokenizer.encode("assistant", add_special_tokens=False)[0],
    }
    bos_id = tokenizer.bos_token_id
    print(f"[T2] Special token IDs: {special_ids} bos={bos_id}", flush=True)

    train_recs, train_info, val_recs, val_info = {}, {}, {}, {}
    for sk in SKILLS:
        train_recs[sk], train_info[sk] = sample_and_split_skill(sk, "train", args.n_train, args.max_len, special_ids)
        val_recs[sk], val_info[sk] = sample_and_split_skill(sk, "validation", args.n_val, args.max_len, special_ids)
        print(f"[T2][SAMPLE] {sk:12s} train={train_info[sk]['strata_counts']} val={val_info[sk]['strata_counts']}", flush=True)

    adapters_by_group = {
        "sft": {sk: lora.load_factors(SFT_SINGLE_DIRS[sk]) for sk in SKILLS},
        "r2a": {sk: lora.load_factors(R2A_SINGLE_DIRS[sk]) for sk in SKILLS},
    }
    factor_keys = lora.same_modules(list(adapters_by_group["sft"].values()))

    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
    )
    base_model.eval()
    base_model.config.use_cache = False
    points, _ = build_point_map(base_model, factor_keys)
    print(f"[T2] Built {len(points)} measurement points covering {len(factor_keys)} LoRA modules.", flush=True)

    # ---- Perspective (a): Frozen Base ----
    base_covs_train, base_sink_train, base_covs_val, base_sink_val = {}, {}, {}, {}
    for sk in SKILLS:
        ts = time.time()
        base_covs_train[sk], base_sink_train[sk] = collect_covariances_for_skill(
            base_model, points, train_recs[sk], device, bos_id, args.batch_size, args.down_chunk_layers
        )
        base_covs_val[sk], base_sink_val[sk] = collect_covariances_for_skill(
            base_model, points, val_recs[sk], device, bos_id, args.batch_size, args.down_chunk_layers
        )
        print(f"[T2][BASE] skill={sk:12s} done in {time.time()-ts:.1f}s | sink={base_sink_train[sk]}", flush=True)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    massive_dims_base, max_ratios_base = {}, {}
    for pt in points:
        dd, rat = detect_massive_dims([base_covs_train[sk][pt["pid"]]["max_abs"] for sk in SKILLS], mult=100.0)
        massive_dims_base[pt["pid"]] = dd
        max_ratios_base[pt["pid"]] = rat
    n_mass_base = sum(1 for v in massive_dims_base.values() if v)
    print(f"[T2][BASE] Massive dims (>100x med): {n_mass_base}/{len(points)} pts | max ratio across layers={max(max_ratios_base.values()):.2f}x", flush=True)

    base_settings = [
        ("main", 0.99, 1e-3),
        ("eps_1e-4_e99", 0.99, 1e-4),
        ("eps_1e-2_e99", 0.99, 1e-2),
        ("eps_1e-3_e95", 0.95, 1e-3),
    ]
    prim_only = [("main", 0.99, 1e-3)]

    null_base_main_all = compute_null_taus_multi(base_covs_train, points, massive_dims_base, "cov_main", device, base_settings, True)
    spec_base_main_all = compute_pair_metrics_multi(base_covs_train, points, massive_dims_base, null_base_main_all, adapters_by_group, "cov_main", device, base_settings, True)

    if n_mass_base > 0:
        null_base_unproj = compute_null_taus_multi(base_covs_train, points, massive_dims_base, "cov_main", device, prim_only, False)["main"]
        spec_base_unproj = compute_pair_metrics_multi(base_covs_train, points, massive_dims_base, {"main": null_base_unproj}, adapters_by_group, "cov_main", device, prim_only, False)["main"]
    else:
        print("    [EXACT REUSE] 0 massive dims detected on base -> train_main_unproj == train_main_proj identically.", flush=True)
        null_base_unproj = null_base_main_all["main"]
        spec_base_unproj = {**spec_base_main_all["main"], "use_massive_act_proj": False}

    null_base_tmpl = compute_null_taus_multi(base_covs_train, points, massive_dims_base, "cov_tmpl", device, prim_only, True)["main"]
    spec_base_tmpl = compute_pair_metrics_multi(base_covs_train, points, massive_dims_base, {"main": null_base_tmpl}, adapters_by_group, "cov_tmpl", device, prim_only, True)["main"]

    null_base_val = compute_null_taus_multi(base_covs_val, points, massive_dims_base, "cov_main", device, prim_only, True)["main"]
    spec_base_val = compute_pair_metrics_multi(base_covs_val, points, massive_dims_base, {"main": null_base_val}, adapters_by_group, "cov_main", device, prim_only, True)["main"]

    sensitivity = {
        sname: {"energy_thresh": eth, "ridge_scale": rsc, "summary_pairs": spec_base_main_all[sname]["summary_pairs"]}
        for sname, eth, rsc in base_settings[1:]
    }

    del base_covs_train, base_covs_val
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Perspective (b): Receiver (SFT & r2a) ----
    recv_results, recv_nulls, recv_massive, recv_ratios = {}, {}, {}, {}
    for grp, ad_dirs in (("sft", SFT_SINGLE_DIRS), ("r2a", R2A_SINGLE_DIRS)):
        print(f"[T2][RECV:{grp}] Collecting receiver covariances for 4 single adapters...", flush=True)
        rcovs_tr, rcovs_va = {}, {}
        for sk in SKILLS:
            ts = time.time()
            bm = AutoModelForImageTextToText.from_pretrained(
                BASE_MODEL, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
            )
            bm.eval()
            bm.config.use_cache = False
            pm = PeftModel.from_pretrained(bm, str(ad_dirs[sk]), is_trainable=False)
            pm.to(dtype=torch.bfloat16)
            pm.eval()
            rcovs_tr[sk], _ = collect_covariances_for_skill(pm, points, train_recs[sk], device, bos_id, args.batch_size, args.down_chunk_layers)
            rcovs_va[sk], _ = collect_covariances_for_skill(pm, points, val_recs[sk], device, bos_id, args.batch_size, args.down_chunk_layers)
            del pm, bm
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[T2][RECV:{grp}] skill={sk:12s} done in {time.time()-ts:.1f}s", flush=True)

        md_grp, rat_grp = {}, {}
        for pt in points:
            dd, rat = detect_massive_dims([rcovs_tr[sk][pt["pid"]]["max_abs"] for sk in SKILLS], mult=100.0)
            md_grp[pt["pid"]] = dd
            rat_grp[pt["pid"]] = rat
        recv_massive[grp] = md_grp
        recv_ratios[grp] = rat_grp
        n_mg = sum(1 for v in md_grp.values() if v)
        print(f"[T2][RECV:{grp}] Massive dims (>100x med): {n_mg}/{len(points)} pts | max ratio={max(rat_grp.values()):.2f}x", flush=True)

        sg_ad = {grp: adapters_by_group[grp]}
        n_tr_p = compute_null_taus_multi(rcovs_tr, points, md_grp, "cov_main", device, prim_only, True)["main"]
        sp_tr_p = compute_pair_metrics_multi(rcovs_tr, points, md_grp, {"main": n_tr_p}, sg_ad, "cov_main", device, prim_only, True)["main"]
        if n_mg > 0:
            n_tr_u = compute_null_taus_multi(rcovs_tr, points, md_grp, "cov_main", device, prim_only, False)["main"]
            sp_tr_u = compute_pair_metrics_multi(rcovs_tr, points, md_grp, {"main": n_tr_u}, sg_ad, "cov_main", device, prim_only, False)["main"]
        else:
            n_tr_u = n_tr_p
            sp_tr_u = {**sp_tr_p, "use_massive_act_proj": False}
        n_tr_t = compute_null_taus_multi(rcovs_tr, points, md_grp, "cov_tmpl", device, prim_only, True)["main"]
        sp_tr_t = compute_pair_metrics_multi(rcovs_tr, points, md_grp, {"main": n_tr_t}, sg_ad, "cov_tmpl", device, prim_only, True)["main"]
        n_va_p = compute_null_taus_multi(rcovs_va, points, md_grp, "cov_main", device, prim_only, True)["main"]
        sp_va_p = compute_pair_metrics_multi(rcovs_va, points, md_grp, {"main": n_va_p}, sg_ad, "cov_main", device, prim_only, True)["main"]

        recv_nulls[grp] = {"train_main_proj": n_tr_p, "train_main_unproj": n_tr_u, "train_tmpl_proj": n_tr_t, "val_main_proj": n_va_p}
        recv_results[grp] = {"train_main_proj": sp_tr_p, "train_main_unproj": sp_tr_u, "train_tmpl_proj": sp_tr_t, "val_main_proj": sp_va_p}
        del rcovs_tr, rcovs_va
        gc.collect()
        torch.cuda.empty_cache()

    def slim_points(spec: dict) -> dict:
        out = {k: v for k, v in spec.items() if k != "points"}
        out["points"] = {
            pid: {
                **{k: v for k, v in pval.items() if k != "pairs"},
                "pairs": {dk: {k: v for k, v in dv.items() if k != "I1_loglam_hist24"} for dk, dv in pval["pairs"].items()},
            }
            for pid, pval in spec["points"].items()
        }
        return out

    null_doc = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "config": vars(args),
        "points_meta": points,
        "massive_activation_dims_100x_median": {
            "frozen_base": {k: v for k, v in massive_dims_base.items() if v},
            "recv_sft": {k: v for k, v in recv_massive["sft"].items() if v},
            "recv_r2a": {k: v for k, v in recv_massive["r2a"].items() if v},
        },
        "max_over_median_activation_ratio_summary": {
            "frozen_base_max": max(max_ratios_base.values()),
            "frozen_base_top5": sorted(max_ratios_base.items(), key=lambda kv: -kv[1])[:5],
            "recv_sft_max": max(recv_ratios["sft"].values()),
            "recv_r2a_max": max(recv_ratios["r2a"].values()),
        },
        "base_sink_and_token_stats": {"train": base_sink_train, "val": base_sink_val},
        "null_taus": {
            "frozen_base": {
                "train_main_proj": null_base_main_all["main"],
                "train_main_unproj": null_base_unproj,
                "train_tmpl_proj": null_base_tmpl,
                "val_main_proj": null_base_val,
            },
            "receiver": recv_nulls,
        },
    }
    null_path = STEP0_DIR / "t2_null.json"
    null_path.write_text(json.dumps(null_doc, indent=2) + "\n")

    spectra_doc = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "config": {
            **vars(args),
            "memory_batching": f"Pass 0: 96 small points together; Passes 1..{math.ceil(32/args.down_chunk_layers)}: down_in in {args.down_chunk_layers}-layer chunks offloaded to CPU fp32",
            "generalized_eig_method": "Outer eigh(S_i+S_j) once in fp32 (reused across sensitivity grid) + inner k x k simultaneous diagonalization in fp64 GPU",
            "sink_drop_rule": "Drop pos 0, BOS, and pos in 1..3 with L2 norm > 5x seq median norm",
            "massive_dim_rule": "Drop dim d with max_abs_d > 100 * layer median(max_abs)",
        },
        "sampling": {"train": train_info, "val": val_info},
        "points_meta": points,
        "frozen_base": {
            "train_main_proj": spec_base_main_all["main"],
            "train_main_unproj": slim_points(spec_base_unproj),
            "train_tmpl_proj": slim_points(spec_base_tmpl),
            "val_main_proj": slim_points(spec_base_val),
            "sensitivity": sensitivity,
        },
        "receiver": {
            grp: {
                "train_main_proj": recv_results[grp]["train_main_proj"],
                "train_main_unproj": slim_points(recv_results[grp]["train_main_unproj"]),
                "train_tmpl_proj": slim_points(recv_results[grp]["train_tmpl_proj"]),
                "val_main_proj": slim_points(recv_results[grp]["val_main_proj"]),
            }
            for grp in ("sft", "r2a")
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    spec_path = STEP0_DIR / "t2_spectra.json"
    spec_path.write_text(json.dumps(spectra_doc, indent=2) + "\n")
    print(f"[T2] ALL DONE in {spectra_doc['elapsed_s']}s -> {spec_path} & {null_path}", flush=True)


if __name__ == "__main__":
    main()
