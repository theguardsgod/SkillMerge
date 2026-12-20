#!/usr/bin/env python3
"""Route 3 Stage 1: Exact Data-Conditioned Activation Interference Matrix E_ij (Qwen3.5-4B).

Computes in ONE frozen base-model forward pass over 64 validation sequences per skill (256 total):
  1. E_{ij} = E_{x ~ D_j}[ sum_l ||Delta W_i^{(l)} h_l(x)||_2^2 ]   (all-token and assistant-token)
  2. Fraction of real hidden activation energy lying inside SkillVec's common input subspace P:
     P_frac_j = E_{x ~ D_j}[ ||P_l^T h_l(x)||_2^2 / ||h_l(x)||_2^2 ]
  3. Base linear output norm reference E_{x ~ D_j}[ ||W_0^{(l)} h_l(x)||_2^2 ] (via output hook)

Compares 6 paradigms simultaneously on identical real validation batches:
  - native_s0
  - sv_qonly
  - sv_qp
  - r2a_opfrob_ma
  - r2a_postP
  - r1_flat_ma
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForImageTextToText

sys.path[:0] = ["/data/liuchenyu/SkillVec/src"]
from skillvec import common_inputs, lora, skill_vector  # noqa: E402

BASE_MODEL = "/data/liuchenyu/models/Qwen3.5-4B"
SV_WORK = Path("/data/liuchenyu/SkillVec/work")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
P_DIR = SV_WORK / "common_inputs/qwen35_4b"
TOK_ROOT = R3_WORK / "tokenized/qwen35_4b"
HN_AD = R3_WORK / "adapters/hypernet_4b"
OUT_JSON = R3_WORK / "results/stage1_activation_interference.json"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
N_PER_SKILL = 64
MAX_LEN = 1024
BATCH_SIZE = 4
PREFIX = "base_model.model."


def skill_run_dir(skill: str, seed: int) -> Path:
    if skill in ("squad", "safety"):
        return SV_WORK / f"runs/qwen35_4b/{skill}/seed{seed}"
    return R3_WORK / f"runs/qwen35_4b/{skill}/seed{seed}"


def load_val_batches(skill: str, n_samples: int = N_PER_SKILL, max_len: int = MAX_LEN):
    p = TOK_ROOT / skill / "validation.jsonl"
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids = r["input_ids"][:max_len]
        lbl = r["labels"][:max_len]
        rows.append((ids, lbl))
        if len(rows) >= n_samples:
            break
    return rows


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    directions = common_inputs.load(P_DIR)

    # Load all 6 paradigms' 4 single-skill factor sets
    native_s0 = [lora.load_factors(skill_run_dir(sk, 0)) for sk in SKILLS]
    sv_qp = [lora.load_factors(R3_WORK / "skill_vectors/qwen35_4b" / sk) for sk in SKILLS]
    sv_qonly = [skill_vector.core([lora.load_factors(skill_run_dir(sk, sd)) for sd in (0, 1, 2)], rank=16) for sk in SKILLS]
    r2a = [lora.load_factors(HN_AD / f"r2a_opfrob_ma_single_{sk}") for sk in SKILLS]
    r2a_postP = [skill_vector.remove_common_inputs(f, directions) for f in r2a]
    r1 = [lora.load_factors(HN_AD / f"r1_flat_ma_single_{sk}") for sk in SKILLS]

    paradigms: Dict[str, List[lora.Factors]] = {
        "native_s0": native_s0,
        "sv_qonly": sv_qonly,
        "sv_qp": sv_qp,
        "r2a_opfrob_ma": r2a,
        "r2a_postP": r2a_postP,
        "r1_flat_ma": r1,
    }
    keys = lora.same_modules(native_s0)

    # Precompute A_T (d_in, r) and G_B = B^T B (r, r) on GPU per module -> ultra-fast hook!
    # Also move P_l (d_in, k_p) to GPU in float32.
    print(f"[INIT] Precomputing Gram factors for {len(paradigms)} paradigms x {len(keys)} modules...", flush=True)
    mod_data = {}
    for key in keys:
        mod_name = key[len(PREFIX):] if key.startswith(PREFIX) else key
        p_t = directions[key].to(device=device, dtype=torch.float32)
        p_entries = {}
        for pname, flist in paradigms.items():
            a_ts = []
            g_bs = []
            for f in flist:
                b, a = f[key]
                bd = b.to(device=device, dtype=torch.float32)
                ad = a.to(device=device, dtype=torch.float32)
                a_ts.append(ad.T.contiguous())            # (d_in, r)
                g_bs.append((bd.T @ bd).contiguous())     # (r, r)
            p_entries[pname] = (a_ts, g_bs)
        mod_data[mod_name] = (p_t, p_entries, mod_name.rsplit(".", 1)[-1])

    print(f"[MODEL] Loading frozen base model {BASE_MODEL} on {device}...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        local_files_only=True,
    )
    model.eval()
    model.config.use_cache = False

    # Accumulators per skill j (eval dataset):
    # E_total[pname][i][j], E_asst[pname][i][j], base_out_sq[j], h_in_sq[j], h_p_sq[j]
    E_all = {p: [[0.0] * 4 for _ in range(4)] for p in paradigms}
    E_asst = {p: [[0.0] * 4 for _ in range(4)] for p in paradigms}
    E_by_proj = {p: defaultdict(lambda: [[0.0] * 4 for _ in range(4)]) for p in paradigms}
    base_out_all = [0.0] * 4
    base_out_asst = [0.0] * 4
    p_in_all = [0.0] * 4
    h_in_all = [0.0] * 4
    p_in_asst = [0.0] * 4
    h_in_asst = [0.0] * 4
    p_by_proj = defaultdict(lambda: {"p": [0.0] * 4, "h": [0.0] * 4})
    tok_all_cnt = [0] * 4
    tok_asst_cnt = [0] * 4

    state = {"j": 0, "mask_all": None, "mask_asst": None}

    def make_hook(mod_name: str):
        p_t, p_entries, proj = mod_data[mod_name]

        def hook(module, inp, out):
            x = inp[0]
            y = out[0] if isinstance(out, tuple) else out
            m_all = state["mask_all"]
            m_asst = state["mask_asst"]
            j = state["j"]

            xa = x[m_all].float()  # (N_all, d_in)
            ya = y[m_all].float()
            base_out_all[j] += float((ya * ya).sum().item())
            hx_sq = float((xa * xa).sum().item())
            hp = xa @ p_t
            hp_sq = float((hp * hp).sum().item())
            h_in_all[j] += hx_sq
            p_in_all[j] += hp_sq
            p_by_proj[proj]["h"][j] += hx_sq
            p_by_proj[proj]["p"][j] += hp_sq

            has_asst = bool(m_asst.any().item())
            if has_asst:
                xs = x[m_asst].float()
                ys = y[m_asst].float()
                base_out_asst[j] += float((ys * ys).sum().item())
                h_in_asst[j] += float((xs * xs).sum().item())
                hps = xs @ p_t
                p_in_asst[j] += float((hps * hps).sum().item())

            for pname, (a_ts, g_bs) in p_entries.items():
                for i in range(4):
                    za = xa @ a_ts[i]  # (N_all, r)
                    e_val = float(((za.T @ za) * g_bs[i]).sum().item())
                    E_all[pname][i][j] += e_val
                    E_by_proj[pname][proj][i][j] += e_val
                    if has_asst:
                        zs = xs @ a_ts[i]
                        E_asst[pname][i][j] += float(((zs.T @ zs) * g_bs[i]).sum().item())

        return hook

    handles = []
    for mod_name in mod_data:
        submod = model.get_submodule(mod_name)
        handles.append(submod.register_forward_hook(make_hook(mod_name)))
    assert len(handles) == 248, f"Expected 248 hooks, got {len(handles)}"

    pad_id = 0
    for j, sk in enumerate(SKILLS):
        rows = load_val_batches(sk)
        state["j"] = j
        t_sk = time.time()
        for start in range(0, len(rows), BATCH_SIZE):
            chunk = rows[start : start + BATCH_SIZE]
            max_l = max(len(ids) for ids, _ in chunk)
            max_l = ((max_l + 7) // 8) * 8
            bsz = len(chunk)
            input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            asst_mask = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
            for bi, (ids, lbl) in enumerate(chunk):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[bi, :L] = 1
                asst_mask[bi, :L] = torch.tensor([y != -100 for y in lbl], dtype=torch.bool, device=device)
            state["mask_all"] = attn_mask.bool()
            state["mask_asst"] = asst_mask
            tok_all_cnt[j] += int(attn_mask.sum().item())
            tok_asst_cnt[j] += int(asst_mask.sum().item())
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, logits_to_keep=1)
        print(
            f"[EVAL] skill={sk:12s} n={len(rows)} tok_all={tok_all_cnt[j]} tok_asst={tok_asst_cnt[j]} "
            f"P_frac_all={100.0*p_in_all[j]/max(h_in_all[j],1e-12):.2f}% "
            f"P_frac_asst={100.0*p_in_asst[j]/max(h_in_asst[j],1e-12):.2f}% ({time.time()-t_sk:.1f}s)",
            flush=True,
        )

    for h in handles:
        h.remove()

    # Build normalized reports (per-token E_ij, relative to base output energy, and offdiag/diag ratio)
    def summarize_matrix(E_mat, tok_cnt, base_sq):
        per_tok = [[E_mat[i][j] / max(tok_cnt[j], 1) for j in range(4)] for i in range(4)]
        rel_base_pct = [[100.0 * E_mat[i][j] / max(base_sq[j], 1e-30) for j in range(4)] for i in range(4)]
        # Off-diagonal vs diagonal ratio on each dataset j: mean_{i!=j} E_ij / E_jj
        off_over_self = {}
        for j in range(4):
            off = sum(per_tok[i][j] for i in range(4) if i != j) / 3.0
            off_over_self[SKILLS[j]] = round(off / max(per_tok[j][j], 1e-30), 4)
        mean_diag = sum(per_tok[i][i] for i in range(4)) / 4.0
        mean_off = sum(per_tok[i][j] for i in range(4) for j in range(4) if i != j) / 12.0
        return {
            "per_token_energy": {SKILLS[i]: {SKILLS[j]: round(per_tok[i][j], 4) for j in range(4)} for i in range(4)},
            "rel_to_base_pct": {SKILLS[i]: {SKILLS[j]: round(rel_base_pct[i][j], 5) for j in range(4)} for i in range(4)},
            "offdiag_over_diag_by_eval": off_over_self,
            "mean_diag_per_tok": round(mean_diag, 4),
            "mean_offdiag_per_tok": round(mean_off, 4),
            "global_offdiag_over_diag": round(mean_off / max(mean_diag, 1e-30), 4),
        }

    out = {
        "skills": SKILLS,
        "n_per_skill": N_PER_SKILL,
        "tok_all": {SKILLS[j]: tok_all_cnt[j] for j in range(4)},
        "tok_asst": {SKILLS[j]: tok_asst_cnt[j] for j in range(4)},
        "p_subspace_activation_fraction_pct": {
            "all_tokens": {SKILLS[j]: round(100.0 * p_in_all[j] / max(h_in_all[j], 1e-30), 2) for j in range(4)},
            "assistant_tokens": {SKILLS[j]: round(100.0 * p_in_asst[j] / max(h_in_asst[j], 1e-30), 2) for j in range(4)},
            "by_proj_all_tokens": {
                proj: {SKILLS[j]: round(100.0 * d["p"][j] / max(d["h"][j], 1e-30), 2) for j in range(4)}
                for proj, d in sorted(p_by_proj.items())
            },
        },
        "interference_all_tokens": {p: summarize_matrix(E_all[p], tok_all_cnt, base_out_all) for p in paradigms},
        "interference_assistant_tokens": {p: summarize_matrix(E_asst[p], tok_asst_cnt, base_out_asst) for p in paradigms},
        "elapsed_s": round(time.time() - t0, 1),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    print("\n=== ACTIVATION INTERFERENCE SUMMARY (ALL TOKENS) ===", flush=True)
    for p in ("native_s0", "sv_qonly", "sv_qp", "r2a_opfrob_ma", "r2a_postP", "r1_flat_ma"):
        s = out["interference_all_tokens"][p]
        print(
            f"{p:15s} | diag={s['mean_diag_per_tok']:8.3f} | off={s['mean_offdiag_per_tok']:8.3f} | "
            f"off/diag={s['global_offdiag_over_diag']:.4f} | on_ifeval={s['offdiag_over_diag_by_eval']['ifeval']:.4f} "
            f"on_safety={s['offdiag_over_diag_by_eval']['safety']:.4f}",
            flush=True,
        )
    print(f"[DONE] Saved {OUT_JSON} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
