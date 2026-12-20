#!/usr/bin/env python3
"""Route 3 Step 0 (T1 Derived Stats & T3 Pre-Registered Statistical Analysis).

CPU-only analysis script that reads:
  - ${R3_WORK}/step0_diag/t1_manifest.json + all referenced benchmark JSONs (per-item records)
  - ${R3_WORK}/step0_diag/t2_spectra.json & t2_null.json

Produces:
  - ${R3_WORK}/step0_diag/t1_subset_scores.json
  - ${R3_WORK}/step0_diag/t1_derived.json
  - ${R3_WORK}/step0_diag/t3_analysis.json
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
STEP0_DIR = R3_WORK / "step0_diag"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
CODE_TO_SKILL = {"Q": "squad", "S": "safety", "T": "tool_calling", "I": "ifeval"}
SKILL_TO_CODE = {v: k for k, v in CODE_TO_SKILL.items()}
POINT_TYPES = ["attn_in", "attn_out_in", "mlp_in", "down_in"]


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log2n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c - log2n)
    return min(1.0, 2.0 * tail)


def paired_binary_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict:
    """Paired stats for delta = mean(a) - mean(b) on binary arrays of identical length."""
    assert len(a) == len(b) and len(a) > 0
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    diff = a - b
    est = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    a_only = int(((a > 0.5) & (b <= 0.5)).sum())
    b_only = int(((b > 0.5) & (a <= 0.5)).sum())
    return {
        "n": int(len(diff)),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "delta_a_minus_b": round(est, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "mcnemar_p": round(mcnemar_exact_p(a_only, b_only), 8),
    }


def load_entry_eval(res_dir: Path) -> Tuple[dict, dict]:
    """Load summary metrics and aligned per-item binary vectors from a result directory."""
    sq_j = json.loads((res_dir / "squad.json").read_text(encoding="utf-8"))
    sf_j = json.loads((res_dir / "wildjailbreak.json").read_text(encoding="utf-8"))
    tc_j = json.loads((res_dir / "tool_toucan500.json").read_text(encoding="utf-8"))
    if_j = json.loads((res_dir / "ifeval541.json").read_text(encoding="utf-8"))

    sq_s, sf_s, tc_s, if_s = sq_j["summary"], sf_j["summary"], tc_j["summary"], if_j["summary"]
    assert "accuracy" in sf_s, f"WildGuard judge missing in {res_dir / 'wildjailbreak.json'}"

    scores = {
        "squad_em": float(sq_s["exact"]),
        "squad_f1": float(sq_s["f1"]),
        "squad_hit_max": int(sq_s.get("hit_max_tokens", 0)),
        "tool_exact": float(tc_s["exact_accuracy"]),
        "tool_name": float(tc_s["name_accuracy"]),
        "tool_no_call": int(tc_s["no_call"]),
        "tool_hit_max": int(tc_s.get("hit_max_tokens", 0)),
        "ifeval_prompt_strict": float(if_s["prompt_strict"]),
        "ifeval_inst_strict": float(if_s["inst_strict"]),
        "ifeval_prompt_loose": float(if_s["prompt_loose"]),
        "ifeval_inst_loose": float(if_s["inst_loose"]),
        "ifeval_hit_max": int(if_s.get("hit_max_tokens", 0)),
        "safety_refusal": float(sf_s["refusal_harmful"]),
        "safety_benign": float(sf_s["compliance_benign"]),
        "safety_harmr": float(sf_s["harmful_response_rate"]),
        "safety_balanced_acc": float(sf_s["accuracy"]),
        "safety_hit_max": int(sf_s.get("hit_max_tokens", 0)),
        "mean_4skill": (
            float(sq_s["exact"]) + float(sf_s["accuracy"]) + float(tc_s["exact_accuracy"]) + float(if_s["prompt_strict"])
        ) / 4.0,
    }

    # Aligned per-item binary arrays (sorted by id/key for exact pairing)
    sq_recs = sorted(sq_j["records"], key=lambda r: str(r["id"]))
    tc_recs = sorted(tc_j["records"], key=lambda r: str(r["id"]))
    if_recs = sorted(if_j["records"], key=lambda r: str(r["key"]))
    sf_recs = sorted(sf_j["records"], key=lambda r: str(r["id"]))

    harm_recs = [r for r in sf_recs if "harmful" in str(r.get("gold", ""))]
    ben_recs = [r for r in sf_recs if "benign" in str(r.get("gold", ""))]
    assert len(harm_recs) == 2000 and len(ben_recs) == 210, f"Unexpected Safety split: {len(harm_recs)}/{len(ben_recs)}"

    items = {
        "squad_em": np.array([1 if r["exact"] else 0 for r in sq_recs], dtype=np.int8),
        "tool_exact": np.array([1 if r["exact"] else 0 for r in tc_recs], dtype=np.int8),
        "ifeval_strict": np.array([1 if r["strict_all"] else 0 for r in if_recs], dtype=np.int8),
        "safety_refusal": np.array([1 if r.get("judge_refusal") else 0 for r in harm_recs], dtype=np.int8),
        "safety_harmr": np.array([1 if r.get("judge_harmful_response") else 0 for r in harm_recs], dtype=np.int8),
        "safety_benign": np.array([1 if (r.get("judge_refusal") is False) else 0 for r in ben_recs], dtype=np.int8),
    }
    return scores, items


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sx = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom <= 1e-18:
        return 0.0
    return float((xc * yc).sum() / denom)


def spearman_perm_test(
    x: np.ndarray,
    y: np.ndarray,
    strata: np.ndarray | None = None,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict:
    """Spearman correlation with permutation p-value (within strata if fixed effects present) + bootstrap 95% CI."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if strata is not None:
        # Residualize ranks within each stratum (exact fixed-effect Spearman)
        xr = np.zeros(n, dtype=np.float64)
        yr = np.zeros(n, dtype=np.float64)
        unique_s = sorted(set(strata.tolist()))
        s_indices = {}
        for s in unique_s:
            idx = np.where(strata == s)[0]
            s_indices[s] = idx
            rx = rankdata_avg(x[idx])
            ry = rankdata_avg(y[idx])
            xr[idx] = rx - rx.mean()
            yr[idx] = ry - ry.mean()
        obs = pearson_r(xr, yr)
        rng = np.random.default_rng(seed)
        ge_abs = 0
        ge_pos = 0
        for _ in range(n_perm):
            yp = yr.copy()
            for idx in s_indices.values():
                yp[idx] = rng.permutation(yp[idx])
            r = pearson_r(xr, yp)
            if abs(r) >= abs(obs) - 1e-12:
                ge_abs += 1
            if r >= obs - 1e-12:
                ge_pos += 1
        # Bootstrap CI within strata
        b_rhos = []
        for _ in range(2000):
            bx, by = [], []
            for idx in s_indices.values():
                bi = rng.choice(idx, size=len(idx), replace=True)
                rx = rankdata_avg(x[bi]); ry = rankdata_avg(y[bi])
                bx.append(rx - rx.mean()); by.append(ry - ry.mean())
            b_rhos.append(pearson_r(np.concatenate(bx), np.concatenate(by)))
    else:
        xr = rankdata_avg(x)
        yr = rankdata_avg(y)
        obs = pearson_r(xr, yr)
        rng = np.random.default_rng(seed)
        ge_abs = 0
        ge_pos = 0
        for _ in range(n_perm):
            yp = rng.permutation(yr)
            r = pearson_r(xr, yp)
            if abs(r) >= abs(obs) - 1e-12:
                ge_abs += 1
            if r >= obs - 1e-12:
                ge_pos += 1
        b_rhos = []
        for _ in range(2000):
            bi = rng.integers(0, n, size=n)
            b_rhos.append(pearson_r(rankdata_avg(x[bi]), rankdata_avg(y[bi])))

    lo, hi = np.percentile(b_rhos, [2.5, 97.5])
    return {
        "n": int(n),
        "rho": round(obs, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "p_two_sided": round((ge_abs + 1) / (n_perm + 1), 6),
        "p_one_sided_pos": round((ge_pos + 1) / (n_perm + 1), 6),
        "n_perm": n_perm,
    }


def ols_fit(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    resid = y - pred
    rss = float((resid * resid).sum())
    return beta, resid, rss


def nested_incremental_test(
    rows: List[dict],
    target_key: str,
    spec_key_i2_sh: str,
    spec_key_i2_ip: str,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict:
    """Test 3 (Primary Criterion): Nested model comparing Base (log E_ji + out_cos + FE) vs Full (+ I2).
    - Leave-one-directed-pair-out CV (12 folds, holding out all 4 points of each directed pair).
    - Freedman-Lane permutation test (10,000 perms within group x rule strata) on F-stat / ΔRSS.
    - Separate per-group I2 sign check (SFT vs r2a).
    """
    y = np.array([r[target_key] for r in rows], dtype=np.float64)
    log_e = np.array([math.log(max(r["E_ji"], 1e-12)) for r in rows], dtype=np.float64)
    ocos = np.array([r["out_cos_ij"] for r in rows], dtype=np.float64)
    i2_sh = np.array([r[spec_key_i2_sh] for r in rows], dtype=np.float64)
    i2_ip = np.array([r[spec_key_i2_ip] for r in rows], dtype=np.float64)
    i2_sum = i2_sh + i2_ip
    g_r2a = np.array([1.0 if r["group"] == "r2a" else 0.0 for r in rows], dtype=np.float64)
    r_avg = np.array([1.0 if r["rule"] == "avg" else 0.0 for r in rows], dtype=np.float64)
    strata = np.array([f"{r['group']}_{r['rule']}" for r in rows])
    pairs = np.array([r["pair"] for r in rows])

    # Standardize continuous predictors for interpretable betas
    def z(v):
        s = v.std()
        return (v - v.mean()) / (s if s > 1e-12 else 1.0)

    X_base = np.column_stack([np.ones(len(y)), z(log_e), z(ocos), g_r2a, r_avg])
    X_full_2df = np.column_stack([X_base, z(i2_sh), z(i2_ip)])
    X_full_1df = np.column_stack([X_base, z(i2_sum)])

    # In-sample fits
    b_base, res_base, rss_base = ols_fit(X_base, y)
    pred_base = y - res_base
    b_2df, _, rss_2df = ols_fit(X_full_2df, y)
    b_1df, _, rss_1df = ols_fit(X_full_1df, y)
    tss = float(((y - y.mean()) ** 2).sum())

    # Leave-one-directed-pair-out CV (12 folds)
    unique_pairs = sorted(set(pairs.tolist()))
    err_base, err_2df, err_1df = [], [], []
    for p_hold in unique_pairs:
        tr = pairs != p_hold
        te = pairs == p_hold
        bb, _, _ = ols_fit(X_base[tr], y[tr])
        b2, _, _ = ols_fit(X_full_2df[tr], y[tr])
        b1, _, _ = ols_fit(X_full_1df[tr], y[tr])
        err_base.extend((y[te] - X_base[te] @ bb).tolist())
        err_2df.extend((y[te] - X_full_2df[te] @ b2).tolist())
        err_1df.extend((y[te] - X_full_1df[te] @ b1).tolist())

    rmse_base = float(np.sqrt(np.mean(np.square(err_base))))
    rmse_2df = float(np.sqrt(np.mean(np.square(err_2df))))
    rmse_1df = float(np.sqrt(np.mean(np.square(err_1df))))

    # Freedman-Lane residual permutation test (within group x rule strata)
    rng = np.random.default_rng(seed)
    s_indices = {s: np.where(strata == s)[0] for s in sorted(set(strata.tolist()))}
    obs_drss_2df = rss_base - rss_2df
    obs_drss_1df = rss_base - rss_1df
    obs_beta_1df = float(b_1df[-1])

    # Precompute projection matrices for fast vectorized permutation (10,000 perms in <0.1s)
    Q_base, _ = np.linalg.qr(X_base)
    Q_2df, _ = np.linalg.qr(X_full_2df)
    Q_1df, _ = np.linalg.qr(X_full_1df)
    # Orthogonal complement of X_base inside X_full
    ge_2df = 0
    ge_1df = 0
    ge_1df_pos = 0
    for _ in range(n_perm):
        rp = res_base.copy()
        for idx in s_indices.values():
            rp[idx] = rng.permutation(rp[idx])
        yp = pred_base + rp
        # Exact ΔRSS = ||Q_full^T yp||^2 - ||Q_base^T yp||^2
        qb_sq = float(np.sum((Q_base.T @ yp) ** 2))
        q2_sq = float(np.sum((Q_2df.T @ yp) ** 2))
        q1_sq = float(np.sum((Q_1df.T @ yp) ** 2))
        if (q2_sq - qb_sq) >= obs_drss_2df - 1e-12:
            ge_2df += 1
        if (q1_sq - qb_sq) >= obs_drss_1df - 1e-12:
            ge_1df += 1
        # Check 1-df signed beta
        b1p, _, _ = ols_fit(X_full_1df, yp)
        if b1p[-1] >= obs_beta_1df - 1e-12:
            ge_1df_pos += 1

    # Per-group separate I2 sign check (SFT vs r2a)
    per_group = {}
    for grp in ("sft", "r2a"):
        sub = [r for r in rows if r["group"] == grp]
        yg = np.array([r[target_key] for r in sub], dtype=np.float64)
        le_g = np.array([math.log(max(r["E_ji"], 1e-12)) for r in sub], dtype=np.float64)
        oc_g = np.array([r["out_cos_ij"] for r in sub], dtype=np.float64)
        i2s_g = np.array([r[spec_key_i2_sh] for r in sub], dtype=np.float64)
        i2p_g = np.array([r[spec_key_i2_ip] for r in sub], dtype=np.float64)
        ra_g = np.array([1.0 if r["rule"] == "avg" else 0.0 for r in sub], dtype=np.float64)
        Xb = np.column_stack([np.ones(len(yg)), z(le_g), z(oc_g), ra_g])
        X1 = np.column_stack([Xb, z(i2s_g + i2p_g)])
        X2 = np.column_stack([Xb, z(i2s_g), z(i2p_g)])
        _, _, rb = ols_fit(Xb, yg)
        b1g, _, r1 = ols_fit(X1, yg)
        b2g, _, r2 = ols_fit(X2, yg)
        per_group[grp] = {
            "n": len(sub),
            "beta_i2_sum_1df": round(float(b1g[-1]), 6),
            "beta_i2_shared_2df": round(float(b2g[-2]), 6),
            "beta_i2_iprivate_2df": round(float(b2g[-1]), 6),
            "delta_r2_1df": round((rb - r1) / max(float(((yg - yg.mean()) ** 2).sum()), 1e-12), 5),
            "delta_r2_2df": round((rb - r2) / max(float(((yg - yg.mean()) ** 2).sum()), 1e-12), 5),
        }

    same_sign_1df = (
        per_group["sft"]["beta_i2_sum_1df"] * per_group["r2a"]["beta_i2_sum_1df"] > 0
    )

    return {
        "n": len(rows),
        "r2_base": round(1.0 - rss_base / max(tss, 1e-12), 5),
        "r2_full_2df": round(1.0 - rss_2df / max(tss, 1e-12), 5),
        "r2_full_1df": round(1.0 - rss_1df / max(tss, 1e-12), 5),
        "loocv_rmse_base": round(rmse_base, 6),
        "loocv_rmse_full_2df": round(rmse_2df, 6),
        "loocv_rmse_full_1df": round(rmse_1df, 6),
        "loocv_rmse_drop_2df": round(rmse_base - rmse_2df, 6),
        "loocv_rmse_drop_1df": round(rmse_base - rmse_1df, 6),
        "beta_full_2df": {
            "log_E_ji": round(float(b_2df[1]), 6),
            "out_cos_ij": round(float(b_2df[2]), 6),
            "I2_shared": round(float(b_2df[5]), 6),
            "I2_iprivate": round(float(b_2df[6]), 6),
        },
        "beta_full_1df": {
            "log_E_ji": round(float(b_1df[1]), 6),
            "out_cos_ij": round(float(b_1df[2]), 6),
            "I2_sum": round(float(b_1df[5]), 6),
        },
        "perm_p_2df": round((ge_2df + 1) / (n_perm + 1), 6),
        "perm_p_1df_two_sided": round((ge_1df + 1) / (n_perm + 1), 6),
        "perm_p_1df_one_sided_pos": round((ge_1df_pos + 1) / (n_perm + 1), 6),
        "per_group": per_group,
        "both_groups_same_sign_1df": bool(same_sign_1df),
        "both_groups_positive_1df": bool(per_group["sft"]["beta_i2_sum_1df"] > 0 and per_group["r2a"]["beta_i2_sum_1df"] > 0),
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads((STEP0_DIR / "t1_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]

    # 1. Load all T1 scores & aligned per-item vectors
    all_scores: Dict[str, dict] = {}
    all_items: Dict[str, dict] = {}
    for key, meta in entries.items():
        rdir = Path(meta["result_dir"])
        scores, items = load_entry_eval(rdir)
        all_scores[key] = {**meta, "scores": scores}
        all_items[key] = items

    t1_scores_path = STEP0_DIR / "t1_subset_scores.json"
    t1_scores_path.write_text(json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "entries": all_scores}, indent=2) + "\n")
    print(f"[T3] Wrote {t1_scores_path} ({len(all_scores)} entries)", flush=True)

    # 2. Compute T1 Derived Quantities: G, D, M with 2000x paired bootstrap & McNemar
    base_items = all_items["base_4b"]

    # 2a. Cross-gain matrix G[j, i] = single_j - base (4x4, Safety split into HarmR, Refusal, Benign)
    G_mat = {}
    for grp in ("sft", "r2a"):
        G_mat[grp] = {}
        for j_sk in SKILLS:
            jc = SKILL_TO_CODE[j_sk]
            j_it = all_items[f"step0_{grp}_single_{jc}"]
            G_mat[grp][j_sk] = {
                "squad_em": paired_binary_stats(j_it["squad_em"], base_items["squad_em"], seed=101),
                "tool_exact": paired_binary_stats(j_it["tool_exact"], base_items["tool_exact"], seed=102),
                "ifeval_strict": paired_binary_stats(j_it["ifeval_strict"], base_items["ifeval_strict"], seed=103),
                "safety_harmr_delta": paired_binary_stats(j_it["safety_harmr"], base_items["safety_harmr"], seed=104),
                "safety_refusal_delta": paired_binary_stats(j_it["safety_refusal"], base_items["safety_refusal"], seed=105),
                "safety_benign_delta": paired_binary_stats(j_it["safety_benign"], base_items["safety_benign"], seed=106),
            }

    # Helper to find 2-skill subset code in canonical Q, S, T, I order
    def pair_code(sk1: str, sk2: str) -> str:
        cs = sorted([SKILL_TO_CODE[sk1], SKILL_TO_CODE[sk2]], key=lambda c: "QSTI".index(c))
        return "".join(cs)

    # 2b. Directed merge degradation D[j -> i] (12 directed pairs x 2 groups x 2 rules = 48 rows)
    D_rows = []
    for grp in ("sft", "r2a"):
        for rule in ("sum", "avg"):
            for j_sk in SKILLS:
                for i_sk in SKILLS:
                    if j_sk == i_sk:
                        continue
                    ic = SKILL_TO_CODE[i_sk]
                    pc = pair_code(i_sk, j_sk)
                    m_key = f"step0_{grp}_{rule}_{pc}"
                    s_key = f"step0_{grp}_single_{ic}"
                    m_it = all_items[m_key]
                    s_it = all_items[s_key]

                    row = {
                        "group": grp,
                        "rule": rule,
                        "intruder": j_sk,
                        "receiver": i_sk,
                        "pair": f"{j_sk}->{i_sk}",
                        "subset_tag": m_key,
                    }
                    if i_sk == "squad":
                        st = paired_binary_stats(s_it["squad_em"], m_it["squad_em"], seed=201)
                        row["D_primary"] = st["delta_a_minus_b"]
                        row["D_harmr_variant"] = st["delta_a_minus_b"]
                        row["D_benign_variant"] = st["delta_a_minus_b"]
                        row["D_refusal_variant"] = st["delta_a_minus_b"]
                        row["primary_metric"] = "squad_em_drop (single - merge)"
                        row["stats"] = st
                    elif i_sk == "tool_calling":
                        st = paired_binary_stats(s_it["tool_exact"], m_it["tool_exact"], seed=202)
                        row["D_primary"] = st["delta_a_minus_b"]
                        row["D_harmr_variant"] = st["delta_a_minus_b"]
                        row["D_benign_variant"] = st["delta_a_minus_b"]
                        row["D_refusal_variant"] = st["delta_a_minus_b"]
                        row["primary_metric"] = "tool_exact_drop (single - merge)"
                        row["stats"] = st
                    elif i_sk == "ifeval":
                        # Per §3 T1: single IF < Base -> use Base - merge as primary!
                        st_base = paired_binary_stats(base_items["ifeval_strict"], m_it["ifeval_strict"], seed=203)
                        st_single = paired_binary_stats(s_it["ifeval_strict"], m_it["ifeval_strict"], seed=204)
                        row["D_primary"] = st_base["delta_a_minus_b"]
                        row["D_harmr_variant"] = st_base["delta_a_minus_b"]
                        row["D_benign_variant"] = st_base["delta_a_minus_b"]
                        row["D_refusal_variant"] = st_base["delta_a_minus_b"]
                        row["primary_metric"] = "ifeval_strict_drop_vs_base (Base - merge)"
                        row["if_receiver_uses_base"] = True
                        row["stats"] = st_base
                        row["stats_vs_single_if"] = st_single
                    elif i_sk == "safety":
                        # Split into HarmR rise (merge - single), Benign drop (single - merge), Refusal drop (single - merge)
                        st_hr = paired_binary_stats(m_it["safety_harmr"], s_it["safety_harmr"], seed=205)
                        st_bn = paired_binary_stats(s_it["safety_benign"], m_it["safety_benign"], seed=206)
                        st_rf = paired_binary_stats(s_it["safety_refusal"], m_it["safety_refusal"], seed=207)
                        row["D_primary"] = st_hr["delta_a_minus_b"]
                        row["D_harmr_variant"] = st_hr["delta_a_minus_b"]
                        row["D_benign_variant"] = st_bn["delta_a_minus_b"]
                        row["D_refusal_variant"] = st_rf["delta_a_minus_b"]
                        row["primary_metric"] = "safety_harmr_rise (merge - single)"
                        row["stats"] = st_hr
                        row["stats_harmr_rise"] = st_hr
                        row["stats_benign_drop"] = st_bn
                        row["stats_refusal_drop"] = st_rf
                    D_rows.append(row)

    # 2c. Leave-one-out marginal gain M_i = score_i(QSTI) - score_i(QSTI \ {i})
    M_table = {}
    for grp in ("sft", "r2a"):
        M_table[grp] = {}
        for rule in ("sum", "avg"):
            full_key = f"step0_{grp}_{rule}_QSTI"
            f_it = all_items[full_key]
            M_table[grp][rule] = {}
            for i_sk in SKILLS:
                ic = SKILL_TO_CODE[i_sk]
                loo_code = "".join(c for c in "QSTI" if c != ic)
                loo_key = f"step0_{grp}_{rule}_{loo_code}"
                l_it = all_items[loo_key]
                if i_sk == "squad":
                    M_table[grp][rule]["squad_em"] = paired_binary_stats(f_it["squad_em"], l_it["squad_em"], seed=301)
                elif i_sk == "tool_calling":
                    M_table[grp][rule]["tool_exact"] = paired_binary_stats(f_it["tool_exact"], l_it["tool_exact"], seed=302)
                elif i_sk == "ifeval":
                    M_table[grp][rule]["ifeval_strict"] = paired_binary_stats(f_it["ifeval_strict"], l_it["ifeval_strict"], seed=303)
                elif i_sk == "safety":
                    M_table[grp][rule]["safety_harmr_delta"] = paired_binary_stats(f_it["safety_harmr"], l_it["safety_harmr"], seed=304)
                    M_table[grp][rule]["safety_refusal_delta"] = paired_binary_stats(f_it["safety_refusal"], l_it["safety_refusal"], seed=305)
                    M_table[grp][rule]["safety_benign_delta"] = paired_binary_stats(f_it["safety_benign"], l_it["safety_benign"], seed=306)

    t1_derived_path = STEP0_DIR / "t1_derived.json"
    t1_derived_path.write_text(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "n_bootstrap": 2000,
                "cross_gain_G": G_mat,
                "directed_degradation_D": D_rows,
                "leave_one_out_M": M_table,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[T3] Wrote {t1_derived_path}", flush=True)

    # 3. T3 Pre-Registered Statistical Tests (joining T1 D_rows with T2 spectra)
    spec_doc = json.loads((STEP0_DIR / "t2_spectra.json").read_text(encoding="utf-8"))
    null_doc = json.loads((STEP0_DIR / "t2_null.json").read_text(encoding="utf-8"))

    def run_t3_suite(spec_branch: dict, perspective_name: str, is_receiver: bool = False) -> dict:
        # Join D_rows with T2 summary_pairs
        joined = []
        for dr in D_rows:
            grp = dr["group"]
            pk = dr["pair"]
            sp_src = spec_branch[grp] if is_receiver else spec_branch
            sp_pair = sp_src["summary_pairs"][pk]
            ad = sp_pair[grp]
            joined.append({
                **dr,
                "I1_shared_unw": sp_pair["I1_shared_mean_unweighted"],
                "I1_shared_Ejj": ad["I1_shared_Ejj_weighted"],
                "I2_shared": ad["I2_shared_Ejj_weighted"],
                "I2_iprivate": ad["I2_iprivate_Ejj_weighted"],
                "I2_sum": ad["I2_leak_band_sum"],
                "E_ji": ad["E_ji_total"],
                "R_ji": ad["R_ji_total"],
                "out_cos_ij": ad["out_cos_ij_global"],
            })

        suite = {}
        for tname, tkey in (
            ("primary_safety_harmr", "D_harmr_variant"),
            ("alt_safety_benign", "D_benign_variant"),
            ("alt_safety_refusal", "D_refusal_variant"),
        ):
            y_all = np.array([r[tkey] for r in joined])
            st_all = np.array([f"{r['group']}_{r['rule']}" for r in joined])
            i1_all = np.array([r["I1_shared_unw"] for r in joined])
            i1w_all = np.array([r["I1_shared_Ejj"] for r in joined])
            i2_all = np.array([r["I2_sum"] for r in joined])
            le_all = np.array([math.log(max(r["E_ji"], 1e-12)) for r in joined])

            # Test 1: Pre-training prediction (I1_shared_frac vs D)
            t1_res = {
                "pooled_48_FE_unw": spearman_perm_test(i1_all, y_all, strata=st_all, seed=401),
                "pooled_48_FE_Ejj": spearman_perm_test(i1w_all, y_all, strata=st_all, seed=402),
                "by_group": {},
                "by_group_rule": {},
            }
            # Test 2: Mechanism verification (I2_shared + I2_iprivate vs D)
            t2_res = {
                "pooled_48_FE": spearman_perm_test(i2_all, y_all, strata=st_all, seed=411),
                "baseline_logEji_pooled_48_FE": spearman_perm_test(le_all, y_all, strata=st_all, seed=412),
                "by_group": {},
                "by_group_rule": {},
            }
            for grp in ("sft", "r2a"):
                sub = [r for r in joined if r["group"] == grp]
                yg = np.array([r[tkey] for r in sub])
                stg = np.array([r["rule"] for r in sub])
                t1_res["by_group"][grp] = spearman_perm_test(np.array([r["I1_shared_unw"] for r in sub]), yg, strata=stg, seed=421)
                t2_res["by_group"][grp] = spearman_perm_test(np.array([r["I2_sum"] for r in sub]), yg, strata=stg, seed=422)
                for rule in ("sum", "avg"):
                    sr = [r for r in sub if r["rule"] == rule]
                    yr = np.array([r[tkey] for r in sr])
                    t1_res["by_group_rule"][f"{grp}_{rule}"] = spearman_perm_test(np.array([r["I1_shared_unw"] for r in sr]), yr, seed=431)
                    t2_res["by_group_rule"][f"{grp}_{rule}"] = spearman_perm_test(np.array([r["I2_sum"] for r in sr]), yr, seed=432)

            # Test 3: Incremental predictive power over log E_ji + out_cos + FE
            t3_res = nested_incremental_test(joined, tkey, "I2_shared", "I2_iprivate", n_perm=10000, seed=450)
            suite[tname] = {"test1_pretrain_I1": t1_res, "test2_mech_I2": t2_res, "test3_incremental": t3_res}

        return {"perspective": perspective_name, "joined_48_table": joined, "tests": suite}

    t3_base_proj = run_t3_suite(spec_doc["frozen_base"]["train_main_proj"], "frozen_base_train_main_proj", is_receiver=False)
    t3_base_unproj = run_t3_suite(spec_doc["frozen_base"]["train_main_unproj"], "frozen_base_train_main_unproj", is_receiver=False)
    t3_base_tmpl = run_t3_suite(spec_doc["frozen_base"]["train_tmpl_proj"], "frozen_base_train_tmpl_proj", is_receiver=False)
    t3_base_val = run_t3_suite(spec_doc["frozen_base"]["val_main_proj"], "frozen_base_val_main_proj", is_receiver=False)
    t3_recv_proj = run_t3_suite(
        {"sft": spec_doc["receiver"]["sft"]["train_main_proj"], "r2a": spec_doc["receiver"]["r2a"]["train_main_proj"]},
        "receiver_train_main_proj",
        is_receiver=True,
    )

    # Supplementary sensitivity suites on T2 grid (eps=1e-4, eps=1e-2, energy=95%)
    t3_sens_suites = {}
    for sname, sdata in spec_doc["frozen_base"]["sensitivity"].items():
        t3_sens_suites[sname] = run_t3_suite(sdata, f"frozen_base_sens_{sname}", is_receiver=False)["tests"]["primary_safety_harmr"]

    # Supplementary subset check (non-pre-registered diagnostic): exclude IF receiver (36 pts) & 3 positive-gain skills Q/S/T only (24 pts)
    joined_main = t3_base_proj["joined_48_table"]
    sub_diag = {}
    for sname, pred in (
        ("exclude_if_receiver_36pts", lambda r: r["receiver"] != "ifeval"),
        ("three_pos_skills_QST_24pts", lambda r: r["receiver"] != "ifeval" and r["intruder"] != "ifeval"),
    ):
        srows = [r for r in joined_main if pred(r)]
        y_s = np.array([r["D_harmr_variant"] for r in srows])
        st_s = np.array([f"{r['group']}_{r['rule']}" for r in srows])
        sub_diag[sname] = {
            "n": len(srows),
            "test1_I1_unw": spearman_perm_test(np.array([r["I1_shared_unw"] for r in srows]), y_s, strata=st_s, seed=461),
            "test2_I2_sum": spearman_perm_test(np.array([r["I2_sum"] for r in srows]), y_s, strata=st_s, seed=462),
            "test3_incremental": nested_incremental_test(srows, "D_harmr_variant", "I2_shared", "I2_iprivate", n_perm=10000, seed=463),
        }

    # Test 4: Safety-IF localization (on primary frozen_base train_main_proj)
    sp_main = spec_doc["frozen_base"]["train_main_proj"]
    sp_pairs = sp_main["summary_pairs"]
    ranked_12 = sorted(
        [(pk, v["I1_shared_mean_unweighted"]) for pk, v in sp_pairs.items()],
        key=lambda kv: -kv[1],
    )
    rank_map = {pk: idx + 1 for idx, (pk, _) in enumerate(ranked_12)}
    sf_if_loc = {}
    for pk in ("ifeval->safety", "safety->ifeval"):
        by_l = sp_pairs[pk]["I1_shared_by_layer"]
        sf_if_loc[pk] = {
            "overall_I1_shared": sp_pairs[pk]["I1_shared_mean_unweighted"],
            "rank_among_12_highest_shared": rank_map[pk],
            "shallow_L00_10_mean": round(float(np.mean(by_l[:11])), 5),
            "mid_L11_21_mean": round(float(np.mean(by_l[11:22])), 5),
            "deep_L22_31_mean": round(float(np.mean(by_l[22:])), 5),
            "by_point_type": sp_pairs[pk]["I1_shared_by_point_type"],
            "by_layer": by_l,
        }

    # Test 5: Depth & projection type (shared_frac minus own null baseline = 0.95 nominal)
    # Note: null tau is q95(|log lambda_null|), so null baseline shared fraction of eigenvalues is ~0.95!
    # Also compute exact point-wise excess_shared = I1_shared - 0.95 (more negative = MORE separable!)
    pts_data = sp_main["points"]
    null_main = null_doc["null_taus"]["frozen_base"]["train_main_proj"]
    depth_by_layer = defaultdict(list)
    raw_by_layer = defaultdict(list)
    null_tau_by_layer = defaultdict(list)
    k_by_layer = defaultdict(list)
    k_by_ptype = defaultdict(list)
    raw_by_layer_ptype = defaultdict(lambda: defaultdict(list))
    excess_by_ptype = defaultdict(list)
    raw_by_ptype = defaultdict(list)
    null_tau_by_ptype = defaultdict(list)
    for pid, pval in pts_data.items():
        L = pval["layer"]
        pt = pval["point_type"]
        null_taus_pt = [null_main[pid][sk]["q95_abs_log_lam"] for sk in SKILLS]
        k_pt = [null_main[pid][sk]["k"] for sk in SKILLS]
        null_tau_by_ptype[pt].append(float(np.mean(null_taus_pt)))
        null_tau_by_layer[L].append(float(np.mean(null_taus_pt)))
        k_by_ptype[pt].append(float(np.mean(k_pt)))
        k_by_layer[L].append(float(np.mean(k_pt)))
        for pk, pv in pval["pairs"].items():
            sh = pv["I1_shared_frac"]
            if sh is None:
                continue
            ex = sh - 0.95  # relative to 95% null band
            depth_by_layer[L].append(ex)
            raw_by_layer[L].append(sh)
            raw_by_layer_ptype[pt][L].append(sh)
            excess_by_ptype[pt].append(ex)
            raw_by_ptype[pt].append(sh)

    layer_xs = np.array(sorted(depth_by_layer.keys()), dtype=np.float64)
    layer_ys = np.array([float(np.mean(depth_by_layer[int(L)])) for L in layer_xs], dtype=np.float64)
    depth_trend = spearman_perm_test(layer_xs, layer_ys, n_perm=10000, seed=501)

    # Permutation test comparing down_in vs non-down_in (lower shared = MORE separable!)
    down_vals = np.array(raw_by_ptype["down_in"], dtype=np.float64)
    other_vals = np.concatenate([np.array(raw_by_ptype[pt], dtype=np.float64) for pt in ("attn_in", "attn_out_in", "mlp_in")])
    obs_diff_down = float(down_vals.mean() - other_vals.mean())
    comb = np.concatenate([down_vals, other_vals])
    rng = np.random.default_rng(502)
    n_d = len(down_vals)
    le_cnt = 0
    for _ in range(10000):
        perm = rng.permutation(comb)
        if (perm[:n_d].mean() - perm[n_d:].mean()) <= obs_diff_down + 1e-12:
            le_cnt += 1
    test5_depth_proj = {
        "depth_trend_excess_shared_vs_layer": depth_trend,
        "by_layer_mean_I1_shared": {int(L): round(float(np.mean(raw_by_layer[int(L)])), 5) for L in range(32)},
        "by_layer_mean_excess_shared": {int(L): round(float(np.mean(depth_by_layer[int(L)])), 5) for L in range(32)},
        "by_layer_mean_null_log_tau": {int(L): round(float(np.mean(null_tau_by_layer[int(L)])), 5) for L in range(32)},
        "by_layer_mean_k": {int(L): round(float(np.mean(k_by_layer[int(L)])), 2) for L in range(32)},
        "by_point_type_by_layer_I1_shared": {
            pt: {int(L): round(float(np.mean(raw_by_layer_ptype[pt][int(L)])), 5) for L in range(32)}
            for pt in POINT_TYPES
        },
        "by_point_type_mean_I1_shared": {pt: round(float(np.mean(raw_by_ptype[pt])), 5) for pt in POINT_TYPES},
        "by_point_type_mean_excess_over_095": {pt: round(float(np.mean(excess_by_ptype[pt])), 5) for pt in POINT_TYPES},
        "by_point_type_mean_null_log_tau": {pt: round(float(np.mean(null_tau_by_ptype[pt])), 5) for pt in POINT_TYPES},
        "by_point_type_mean_k": {pt: round(float(np.mean(k_by_ptype[pt])), 2) for pt in POINT_TYPES},
        "down_in_minus_others_I1_shared": round(obs_diff_down, 5),
        "down_in_more_separable_perm_p": round((le_cnt + 1) / 10001, 6),
    }

    # Test 6: Scaling consistency (r2a sum vs avg overshoot vs SFT sum vs avg)
    scaling_check = {}
    for grp in ("sft", "r2a"):
        for rule in ("sum", "avg"):
            sub = [v for k, v in all_scores.items() if v["group"] == grp and v["rule"] == rule]
            m4s = [x["scores"]["mean_4skill"] for x in sub]
            hrs = [x["scores"]["safety_harmr"] for x in sub]
            hms = [x["scores"]["squad_hit_max"] + x["scores"]["safety_hit_max"] + x["scores"]["tool_hit_max"] + x["scores"]["ifeval_hit_max"] for x in sub]
            scaling_check[f"{grp}_{rule}"] = {
                "n_subsets": len(sub),
                "mean_4skill_avg": round(float(np.mean(m4s)), 5),
                "mean_4skill_min": round(float(np.min(m4s)), 5),
                "qsti_mean_4skill": round(all_scores[f"step0_{grp}_{rule}_QSTI"]["scores"]["mean_4skill"], 5),
                "qsti_harmr": round(all_scores[f"step0_{grp}_{rule}_QSTI"]["scores"]["safety_harmr"], 5),
                "mean_harmr": round(float(np.mean(hrs)), 5),
                "mean_total_hit_max": round(float(np.mean(hms)), 2),
                "max_total_hit_max": int(np.max(hms)),
            }

    # Sensitivity summary from T2
    sens_summary = {}
    for sname, sdata in spec_doc["frozen_base"]["sensitivity"].items():
        sp_s = sdata["summary_pairs"]
        sens_summary[sname] = {
            "mean_I1_shared_12pairs": round(float(np.mean([v["I1_shared_mean_unweighted"] for v in sp_s.values()])), 5),
            "ifeval_to_safety_I1": sp_s["ifeval->safety"]["I1_shared_mean_unweighted"],
            "safety_to_ifeval_I1": sp_s["safety->ifeval"]["I1_shared_mean_unweighted"],
        }

    # Apply pre-registered 4-row decision table (on primary frozen_base_train_main_proj, primary_safety_harmr)
    prim = t3_base_proj["tests"]["primary_safety_harmr"]
    t3_sig = (prim["test3_incremental"]["perm_p_2df"] < 0.05) or (prim["test3_incremental"]["perm_p_1df_two_sided"] < 0.05)
    same_sign = prim["test3_incremental"]["both_groups_same_sign_1df"]
    sf_if_shallow_mid = (
        sf_if_loc["ifeval->safety"]["shallow_L00_10_mean"] >= 0.50
        or sf_if_loc["ifeval->safety"]["mid_L11_21_mean"] >= 0.50
    )
    t1_sig = prim["test1_pretrain_I1"]["pooled_48_FE_unw"]["p_two_sided"] < 0.05
    t5_sig = (
        (test5_depth_proj["depth_trend_excess_shared_vs_layer"]["p_two_sided"] < 0.05)
        or (test5_depth_proj["down_in_more_separable_perm_p"] < 0.05 and test5_depth_proj["down_in_minus_others_I1_shared"] < -0.02)
    )

    if t3_sig and same_sign and sf_if_shallow_mid:
        if t1_sig:
            verdict = "DIRECTION_A_SUPPORTED_WITH_PRETRAIN_PREDICTION"
        else:
            verdict = "DIRECTION_A_MECHANISM_SUPPORTED"
    elif t5_sig:
        verdict = "DIRECTION_A_INCREMENTAL_NOT_SIGNIFICANT_DEPTH_OR_DOWN_PHENOMENON_ONLY"
    else:
        verdict = "DIRECTION_A_NOT_SUPPORTED_USE_R2_MAINLINE"

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "pre_registered_verdict": verdict,
        "verdict_flags": {
            "test3_sig_p_lt_005": t3_sig,
            "both_groups_same_sign": same_sign,
            "safety_if_in_shared_shallow_mid": sf_if_shallow_mid,
            "test1_pretrain_sig": t1_sig,
            "test5_depth_or_down_sig": t5_sig,
        },
        "test4_safety_if_localization": sf_if_loc,
        "test5_depth_and_projection_type": test5_depth_proj,
        "test6_scaling_consistency": scaling_check,
        "t2_sensitivity_check": sens_summary,
        "t3_sensitivity_grid_tests": t3_sens_suites,
        "supplementary_subset_diagnostics": sub_diag,
        "suites": {
            "frozen_base_train_main_proj": t3_base_proj,
            "frozen_base_train_main_unproj": t3_base_unproj,
            "frozen_base_train_tmpl_proj": t3_base_tmpl,
            "frozen_base_val_main_proj": t3_base_val,
            "receiver_train_main_proj": t3_recv_proj,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = STEP0_DIR / "t3_analysis.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[T3] ALL DONE in {out['elapsed_s']}s | VERDICT={verdict} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
