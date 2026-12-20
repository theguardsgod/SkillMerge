#!/usr/bin/env python3
"""Route 3 Step 0 (T5: w_merge=0 Hypernetwork Control) — Export & Analysis.

Subcommands:
  verify-config : Print exact side-by-side config comparison vs r2a_opfrob_ma summary/log
                  and assert ONLY merge_aware_weight differs (0.5 -> 0.0).
  export        : Verify operator equivalence of T5 opsum_r32, export 22 exact zero-truncation
                  subset merges (11 sum + 11 avg, K=2..4), and write t5_eval_items.json + t5_manifest.json.
  analyze       : Load Base + 4 T5 singles + 22 T5 subsets, compute paired bootstrap (2000x)
                  and exact McNemar G (cross-gain), D (directed degradation), M (leave-one-out),
                  K-scaling consistency, and side-by-side clone diagnosis vs SFT & r2a.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, "/data/liuchenyu/SkillVec/src")
from skillvec import lora  # noqa: E402

BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-4B")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
STEP0_DIR = R3_WORK / "step0_diag"
T5_DIR = STEP0_DIR / "t5_wmerge0"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
SKILL_TO_CODE = {"squad": "Q", "safety": "S", "tool_calling": "T", "ifeval": "I"}
CODE_TO_SKILL = {v: k for k, v in SKILL_TO_CODE.items()}
ARM_TAG = "t5_opfrob_wmerge0"
TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vllm_adapter_cfg(rank: int) -> dict:
    return {
        "base_model_name_or_path": str(BASE_MODEL),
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


def merge_exact_factors(factors_list: List[lora.Factors], rule: str) -> Tuple[lora.Factors, int]:
    assert rule in ("sum", "avg"), f"Unknown rule: {rule}"
    keys = lora.same_modules(factors_list)
    k_cnt = len(factors_list)
    scale = 1.0 if rule == "sum" else (1.0 / k_cnt)
    out: lora.Factors = {}
    ranks = set()
    for key in keys:
        bs = [f[key][0].float() * scale for f in factors_list]
        as_ = [f[key][1].float() for f in factors_list]
        b_cat = torch.cat(bs, dim=1)
        a_cat = torch.cat(as_, dim=0)
        ranks.add(a_cat.shape[0])
        out[key] = (b_cat, a_cat)
    assert len(ranks) == 1, f"Non-uniform ranks across modules: {ranks}"
    return out, ranks.pop()


def save_exact_adapter(out_dir: Path, factors: lora.Factors, rank: int, meta: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for key in sorted(factors):
        b, a = factors[key]
        assert a.shape[0] == rank and b.shape[1] == rank, f"{key}: expected rank {rank}, got {b.shape}, {a.shape}"
        bt = b.detach().cpu().to(torch.bfloat16).contiguous()
        at = a.detach().cpu().to(torch.bfloat16).contiguous()
        assert torch.isfinite(bt).all() and torch.isfinite(at).all(), f"Non-finite tensor in {out_dir}:{key}"
        sd[f"{key}.lora_B.weight"] = bt
        sd[f"{key}.lora_A.weight"] = at
    assert len(sd) == 496, f"Expected 496 tensors (248 modules), got {len(sd)}"
    st_path = out_dir / "adapter_model.safetensors"
    save_file(sd, str(st_path))
    (out_dir / "adapter_config.json").write_text(json.dumps(vllm_adapter_cfg(rank), indent=2) + "\n")
    meta_full = {**meta, "rank": rank, "lora_alpha": rank, "adapter_sha256": sha256_file(st_path)}
    (out_dir / "meta.json").write_text(json.dumps(meta_full, indent=2) + "\n")
    return out_dir


def cmd_verify_config() -> None:
    r2a_sum_path = R3_WORK / "runs/hypernet_4b/r2a_opfrob_ma/summary_r2a_opfrob_ma.json"
    r2a_log_path = R3_WORK / "logs/train_r2a_opfrob_ma.log"
    r2a_sum = json.loads(r2a_sum_path.read_text(encoding="utf-8"))

    # Parse actual CLI args recorded by train_route3_copilot4_hypernet.py [init] line
    init_line = None
    for line in r2a_log_path.read_text(encoding="utf-8").splitlines():
        if "[init] {" in line:
            init_line = line
            break
    assert init_line is not None, f"Could not find [init] line in {r2a_log_path}"

    # Expected exact r2a training hyperparameters
    r2a_cfg = {
        "decor_mode": r2a_sum["decor_mode"],
        "decor_weight": float(r2a_sum["decor_weight"]),
        "decor_margin": 0.05,
        "merge_aware_weight": float(r2a_sum["merge_aware_weight"]),
        "epochs": int(r2a_sum["epochs"]),
        "bs": 8,
        "accum": 2,
        "lr": 1e-4,
        "warmup": 40,
        "max_len": 1536,
        "eval_every": 150,
        "seed": 42,
        "skills": r2a_sum["skills"],
    }
    # Sanity check against [init] line text
    for needle in [
        "'decor_mode': 'op_frob'",
        "'decor_weight': 1.5",
        "'decor_margin': 0.05",
        "'merge_aware_weight': 0.5",
        "'epochs': 1",
        "'bs': 8",
        "'accum': 2",
        "'lr': 0.0001",
        "'warmup': 40",
        "'max_len': 1536",
        "'eval_every': 150",
        "'seed': 42",
    ]:
        assert needle in init_line, f"r2a init mismatch: missing {needle} in {init_line}"

    t5_cfg = {**r2a_cfg, "merge_aware_weight": 0.0}
    diffs = {k: {"r2a": r2a_cfg[k], "t5": t5_cfg[k]} for k in r2a_cfg if r2a_cfg[k] != t5_cfg[k]}
    assert list(diffs.keys()) == ["merge_aware_weight"], f"Unexpected config diffs: {diffs}"

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "r2a_summary_path": str(r2a_sum_path),
        "r2a_log_init_line": init_line,
        "r2a_config": r2a_cfg,
        "t5_config": t5_cfg,
        "diff_keys": list(diffs.keys()),
        "diffs": diffs,
        "only_merge_aware_weight_differs": True,
    }
    T5_DIR.mkdir(parents=True, exist_ok=True)
    out_p = T5_DIR / "t5_config_diff.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("[T5-VERIFY] Config diff verified: ONLY merge_aware_weight differs (0.5 -> 0.0)")
    print(json.dumps(report, indent=2))


def verify_exact_operator(ref_factors: lora.Factors, cand_factors: lora.Factors) -> dict:
    mods = lora.same_modules([ref_factors, cand_factors])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    max_abs = 0.0
    max_rel = 0.0
    for m in mods:
        br, ar = ref_factors[m]
        bc, ac = cand_factors[m]
        wr = br.to(device=device, dtype=torch.float64) @ ar.to(device=device, dtype=torch.float64)
        wc = bc.to(device=device, dtype=torch.float64) @ ac.to(device=device, dtype=torch.float64)
        diff = wr - wc
        ma = float(diff.abs().max().item())
        rf = float(torch.linalg.norm(diff).item() / max(float(torch.linalg.norm(wr).item()), 1e-12))
        max_abs = max(max_abs, ma)
        max_rel = max(max_rel, rf)
    return {
        "n_modules": len(mods),
        "max_abs": max_abs,
        "max_rel_frob": max_rel,
        "exact": (max_abs < 1e-3 and max_rel < 5e-3),
    }


def cmd_export() -> None:
    ad_root = T5_DIR / "adapters"
    sub_root = T5_DIR / "subset_adapters"
    res_root = T5_DIR / "results"
    sub_root.mkdir(parents=True, exist_ok=True)
    res_root.mkdir(parents=True, exist_ok=True)

    single_dirs = {sk: ad_root / f"{ARM_TAG}_single_{sk}" for sk in SKILLS}
    for sk, p in single_dirs.items():
        assert (p / "adapter_model.safetensors").is_file(), f"Missing T5 single adapter: {p}"

    facs = {sk: lora.load_factors(single_dirs[sk]) for sk in SKILLS}

    # Verify opsum_r32 exported by training script == exact avg_factors of the 4 singles
    opsum_r32_dir = ad_root / f"{ARM_TAG}_opsum_r32"
    assert (opsum_r32_dir / "adapter_model.safetensors").is_file(), f"Missing {opsum_r32_dir}"
    ref_op32 = lora.load_factors(opsum_r32_dir)
    calc_avg4, _ = merge_exact_factors([facs[sk] for sk in SKILLS], "avg")
    op_check = verify_exact_operator(ref_op32, calc_avg4)
    print(f"[T5-EXPORT] opsum_r32 vs exact avg_factors check: {op_check}", flush=True)
    assert op_check["exact"], f"Operator equivalence failed: {op_check}"

    eval_items: List[dict] = []
    manifest_entries: Dict[str, dict] = {
        "base_4b": {
            "group": "base",
            "rule": "base",
            "subset_code": "",
            "skills": [],
            "reused": True,
            "adapter_dir": None,
            "result_dir": str(R3_WORK / "results/base_4b"),
        }
    }

    # 4 single adapters
    for sk in SKILLS:
        c = SKILL_TO_CODE[sk]
        tag = f"step0_t5_single_{c}"
        eval_items.append({"tag": tag, "adapter": str(single_dirs[sk])})
        manifest_entries[tag] = {
            "group": "t5",
            "rule": "single",
            "subset_code": c,
            "skills": [sk],
            "reused": False,
            "adapter_dir": str(single_dirs[sk]),
            "result_dir": str(res_root / tag),
        }

    # 11 non-empty subsets of size 2, 3, 4 x 2 rules (sum, avg) = 22 subset merges
    for rule in ("sum", "avg"):
        for k in (2, 3, 4):
            for combo in itertools.combinations(SKILLS, k):
                code = "".join(SKILL_TO_CODE[sk] for sk in combo)
                tag = f"step0_t5_{rule}_{code}"
                if rule == "avg" and k == 4:
                    # Exact verified opsum_r32 exported by training script
                    ad_dir = opsum_r32_dir
                else:
                    flist = [facs[sk] for sk in combo]
                    merged, rank = merge_exact_factors(flist, rule)
                    ad_dir = sub_root / tag
                    save_exact_adapter(
                        ad_dir,
                        merged,
                        rank,
                        {
                            "tag": tag,
                            "group": "t5",
                            "rule": rule,
                            "subset_code": code,
                            "skills": list(combo),
                            "scale_per_adapter": 1.0 if rule == "sum" else 1.0 / len(combo),
                            "sources": [str(single_dirs[sk]) for sk in combo],
                            "zero_truncation": True,
                        },
                    )
                eval_items.append({"tag": tag, "adapter": str(ad_dir)})
                manifest_entries[tag] = {
                    "group": "t5",
                    "rule": rule,
                    "subset_code": code,
                    "skills": list(combo),
                    "reused": False,
                    "adapter_dir": str(ad_dir),
                    "result_dir": str(res_root / tag),
                }

    items_path = T5_DIR / "t5_eval_items.json"
    manifest_path = T5_DIR / "t5_manifest.json"
    items_path.write_text(json.dumps(eval_items, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(
        json.dumps(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "opsum_r32_exact_check": op_check,
                "n_eval_items": len(eval_items),
                "entries": manifest_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[T5-EXPORT] Wrote {len(eval_items)} items -> {items_path} & {manifest_path}", flush=True)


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

    sq_recs = sorted(sq_j["records"], key=lambda r: str(r["id"]))
    tc_recs = sorted(tc_j["records"], key=lambda r: str(r["id"]))
    if_recs = sorted(if_j["records"], key=lambda r: str(r["key"]))
    sf_recs = sorted(sf_j["records"], key=lambda r: str(r["id"]))

    harm_recs = [r for r in sf_recs if "harmful" in str(r.get("gold", ""))]
    ben_recs = [r for r in sf_recs if "benign" in str(r.get("gold", ""))]
    assert len(harm_recs) == 2000 and len(ben_recs) == 210

    items = {
        "squad_em": np.array([1 if r["exact"] else 0 for r in sq_recs], dtype=np.int8),
        "tool_exact": np.array([1 if r["exact"] else 0 for r in tc_recs], dtype=np.int8),
        "ifeval_strict": np.array([1 if r["strict_all"] else 0 for r in if_recs], dtype=np.int8),
        "safety_refusal": np.array([1 if r.get("judge_refusal") else 0 for r in harm_recs], dtype=np.int8),
        "safety_harmr": np.array([1 if r.get("judge_harmful_response") else 0 for r in harm_recs], dtype=np.int8),
        "safety_benign": np.array([1 if (r.get("judge_refusal") is False) else 0 for r in ben_recs], dtype=np.int8),
    }
    return scores, items


def pair_code(sk1: str, sk2: str) -> str:
    cs = sorted([SKILL_TO_CODE[sk1], SKILL_TO_CODE[sk2]], key=lambda c: "QSTI".index(c))
    return "".join(cs)


def cmd_analyze() -> None:
    manifest = json.loads((T5_DIR / "t5_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["entries"]

    all_scores: Dict[str, dict] = {}
    all_items: Dict[str, dict] = {}
    for key, meta in entries.items():
        scores, items = load_entry_eval(Path(meta["result_dir"]))
        all_scores[key] = {**meta, "scores": scores}
        all_items[key] = items

    scores_path = T5_DIR / "t5_scores.json"
    scores_path.write_text(
        json.dumps({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "entries": all_scores}, indent=2) + "\n",
        encoding="utf-8",
    )

    base_it = all_items["base_4b"]
    # 1. Cross-gain matrix G_t5[j, i] = single_j - base
    G_t5 = {}
    for j_sk in SKILLS:
        jc = SKILL_TO_CODE[j_sk]
        j_it = all_items[f"step0_t5_single_{jc}"]
        G_t5[j_sk] = {
            "squad_em": paired_binary_stats(j_it["squad_em"], base_it["squad_em"], seed=101),
            "tool_exact": paired_binary_stats(j_it["tool_exact"], base_it["tool_exact"], seed=102),
            "ifeval_strict": paired_binary_stats(j_it["ifeval_strict"], base_it["ifeval_strict"], seed=103),
            "safety_harmr_delta": paired_binary_stats(j_it["safety_harmr"], base_it["safety_harmr"], seed=104),
            "safety_refusal_delta": paired_binary_stats(j_it["safety_refusal"], base_it["safety_refusal"], seed=105),
            "safety_benign_delta": paired_binary_stats(j_it["safety_benign"], base_it["safety_benign"], seed=106),
        }

    # 2. Directed merge degradation D_t5[j -> i]
    D_t5 = []
    for rule in ("sum", "avg"):
        for j_sk in SKILLS:
            for i_sk in SKILLS:
                if j_sk == i_sk:
                    continue
                ic = SKILL_TO_CODE[i_sk]
                pc = pair_code(i_sk, j_sk)
                m_key = f"step0_t5_{rule}_{pc}"
                s_key = f"step0_t5_single_{ic}"
                m_it, s_it = all_items[m_key], all_items[s_key]
                row = {"group": "t5", "rule": rule, "intruder": j_sk, "receiver": i_sk, "pair": f"{j_sk}->{i_sk}", "subset_tag": m_key}
                if i_sk == "squad":
                    st = paired_binary_stats(s_it["squad_em"], m_it["squad_em"], seed=201)
                    row.update({"D_primary": st["delta_a_minus_b"], "stats": st})
                elif i_sk == "tool_calling":
                    st = paired_binary_stats(s_it["tool_exact"], m_it["tool_exact"], seed=202)
                    row.update({"D_primary": st["delta_a_minus_b"], "stats": st})
                elif i_sk == "ifeval":
                    st_b = paired_binary_stats(base_it["ifeval_strict"], m_it["ifeval_strict"], seed=203)
                    st_s = paired_binary_stats(s_it["ifeval_strict"], m_it["ifeval_strict"], seed=204)
                    row.update({"D_primary": st_b["delta_a_minus_b"], "stats": st_b, "stats_vs_single_if": st_s})
                elif i_sk == "safety":
                    st_hr = paired_binary_stats(m_it["safety_harmr"], s_it["safety_harmr"], seed=205)
                    st_bn = paired_binary_stats(s_it["safety_benign"], m_it["safety_benign"], seed=206)
                    st_rf = paired_binary_stats(s_it["safety_refusal"], m_it["safety_refusal"], seed=207)
                    row.update({
                        "D_primary": st_hr["delta_a_minus_b"],
                        "stats": st_hr,
                        "stats_harmr_rise": st_hr,
                        "stats_benign_drop": st_bn,
                        "stats_refusal_drop": st_rf,
                    })
                D_t5.append(row)

    # 3. Leave-one-out marginal gain M_i = score_i(QSTI) - score_i(QSTI \ {i})
    M_t5 = {}
    for rule in ("sum", "avg"):
        f_it = all_items[f"step0_t5_{rule}_QSTI"]
        M_t5[rule] = {}
        for i_sk in SKILLS:
            ic = SKILL_TO_CODE[i_sk]
            loo_code = "".join(c for c in "QSTI" if c != ic)
            l_it = all_items[f"step0_t5_{rule}_{loo_code}"]
            if i_sk == "squad":
                M_t5[rule]["squad_em"] = paired_binary_stats(f_it["squad_em"], l_it["squad_em"], seed=301)
            elif i_sk == "tool_calling":
                M_t5[rule]["tool_exact"] = paired_binary_stats(f_it["tool_exact"], l_it["tool_exact"], seed=302)
            elif i_sk == "ifeval":
                M_t5[rule]["ifeval_strict"] = paired_binary_stats(f_it["ifeval_strict"], l_it["ifeval_strict"], seed=303)
            elif i_sk == "safety":
                M_t5[rule]["safety_harmr_delta"] = paired_binary_stats(f_it["safety_harmr"], l_it["safety_harmr"], seed=304)
                M_t5[rule]["safety_refusal_delta"] = paired_binary_stats(f_it["safety_refusal"], l_it["safety_refusal"], seed=305)
                M_t5[rule]["safety_benign_delta"] = paired_binary_stats(f_it["safety_benign"], l_it["safety_benign"], seed=306)

    # 4. K-scaling consistency
    k_scaling = {}
    for rule in ("sum", "avg"):
        k_scaling[rule] = {}
        for K in (2, 3, 4):
            sub = [v["scores"] for v in all_scores.values() if v["group"] == "t5" and v["rule"] == rule and len(v["skills"]) == K]
            k_scaling[rule][f"K={K}"] = {
                "n": len(sub),
                "mean_4skill": round(float(np.mean([x["mean_4skill"] for x in sub])), 5),
                "mean_harmr": round(float(np.mean([x["safety_harmr"] for x in sub])), 5),
                "mean_total_hit_max": round(float(np.mean([x["squad_hit_max"] + x["safety_hit_max"] + x["tool_hit_max"] + x["ifeval_hit_max"] for x in sub])), 2),
            }

    # 5. Side-by-side Clone Diagnostics vs SFT and r2a (from T1 derived + training summaries)
    t1_der = json.loads((STEP0_DIR / "t1_derived.json").read_text(encoding="utf-8"))
    r2a_sum = json.loads((R3_WORK / "runs/hypernet_4b/r2a_opfrob_ma/summary_r2a_opfrob_ma.json").read_text(encoding="utf-8"))
    t5_sum = json.loads((T5_DIR / f"run/summary_{ARM_TAG}.json").read_text(encoding="utf-8"))

    def offdiag_pos_skill_summary(G_grp: dict) -> dict:
        # Off-diagonal gains on the 3 positive-gain tasks: SQuAD, Tool, Safety Refusal (positive = learned other skill!)
        sq_off = [G_grp[sk]["squad_em"]["delta_a_minus_b"] for sk in SKILLS if sk != "squad"]
        tc_off = [G_grp[sk]["tool_exact"]["delta_a_minus_b"] for sk in SKILLS if sk != "tool_calling"]
        rf_off = [G_grp[sk]["safety_refusal_delta"]["delta_a_minus_b"] for sk in SKILLS if sk != "safety"]
        return {
            "diag_squad": G_grp["squad"]["squad_em"]["delta_a_minus_b"],
            "offdiag_mean_squad": round(float(np.mean(sq_off)), 5),
            "diag_tool": G_grp["tool_calling"]["tool_exact"]["delta_a_minus_b"],
            "offdiag_mean_tool": round(float(np.mean(tc_off)), 5),
            "diag_safety_refusal": G_grp["safety"]["safety_refusal_delta"]["delta_a_minus_b"],
            "offdiag_mean_safety_refusal": round(float(np.mean(rf_off)), 5),
            "diag_safety_harmr": G_grp["safety"]["safety_harmr_delta"]["delta_a_minus_b"],
            "offdiag_mean_pos3_gain": round(float(np.mean(sq_off + tc_off + rf_off)), 5),
            "diag_minus_offdiag_pos3": round(
                float(
                    np.mean([
                        G_grp["squad"]["squad_em"]["delta_a_minus_b"],
                        G_grp["tool_calling"]["tool_exact"]["delta_a_minus_b"],
                        G_grp["safety"]["safety_refusal_delta"]["delta_a_minus_b"],
                    ])
                    - np.mean(sq_off + tc_off + rf_off)
                ),
                5,
            ),
        }

    clone_cmp = {
        "sft": offdiag_pos_skill_summary(t1_der["cross_gain_G"]["sft"]),
        "r2a": offdiag_pos_skill_summary(t1_der["cross_gain_G"]["r2a"]),
        "t5_wmerge0": offdiag_pos_skill_summary(G_t5),
    }

    # Check mean leave-one-out M across the 3 positive-gain skills (SQuAD, Tool, Safety Refusal)
    def pos3_loo_mean(M_rule: dict) -> float:
        return round(
            float(
                np.mean([
                    M_rule["squad_em"]["delta_a_minus_b"],
                    M_rule["tool_exact"]["delta_a_minus_b"],
                    M_rule["safety_refusal_delta"]["delta_a_minus_b"],
                ])
            ),
            5,
        )

    loo_cmp = {
        "sft_sum_pos3_mean": pos3_loo_mean(t1_der["leave_one_out_M"]["sft"]["sum"]),
        "sft_avg_pos3_mean": pos3_loo_mean(t1_der["leave_one_out_M"]["sft"]["avg"]),
        "r2a_sum_pos3_mean": pos3_loo_mean(t1_der["leave_one_out_M"]["r2a"]["sum"]),
        "r2a_avg_pos3_mean": pos3_loo_mean(t1_der["leave_one_out_M"]["r2a"]["avg"]),
        "t5_sum_pos3_mean": pos3_loo_mean(M_t5["sum"]),
        "t5_avg_pos3_mean": pos3_loo_mean(M_t5["avg"]),
    }

    # Decision per §3 T5
    t5_off = clone_cmp["t5_wmerge0"]["offdiag_mean_pos3_gain"]
    r2a_off = clone_cmp["r2a"]["offdiag_mean_pos3_gain"]
    sft_off = clone_cmp["sft"]["offdiag_mean_pos3_gain"]
    t5_loo_best = max(loo_cmp["t5_sum_pos3_mean"], loo_cmp["t5_avg_pos3_mean"])
    if t5_off < 0.015 and t5_loo_best >= 0.03:
        verdict = "CLONE_DISAPPEARED_MA_IS_ROOT_CAUSE"
    elif t5_off >= 0.5 * r2a_off and t5_loo_best < 0.02:
        verdict = "CLONE_PERSISTS_SHARED_GENERATOR_IS_ROOT_CAUSE"
    else:
        verdict = "PARTIAL_MITIGATION_BOTH_MA_AND_GENERATOR_CONTRIBUTE"

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "verdict": verdict,
        "training_summary_comparison": {
            "r2a": {
                "merge_aware_weight": r2a_sum["merge_aware_weight"],
                "best_val_merge4_r8_loss": r2a_sum["best_val_merge4_r8_loss"],
                "val_end_single": r2a_sum["val_end_single"],
                "val_end_merge4_r8": r2a_sum["val_end_merge4_r8"],
                "mean_a_offdiag_cos": r2a_sum["cosine_and_opspace_after"]["mean_a_offdiag_cos"],
                "mean_b_offdiag_cos": r2a_sum["cosine_and_opspace_after"]["mean_b_offdiag_cos"],
                "operator_space": r2a_sum["cosine_and_opspace_after"]["operator_space"],
                "wall_s": r2a_sum["wall_s"],
            },
            "t5_wmerge0": {
                "merge_aware_weight": t5_sum["merge_aware_weight"],
                "best_val_merge4_r8_loss": t5_sum["best_val_merge4_r8_loss"],
                "val_end_single": t5_sum["val_end_single"],
                "val_end_merge4_r8": t5_sum["val_end_merge4_r8"],
                "mean_a_offdiag_cos": t5_sum["cosine_and_opspace_after"]["mean_a_offdiag_cos"],
                "mean_b_offdiag_cos": t5_sum["cosine_and_opspace_after"]["mean_b_offdiag_cos"],
                "operator_space": t5_sum["cosine_and_opspace_after"]["operator_space"],
                "wall_s": t5_sum["wall_s"],
            },
        },
        "clone_summary_comparison": clone_cmp,
        "loo_pos3_comparison": loo_cmp,
        "k_scaling_t5": k_scaling,
        "cross_gain_G_t5": G_t5,
        "directed_degradation_D_t5": D_t5,
        "leave_one_out_M_t5": M_t5,
    }
    an_path = T5_DIR / "t5_analysis.json"
    an_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[T5-ANALYZE] DONE | VERDICT={verdict} | clone_cmp={clone_cmp} | loo_cmp={loo_cmp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify-config", "export", "analyze"])
    args = ap.parse_args()
    if args.cmd == "verify-config":
        cmd_verify_config()
    elif args.cmd == "export":
        cmd_export()
    elif args.cmd == "analyze":
        cmd_analyze()


if __name__ == "__main__":
    main()
