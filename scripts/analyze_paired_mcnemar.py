#!/usr/bin/env python3
"""Exact 274-episode paired McNemar tests & behavioral failure-mode breakdown
across Hypernetwork (ParametricSkills/LatentSkill), Native SFT Merging (SkillVec/OPCM/TIES/MC-KnOTS),
Activation Steering (skill2steer), and Stage-2B Iso-Rank / Fairness Ablations.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

SM_2B = Path("/data/liuchenyu/SkillMerge/work/results/stage2b")
SM_ABL = Path("/data/liuchenyu/SkillMerge/work/results/stage2b_ablations")
PS_BF = Path("/data/liuchenyu/ParametricSkills/inference/outputs/merging_backfill_9b")
PS_MA = Path("/data/liuchenyu/ParametricSkills/inference/outputs/alfworld_9b_ma_dw1p5")
LS_R1 = Path("/data/liuchenyu/LatentSkill/eval_results/r1_arm1_qwen35_9b/r1_flat/full274_opsum_r8_win0_a0.8")
S2S_DIR = Path("/data/liuchenyu/skill2steer/results/alfworld_vllm")
OUT_JSON = Path("/data/liuchenyu/SkillMerge/work/results/paired_mcnemar_failure_analysis.json")


def norm_gamefile(gf: str) -> str:
    parts = gf.replace("\\", "/").split("/")
    for idx, tok in enumerate(parts):
        if tok in ("valid_seen", "valid_unseen"):
            return "/".join(parts[idx:])
    return "/".join(parts[-4:])


def load_jsonl_map(paths: List[Path]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for p in paths:
        if not p.exists():
            return {}
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            gid = norm_gamefile(r["gamefile"])
            # Normalize fields across PS/SkillMerge/s2s vs LatentSkill details schema
            if "nothing_happens" in r:
                nh = int(r["nothing_happens"])
                inv = int(r.get("invalid_tags", 0))
            elif "steps_log" in r:
                sl = r["steps_log"]
                nh = sum(1 for st in sl if "Nothing happens" in str(st.get("next_obs", "")))
                inv = sum(1 for st in sl if not st.get("is_parse_valid", True))
            else:
                nh, inv = 0, 0
            split = r.get("split", "seen" if "valid_seen" in gid else "unseen")
            out[gid] = {
                "gid": gid,
                "split": split,
                "task_type": r.get("task_type", "unknown"),
                "won": bool(r["won"]),
                "steps": int(r["steps"]),
                "nh": nh,
                "inv": inv,
                "mean_chars": float(r.get("mean_chars", 0.0)),
            }
    return out


def exact_mcnemar_p(g: int, l: int) -> float:
    n = g + l
    if n == 0:
        return 1.0
    k = min(g, l)
    # Two-sided exact binomial test with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def behavior_profile(ep_map: Dict[str, dict]) -> dict:
    eps = list(ep_map.values())
    n = len(eps)
    won = [e for e in eps if e["won"]]
    lost = [e for e in eps if not e["won"]]
    tot_steps = sum(e["steps"] for e in eps)
    tot_inv = sum(e["inv"] for e in eps)
    seen = [e for e in eps if e["split"] == "seen"]
    unseen = [e for e in eps if e["split"] == "unseen"]
    by_task = {}
    for tt in sorted({e["task_type"] for e in eps}):
        sub = [e for e in eps if e["task_type"] == tt]
        by_task[tt] = {
            "won": sum(e["won"] for e in sub),
            "total": len(sub),
            "rate": round(100.0 * sum(e["won"] for e in sub) / len(sub), 2),
            "avg_nh": round(sum(e["nh"] for e in sub) / len(sub), 2),
        }
    return {
        "n": n,
        "won": len(won),
        "rate": round(100.0 * len(won) / n, 2),
        "seen_rate": round(100.0 * sum(e["won"] for e in seen) / max(len(seen), 1), 2),
        "unseen_rate": round(100.0 * sum(e["won"] for e in unseen) / max(len(unseen), 1), 2),
        "avg_steps": round(tot_steps / n, 2),
        "avg_steps_won": round(sum(e["steps"] for e in won) / max(len(won), 1), 2),
        "avg_nh": round(sum(e["nh"] for e in eps) / n, 2),
        "avg_nh_won": round(sum(e["nh"] for e in won) / max(len(won), 1), 2),
        "avg_nh_lost": round(sum(e["nh"] for e in lost) / max(len(lost), 1), 2),
        "nh_ge_3_pct": round(100.0 * sum(e["nh"] >= 3 for e in eps) / n, 2),
        "nh_ge_5_pct": round(100.0 * sum(e["nh"] >= 5 for e in eps) / n, 2),
        "timeout_50_pct": round(100.0 * sum((not e["won"]) and e["steps"] >= 50 for e in eps) / n, 2),
        "inv_tag_rate_pct": round(100.0 * tot_inv / max(tot_steps, 1), 2),
        "by_task": by_task,
    }


def paired_compare(name_b: str, map_b: Dict[str, dict], name_a: str, map_a: Dict[str, dict]) -> dict:
    keys = sorted(set(map_b) & set(map_a))
    assert len(keys) == 274, f"{name_b} vs {name_a}: expected 274 overlapping games, got {len(keys)}"
    b_only = [k for k in keys if map_b[k]["won"] and not map_a[k]["won"]]
    a_only = [k for k in keys if map_a[k]["won"] and not map_b[k]["won"]]
    both_win = sum(1 for k in keys if map_b[k]["won"] and map_a[k]["won"])
    both_lose = sum(1 for k in keys if (not map_b[k]["won"]) and (not map_a[k]["won"]))
    g, l = len(b_only), len(a_only)

    def subset_stats(gids: List[str], loser_map: Dict[str, dict], winner_map: Dict[str, dict]) -> dict:
        if not gids:
            return {"count": 0}
        splits = Counter(loser_map[k]["split"] for k in gids)
        tasks = Counter(loser_map[k]["task_type"] for k in gids)
        return {
            "count": len(gids),
            "by_split": dict(splits),
            "by_task": dict(tasks),
            "loser_avg_steps": round(sum(loser_map[k]["steps"] for k in gids) / len(gids), 2),
            "loser_avg_nh": round(sum(loser_map[k]["nh"] for k in gids) / len(gids), 2),
            "loser_nh_ge_3": sum(1 for k in gids if loser_map[k]["nh"] >= 3),
            "loser_timeout_50": sum(1 for k in gids if loser_map[k]["steps"] >= 50),
            "winner_avg_steps": round(sum(winner_map[k]["steps"] for k in gids) / len(gids), 2),
            "winner_avg_nh": round(sum(winner_map[k]["nh"] for k in gids) / len(gids), 2),
        }

    return {
        "B": name_b,
        "A": name_a,
        "B_won": both_win + g,
        "A_won": both_win + l,
        "both_win": both_win,
        "both_lose": both_lose,
        "B_only_g": g,
        "A_only_l": l,
        "net": g - l,
        "delta_pp": round(100.0 * (g - l) / 274.0, 2),
        "mcnemar_p": round(exact_mcnemar_p(g, l), 6),
        "B_only_detail": subset_stats(b_only, map_a, map_b),
        "A_only_detail": subset_stats(a_only, map_b, map_a),
    }


def main() -> None:
    sources: Dict[str, List[Path]] = {
        "ls_r2a_mcknots035": [PS_BF / "ls_r8/ls_r2a_mcknots035_a08.jsonl"],
        "ls_r1_opsum_r40": [PS_BF / "opsum_r40/ls_r1_opsum_r40_a08.jsonl"],
        "ps_r1_mcknots035": [PS_BF / "ps_r8/ps_r1_mcknots035_a08.jsonl"],
        "ps_r1_opsum_r8": [PS_MA / "opsum_r8_a08.jsonl"],
        "ls_r1_opsum_r8": [LS_R1 / "details_opsum_r8_seen.jsonl", LS_R1 / "details_opsum_r8_unseen.jsonl"],
        "joint_sft_s0": [SM_2B / "episodes_5a/joint_sft_s0.jsonl"],
        "oracle_sft_s0": [SM_2B / "episodes_5a/oracle_sft_s0.jsonl"],
        "opcm_s0": [SM_2B / "episodes_1a/opcm_s0.jsonl"],
        "opcm_3s": [SM_2B / "episodes_3a/opcm_3s.jsonl"],
        "ties_3s": [SM_2B / "episodes_ties_3s/ties_3s.jsonl"],
        "ties_s0": [SM_2B / "episodes_ties_s0/ties_s0.jsonl"],
        "sv_r16_sum": [SM_2B / "episodes_6b/sv_r16_sum.jsonl"],
        "sv_r8_sum": [SM_2B / "episodes_6a/sv_r8_sum.jsonl"],
        "sv_r16_mean": [SM_2B / "episodes_6b/sv_r16_mean.jsonl"],
        "mcknots035_3s_a10": [SM_2B / "episodes_6a/mcknots035_3s_a10.jsonl"],
        "avg_s0": [SM_2B / "episodes_1a/avg_s0.jsonl"],
        "sum_s0": [SM_2B / "episodes_1a/sum_s0.jsonl"],
        "s2s_exact_concat": [S2S_DIR / "episodes_skill2steer_stepB_5in1_exact_concat_alf5_3072_tc_274.jsonl"],
        "base_9b": [SM_2B / "episodes_5a/base_9b.jsonl"],
        # Optional Stage-2B ablations (auto-included once 274/274 complete)
        "sv_r16_sum_svd_r16": [SM_ABL / "episodes_g5_sv_isorank/sv_r16_sum_svd_r16.jsonl"],
        "sv_r16_sum_svd_r8": [SM_ABL / "episodes_g5_sv_isorank/sv_r16_sum_svd_r8.jsonl"],
        "opcm_s0_svd_r16": [SM_ABL / "episodes_g6_opcm_isorank/opcm_s0_svd_r16.jsonl"],
        "opcm_s0_svd_r8": [SM_ABL / "episodes_g6_opcm_isorank/opcm_s0_svd_r8.jsonl"],
        "sv_r16_qonly_sum": [SM_ABL / "episodes_g1_sv_qonly/sv_r16_qonly_sum.jsonl"],
        "sv_r16_pnothink_sum": [SM_ABL / "episodes_g3_sv_pnothink/sv_r16_pnothink_sum.jsonl"],
    }

    loaded: Dict[str, Dict[str, dict]] = {}
    for name, paths in sources.items():
        m = load_jsonl_map(paths)
        if len(m) == 274:
            loaded[name] = m

    profiles = {k: behavior_profile(v) for k, v in loaded.items()}

    pair_list: List[Tuple[str, str]] = [
        ("ls_r2a_mcknots035", "sv_r16_sum"),
        ("ls_r2a_mcknots035", "sv_r8_sum"),
        ("ls_r2a_mcknots035", "opcm_s0"),
        ("ls_r2a_mcknots035", "ties_3s"),
        ("ls_r2a_mcknots035", "mcknots035_3s_a10"),
        ("ls_r2a_mcknots035", "s2s_exact_concat"),
        ("ls_r2a_mcknots035", "joint_sft_s0"),
        ("ls_r2a_mcknots035", "oracle_sft_s0"),
        ("ls_r2a_mcknots035", "base_9b"),
        ("ls_r1_opsum_r40", "sv_r16_sum"),
        ("ls_r1_opsum_r40", "sv_r8_sum"),
        ("ps_r1_mcknots035", "sv_r16_sum"),
        ("ls_r1_opsum_r8", "sv_r16_sum"),
        ("opcm_s0", "sv_r16_sum"),
        ("sv_r16_sum", "sum_s0"),
        ("sv_r16_sum", "avg_s0"),
        ("sv_r16_sum", "sv_r16_mean"),
        ("sv_r16_sum", "sv_r8_sum"),
        ("sv_r16_sum", "base_9b"),
        # Ablation pairs (included automatically when ready)
        ("ls_r2a_mcknots035", "sv_r16_sum_svd_r8"),
        ("ls_r2a_mcknots035", "sv_r16_sum_svd_r16"),
        ("ls_r2a_mcknots035", "opcm_s0_svd_r8"),
        ("ls_r2a_mcknots035", "opcm_s0_svd_r16"),
        ("sv_r16_sum", "sv_r16_sum_svd_r8"),
        ("sv_r16_sum", "sv_r16_sum_svd_r16"),
        ("opcm_s0", "opcm_s0_svd_r8"),
        ("opcm_s0", "opcm_s0_svd_r16"),
        ("sv_r16_sum", "sv_r16_qonly_sum"),
        ("sv_r16_qonly_sum", "sum_s0"),
        ("sv_r16_sum", "sv_r16_pnothink_sum"),
    ]

    comparisons = []
    for b, a in pair_list:
        if b in loaded and a in loaded:
            comparisons.append(paired_compare(b, loaded[b], a, loaded[a]))

    out = {
        "loaded_models": sorted(loaded.keys()),
        "profiles": profiles,
        "comparisons": comparisons,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Loaded {len(loaded)} complete 274-episode models.")
    print("\n=== PAIRED MCNEMAR SUMMARY ===")
    for c in comparisons:
        print(
            f"{c['B']:20s} ({c['B_won']:3d}) vs {c['A']:20s} ({c['A_won']:3d}) | "
            f"+{c['B_only_g']:2d}/-{c['A_only_l']:2d} (net {c['net']:+3d}, {c['delta_pp']:+6.2f}pp) | p={c['mcnemar_p']:.4f}"
        )


if __name__ == "__main__":
    main()
