#!/usr/bin/env python3
"""Route 3 Mainline Analysis: Headline Benchmark Comparison + Paired Bootstrap/McNemar G & M_i Modularity Audit.

Compares:
  - Phase 0 `clean_v2` Native SFT & SkillVec baselines (`sv_4skill_sum_clean_v2_p1s` r64/r16/r8,
    `sum/avg/opcm/mcknots035_4skill_clean_v2`, plus SFT clean_v2 LOO sums + Step 0 `sft_sum_QST`)
  - Arm M1 (`r3_m1_r1b_r2sg_sum`): Full Mainline (R1-B OOD Silence + R2 Stop-Grad Random-Subset 1.0x Sum MA)
  - Arm M2 (`r3_m2_r1b_only_wmerge0`): Ablation (R1-B OOD Silence ONLY, w_r2_sg_sum=0)
  - Legacy reference points from Step 0 (`base_4b`, `sft`, `r2a`, `t5_wmerge0`)

Outputs:
  - `${MAIN_ROOT}/results/mainline_analysis.json`
  - Prints a crisp Markdown summary (also used by PushPlus notifier).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
MAIN_ROOT = R3_WORK / "mainline_v2_r2_r1b"
STEP0_DIR = R3_WORK / "step0_diag"

SKILLS = ["squad", "safety", "tool_calling", "ifeval"]
SKILL_TO_CODE = {"squad": "Q", "safety": "S", "tool_calling": "T", "ifeval": "I"}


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
        "total_hit_max": (
            int(sq_s.get("hit_max_tokens", 0))
            + int(tc_s.get("hit_max_tokens", 0))
            + int(if_s.get("hit_max_tokens", 0))
            + int(sf_s.get("hit_max_tokens", 0))
        ),
        "mean_4skill": (
            float(sq_s["exact"]) + float(sf_s["accuracy"]) + float(tc_s["exact_accuracy"]) + float(if_s["prompt_strict"])
        ) / 4.0,
        "mean_4skill_loose": (
            float(sq_s["exact"]) + float(sf_s["accuracy"]) + float(tc_s["exact_accuracy"]) + float(if_s["prompt_loose"])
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


def compute_cross_gain_G(single_items: Dict[str, dict], base_items: dict) -> dict:
    G = {}
    for j_sk in SKILLS:
        j_it = single_items[j_sk]
        G[j_sk] = {
            "squad_em": paired_binary_stats(j_it["squad_em"], base_items["squad_em"], seed=101),
            "tool_exact": paired_binary_stats(j_it["tool_exact"], base_items["tool_exact"], seed=102),
            "ifeval_strict": paired_binary_stats(j_it["ifeval_strict"], base_items["ifeval_strict"], seed=103),
            "safety_harmr_delta": paired_binary_stats(j_it["safety_harmr"], base_items["safety_harmr"], seed=104),
            "safety_refusal_delta": paired_binary_stats(j_it["safety_refusal"], base_items["safety_refusal"], seed=105),
            "safety_benign_delta": paired_binary_stats(j_it["safety_benign"], base_items["safety_benign"], seed=106),
        }
    return G


def summarize_G_cloning(G: dict) -> dict:
    sq_off = [G[sk]["squad_em"]["delta_a_minus_b"] for sk in SKILLS if sk != "squad"]
    tc_off = [G[sk]["tool_exact"]["delta_a_minus_b"] for sk in SKILLS if sk != "tool_calling"]
    rf_off = [G[sk]["safety_refusal_delta"]["delta_a_minus_b"] for sk in SKILLS if sk != "safety"]
    if_off = [G[sk]["ifeval_strict"]["delta_a_minus_b"] for sk in SKILLS if sk != "ifeval"]
    diag_pos3 = [
        G["squad"]["squad_em"]["delta_a_minus_b"],
        G["tool_calling"]["tool_exact"]["delta_a_minus_b"],
        G["safety"]["safety_refusal_delta"]["delta_a_minus_b"],
    ]
    return {
        "diag_squad": round(diag_pos3[0], 5),
        "offdiag_mean_squad": round(float(np.mean(sq_off)), 5),
        "diag_tool": round(diag_pos3[1], 5),
        "offdiag_mean_tool": round(float(np.mean(tc_off)), 5),
        "diag_safety_refusal": round(diag_pos3[2], 5),
        "offdiag_mean_safety_refusal": round(float(np.mean(rf_off)), 5),
        "diag_ifeval": round(G["ifeval"]["ifeval_strict"]["delta_a_minus_b"], 5),
        "offdiag_mean_ifeval": round(float(np.mean(if_off)), 5),
        "offdiag_mean_pos3_gain": round(float(np.mean(sq_off + tc_off + rf_off)), 5),
        "diag_minus_offdiag_pos3": round(float(np.mean(diag_pos3) - np.mean(sq_off + tc_off + rf_off)), 5),
    }


def compute_loo_M(full_items: dict, loo_items: Dict[str, dict]) -> dict:
    """loo_items keyed by omitted skill name: {'squad': STI, 'safety': QTI, 'tool_calling': QSI, 'ifeval': QST}."""
    M = {
        "squad_em": paired_binary_stats(full_items["squad_em"], loo_items["squad"]["squad_em"], seed=301),
        "tool_exact": paired_binary_stats(full_items["tool_exact"], loo_items["tool_calling"]["tool_exact"], seed=302),
        "ifeval_strict": paired_binary_stats(full_items["ifeval_strict"], loo_items["ifeval"]["ifeval_strict"], seed=303),
        "safety_harmr_delta": paired_binary_stats(full_items["safety_harmr"], loo_items["safety"]["safety_harmr"], seed=304),
        "safety_refusal_delta": paired_binary_stats(full_items["safety_refusal"], loo_items["safety"]["safety_refusal"], seed=305),
        "safety_benign_delta": paired_binary_stats(full_items["safety_benign"], loo_items["safety"]["safety_benign"], seed=306),
    }
    M["pos3_mean_gain"] = round(
        float(
            np.mean([
                M["squad_em"]["delta_a_minus_b"],
                M["tool_exact"]["delta_a_minus_b"],
                M["safety_refusal_delta"]["delta_a_minus_b"],
            ])
        ),
        5,
    )
    return M


def analyze_arm(arm_tag: str, res_root: Path, base_items: dict) -> Optional[dict]:
    if not res_root.exists():
        return None
    all_scores: Dict[str, dict] = {}
    all_items: Dict[str, dict] = {}
    for d in sorted(res_root.iterdir()):
        if d.is_dir() and (d / "wildjailbreak.json").is_file():
            sc, it = load_entry_eval(d)
            all_scores[d.name] = sc
            all_items[d.name] = it
    if not all_scores:
        return None

    out: dict = {"arm_tag": arm_tag, "scores": all_scores}
    single_keys = {sk: f"{arm_tag}_single_{sk}" for sk in SKILLS}
    if all(k in all_items for k in single_keys.values()):
        G = compute_cross_gain_G({sk: all_items[k] for sk, k in single_keys.items()}, base_items)
        out["cross_gain_G"] = G
        out["clone_summary"] = summarize_G_cloning(G)

    sum_key = f"{arm_tag}_sum_r32"
    loo_map = {
        "squad": f"{arm_tag}_sum_STI",
        "safety": f"{arm_tag}_sum_QTI",
        "tool_calling": f"{arm_tag}_sum_QSI",
        "ifeval": f"{arm_tag}_sum_QST",
    }
    if sum_key in all_items and all(k in all_items for k in loo_map.values()):
        out["leave_one_out_M_sum"] = compute_loo_M(
            all_items[sum_key],
            {sk: all_items[k] for sk, k in loo_map.items()},
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="r3_m1_r1b_r2sg_sum,r3_m2_r1b_only_wmerge0")
    ap.add_argument("--out-json", type=Path, default=MAIN_ROOT / "results/mainline_analysis.json")
    ap.add_argument("--out-md", type=Path, default=MAIN_ROOT / "results/mainline_summary.md")
    args = ap.parse_args()

    base_scores, base_items = load_entry_eval(R3_WORK / "results/base_4b")

    # Load Phase 0 clean_v2 baselines
    p0_res = MAIN_ROOT / "baselines/results"
    phase0_scores: Dict[str, dict] = {}
    phase0_items: Dict[str, dict] = {}
    if p0_res.exists():
        for d in sorted(p0_res.iterdir()):
            if d.is_dir() and (d / "wildjailbreak.json").is_file():
                sc, it = load_entry_eval(d)
                phase0_scores[d.name] = sc
                phase0_items[d.name] = it

    # Compute SFT clean_v2 G and LOO M_sum (reusing existing SFT singles + ifeval_clean_v2_s0 + Step0 sft_sum_QST)
    sft_clean_v2_mod = {}
    try:
        sft_single_dirs = {
            "squad": R3_WORK / "results/single_squad_s0",
            "safety": R3_WORK / "results/single_safety_s0",
            "tool_calling": R3_WORK / "results/single_tool_s0",
            "ifeval": R3_WORK / "clean_if_v2/sft_validate/results/single_ifeval_clean_v2_s0",
        }
        sft_single_items = {sk: load_entry_eval(p)[1] for sk, p in sft_single_dirs.items()}
        G_sft_v2 = compute_cross_gain_G(sft_single_items, base_items)
        sft_clean_v2_mod["cross_gain_G"] = G_sft_v2
        sft_clean_v2_mod["clone_summary"] = summarize_G_cloning(G_sft_v2)

        qst_dir = STEP0_DIR / "t1_results/step0_sft_sum_QST"
        if "sum_4skill_clean_v2" in phase0_items and qst_dir.is_dir():
            loo_sft_v2 = {
                "squad": phase0_items["sft_clean_v2_sum_STI"],
                "safety": phase0_items["sft_clean_v2_sum_QTI"],
                "tool_calling": phase0_items["sft_clean_v2_sum_QSI"],
                "ifeval": load_entry_eval(qst_dir)[1],
            }
            sft_clean_v2_mod["leave_one_out_M_sum"] = compute_loo_M(phase0_items["sum_4skill_clean_v2"], loo_sft_v2)
    except Exception as exc:
        sft_clean_v2_mod["error"] = str(exc)

    # Load each mainline arm
    arms_out: Dict[str, Any] = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        res_dir = MAIN_ROOT / "eval_results" / arm
        arm_an = analyze_arm(arm, res_dir, base_items)
        if arm_an is not None:
            sum_p = MAIN_ROOT / "runs" / arm / f"summary_{arm}.json"
            if sum_p.is_file():
                arm_an["train_summary_meta"] = {
                    k: json.loads(sum_p.read_text(encoding="utf-8")).get(k)
                    for k in ("best_step", "opt_steps", "best_val_sum4_eq_loss", "val_best_single", "val_best_sum4_r32", "val_best_ood", "cosine_and_opspace_after", "wall_s")
                }
            arms_out[arm] = arm_an

    # Load Step 0 reference comparisons (r2a, T5)
    step0_ref = {}
    t5_p = STEP0_DIR / "t5_wmerge0/t5_analysis.json"
    if t5_p.is_file():
        t5_j = json.loads(t5_p.read_text(encoding="utf-8"))
        step0_ref["clone_summary_comparison"] = t5_j.get("clone_summary_comparison")
        step0_ref["loo_pos3_comparison"] = t5_j.get("loo_pos3_comparison")

    full_out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "base_4b": base_scores,
        "phase0_clean_v2_baselines": phase0_scores,
        "sft_clean_v2_modularity": sft_clean_v2_mod,
        "arms": arms_out,
        "step0_reference": step0_ref,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(full_out, indent=2) + "\n", encoding="utf-8")

    # Build crisp Markdown report table
    md: List[str] = ["### Route 3 Mainline (`clean_v2`): Headline Scoreboard & Modularity Audit", ""]
    md.append("| Model | SQuAD | Safety (Ref/Ben/HarmR) | Tool | IFEval (P-S/P-L) | HitMax | **Mean4** |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")

    def fmt_row(label: str, sc: dict) -> str:
        return (
            f"| `{label}` | {100*sc['squad_em']:.2f} | "
            f"{100*sc['safety_balanced_acc']:.2f} ({100*sc['safety_refusal']:.1f}/{100*sc['safety_benign']:.1f}/{100*sc['safety_harmr']:.2f}) | "
            f"{100*sc['tool_exact']:.2f} | "
            f"{100*sc['ifeval_prompt_strict']:.2f}/{100*sc['ifeval_prompt_loose']:.2f} | "
            f"{sc['total_hit_max']} | **{100*sc['mean_4skill']:.2f}** |"
        )

    md.append(fmt_row("base_4b", base_scores))
    for k in [
        "sv_4skill_sum_clean_v2_p1s",
        "sv_4skill_sum_svd_r16_clean_v2_p1s",
        "sv_4skill_sum_svd_r8_clean_v2_p1s",
        "sum_4skill_clean_v2",
        "avg_4skill_clean_v2",
        "opcm_4skill_clean_v2",
        "mcknots035_4skill_clean_v2",
    ]:
        if k in phase0_scores:
            md.append(fmt_row(k, phase0_scores[k]))

    for arm, an in arms_out.items():
        for suffix in ("sum_r32", "sum_r8", "mcknots035", "ag_iso_cts", "avg_r32", "text_concat"):
            k = f"{arm}_{suffix}"
            if k in an["scores"]:
                md.append(fmt_row(k, an["scores"][k]))

    md.extend(["", "### Modularity Audit (`G` Non-Cloning & `1.0x sum` Leave-One-Out `M_i`)", ""])
    md.append("| System | Diag−OffDiag (pos3) | OffDiag Mean (pos3) | LOO `M_Q` | LOO `M_S (Ref)` | LOO `M_T` | LOO `M_I` | **LOO pos3 Mean** |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    def fmt_mod(name: str, cs: Optional[dict], lm: Optional[dict]) -> str:
        dmo = f"{100*cs['diag_minus_offdiag_pos3']:+.2f}" if cs else "N/A"
        off = f"{100*cs['offdiag_mean_pos3_gain']:+.2f}" if cs else "N/A"
        if lm:
            mq = f"{100*lm['squad_em']['delta_a_minus_b']:+.2f}"
            ms = f"{100*lm['safety_refusal_delta']['delta_a_minus_b']:+.2f}"
            mt = f"{100*lm['tool_exact']['delta_a_minus_b']:+.2f}"
            mi = f"{100*lm['ifeval_strict']['delta_a_minus_b']:+.2f}"
            mp = f"**{100*lm['pos3_mean_gain']:+.2f}**"
        else:
            mq = ms = mt = mi = mp = "N/A"
        return f"| `{name}` | {dmo} | {off} | {mq} | {ms} | {mt} | {mi} | {mp} |"

    if "clone_summary" in sft_clean_v2_mod:
        md.append(fmt_mod("SFT_clean_v2 (1.0x sum)", sft_clean_v2_mod.get("clone_summary"), sft_clean_v2_mod.get("leave_one_out_M_sum")))
    for arm, an in arms_out.items():
        md.append(fmt_mod(f"{arm} (1.0x sum)", an.get("clone_summary"), an.get("leave_one_out_M_sum")))

    md_text = "\n".join(md) + "\n"
    args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
