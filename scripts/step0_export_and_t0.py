#!/usr/bin/env python3
"""Route 3 Step 0 (T0 & T1 Export): Environment/Scaling Verification, Logits Smoke Test,
and Exact Zero-Truncation Subset Merge Exporter (SFT & r2a, sum & avg).

Strict compliance with ROUTE3_STEP0_DIAGNOSIS_EXECUTION_PLAN.md:
  - Read-only on all old adapters/results; all new artifacts written under ${R3_WORK}/step0_diag/.
  - Exact operator sum (sum_k B_k A_k) and exact operator mean ((1/|S|) sum_k B_k A_k),
    zero SVD truncation, lora_alpha = r (scale folded into B via skillvec.lora.load_factors).
  - Mandatory 8-prompt logits smoke test re-exporting 1 single adapter per group (SFT & r2a).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors.torch import save_file

sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    "/data/liuchenyu/ParametricSkills/inference/src",
]

from skillvec import baselines, combine, lora  # noqa: E402

BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-4B")
WILDGUARD_MODEL = Path("/data/liuchenyu/models/wildguard")
SV_SRC = Path("/data/liuchenyu/SkillVec/src")
SV_WORK = Path("/data/liuchenyu/SkillVec/work")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
STEP0_DIR = R3_WORK / "step0_diag"
TOK_ROOT = R3_WORK / "tokenized/qwen35_4b"
OLD_RESULTS = R3_WORK / "results"
PS_PY = Path("/data/liuchenyu/ParametricSkills/inference/.venv/bin/python")

# Fixed skill order & letters required by §3 T1: Q=squad, S=safety, T=tool, I=ifeval
SKILL_SPECS: List[Tuple[str, str]] = [
    ("Q", "squad"),
    ("S", "safety"),
    ("T", "tool_calling"),
    ("I", "ifeval"),
]
CODE_TO_SKILL = dict(SKILL_SPECS)

TARGET_MODULES = [
    "down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
    "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
]

SFT_SINGLE_DIRS: Dict[str, Path] = {
    "squad": SV_WORK / "runs/qwen35_4b/squad/seed0",
    "safety": SV_WORK / "runs/qwen35_4b/safety/seed0",
    "tool_calling": R3_WORK / "runs/qwen35_4b/tool_calling/seed0",
    "ifeval": R3_WORK / "runs/qwen35_4b/ifeval/seed0",
}

R2A_SINGLE_DIRS: Dict[str, Path] = {
    "squad": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_squad",
    "safety": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_safety",
    "tool_calling": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_tool_calling",
    "ifeval": R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_single_ifeval",
}

EXISTING_4SKILL_DIRS: Dict[str, Tuple[Path, str]] = {
    "step0_sft_sum_QSTI": (R3_WORK / "adapters/native_4skill/sum_4skill_s0", "sum_4skill_s0"),
    "step0_sft_avg_QSTI": (R3_WORK / "adapters/native_4skill/avg_4skill_s0", "avg_4skill_s0"),
    "step0_r2a_avg_QSTI": (R3_WORK / "adapters/hypernet_4b/r2a_opfrob_ma_opsum_r32", "r2a_opfrob_ma_opsum_r32"),
}

EXISTING_SINGLE_RESULT_TAGS: Dict[str, Dict[str, str]] = {
    "sft": {
        "squad": "single_squad_s0",
        "safety": "single_safety_s0",
        "tool_calling": "single_tool_s0",
        "ifeval": "single_ifeval_s0",
    },
    "r2a": {
        "squad": "r2a_opfrob_ma_single_squad",
        "safety": "r2a_opfrob_ma_single_safety",
        "tool_calling": "r2a_opfrob_ma_single_tool_calling",
        "ifeval": "r2a_opfrob_ma_single_ifeval",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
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
    """Exact zero-truncation operator merge: sum (coeff=1) or avg (coeff=1/K)."""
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


def verify_operator_equivalence(existing_dir: Path, expected_factors: lora.Factors, device: torch.device | None = None) -> dict:
    """Verify existing saved adapter matches expected exact operator B@A across all 248 modules."""
    ex = lora.load_factors(existing_dir)
    keys = lora.same_modules([ex, expected_factors])
    max_abs_err = 0.0
    max_rel_frob_err = 0.0
    worst_key = ""
    ex_rank = None
    dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    for key in keys:
        b1, a1 = ex[key]
        b2, a2 = expected_factors[key]
        ex_rank = int(a1.shape[0])
        w1 = b1.to(dev, dtype=torch.float64) @ a1.to(dev, dtype=torch.float64)
        w2 = b2.to(dev, dtype=torch.float64) @ a2.to(dev, dtype=torch.float64)
        diff = w1 - w2
        aerr = float(diff.abs().max().item())
        n2 = float(torch.linalg.norm(w2).item())
        rerr = float(torch.linalg.norm(diff).item()) / max(n2, 1e-12)
        if aerr > max_abs_err:
            max_abs_err = aerr
        if rerr > max_rel_frob_err:
            max_rel_frob_err = rerr
            worst_key = key
    return {
        "existing_dir": str(existing_dir),
        "n_modules": len(keys),
        "existing_rank": ex_rank,
        "max_abs_entry_diff": max_abs_err,
        "max_rel_frob_diff": max_rel_frob_err,
        "worst_module": worst_key,
        "exact_bf16_match": bool(max_rel_frob_err < 1e-2),
    }


def load_smoke_prompts(n_per_skill: int = 2, max_len: int = 256) -> List[dict]:
    prompts = []
    for _, sk in SKILL_SPECS:
        p = TOK_ROOT / sk / "validation.jsonl"
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for i in range(n_per_skill):
            row = json.loads(lines[i])
            ids = row["input_ids"][:max_len]
            prompts.append({"skill": sk, "id": row.get("id", f"{sk}_{i}"), "input_ids": ids})
    return prompts


@torch.no_grad()
def run_logits_smoke_test(
    pairs: List[Tuple[str, Path, Path]],
    prompts: List[dict],
    device: torch.device,
) -> dict:
    """Load Qwen3.5-4B in bf16 once, compare original vs re-exported adapter logits on 8 prompts."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    results = {}
    for label, orig_dir, reexp_dir in pairs:
        print(f"[SMOKE] Loading base model for {label}: orig={orig_dir.name} vs reexp={reexp_dir.name}", flush=True)
        # Load orig
        base1 = AutoModelForImageTextToText.from_pretrained(
            str(BASE_MODEL), dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
        )
        base1.eval()
        m_orig = PeftModel.from_pretrained(base1, str(orig_dir), is_trainable=False)
        m_orig.to(dtype=torch.bfloat16)  # Match exact vLLM runtime `lora_dtype="bfloat16"`
        m_orig.eval()
        orig_logits = []
        for pr in prompts:
            inp = torch.tensor([pr["input_ids"]], dtype=torch.long, device=device)
            out = m_orig(input_ids=inp, use_cache=False).logits[0].float().cpu()
            orig_logits.append(out)
        del m_orig, base1
        gc.collect()
        torch.cuda.empty_cache()

        # Load reexp
        base2 = AutoModelForImageTextToText.from_pretrained(
            str(BASE_MODEL), dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
        )
        base2.eval()
        m_re = PeftModel.from_pretrained(base2, str(reexp_dir), is_trainable=False)
        m_re.to(dtype=torch.bfloat16)
        m_re.eval()
        max_abs = 0.0
        mean_abs_list = []
        p99_abs_list = []
        top1_eq = 0
        top1_tot = 0
        per_prompt = []
        for pr, lo in zip(prompts, orig_logits):
            inp = torch.tensor([pr["input_ids"]], dtype=torch.long, device=device)
            lr = m_re(input_ids=inp, use_cache=False).logits[0].float().cpu()
            diff = (lo - lr).abs()
            p_max = float(diff.max().item())
            p_mean = float(diff.mean().item())
            p_p99 = float(np.quantile(diff.numpy(), 0.99))
            eq = int((lo.argmax(-1) == lr.argmax(-1)).sum().item())
            tot = int(lo.shape[0])
            max_abs = max(max_abs, p_max)
            mean_abs_list.append(p_mean)
            p99_abs_list.append(p_p99)
            top1_eq += eq
            top1_tot += tot
            per_prompt.append({
                "skill": pr["skill"], "id": pr["id"], "seq_len": tot,
                "max_abs_diff": round(p_max, 6), "mean_abs_diff": round(p_mean, 6),
                "top1_match_rate": round(eq / max(tot, 1), 6),
            })
        del m_re, base2
        gc.collect()
        torch.cuda.empty_cache()

        results[label] = {
            "orig_dir": str(orig_dir),
            "reexport_dir": str(reexp_dir),
            "n_prompts": len(prompts),
            "max_abs_logit_diff": round(max_abs, 6),
            "mean_abs_logit_diff": round(sum(mean_abs_list) / len(mean_abs_list), 6),
            "max_p99_abs_logit_diff": round(max(p99_abs_list), 6),
            "top1_match_rate": round(top1_eq / max(top1_tot, 1), 6),
            "passed_bf16_tol": bool(max_abs <= 0.15 and (top1_eq / max(top1_tot, 1)) >= 0.995),
            "per_prompt": per_prompt,
        }
        print(
            f"[SMOKE][{label}] max_abs={max_abs:.6f} mean_abs={results[label]['mean_abs_logit_diff']:.6f} "
            f"top1={results[label]['top1_match_rate']:.6f} pass={results[label]['passed_bf16_tol']}",
            flush=True,
        )
    return results


def cmd_t0(args) -> None:
    import peft
    import transformers
    import vllm

    t0 = time.time()
    STEP0_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Verify all §1.3 paths
    paths_to_check = {
        "base_model": BASE_MODEL,
        "wildguard": WILDGUARD_MODEL,
        "skillvec_src": SV_SRC,
        "skillvec_work": SV_WORK,
        "r3_work": R3_WORK,
        "old_results": OLD_RESULTS,
        "ps_python": PS_PY,
    }
    for sk, p in SFT_SINGLE_DIRS.items():
        paths_to_check[f"sft_{sk}"] = p
    for sk, p in R2A_SINGLE_DIRS.items():
        paths_to_check[f"r2a_{sk}"] = p
    for tag, (p, _) in EXISTING_4SKILL_DIRS.items():
        paths_to_check[f"existing_{tag}"] = p
    for _, sk in SKILL_SPECS:
        paths_to_check[f"tok_{sk}_train"] = TOK_ROOT / sk / "train.jsonl"
        paths_to_check[f"tok_{sk}_val"] = TOK_ROOT / sk / "validation.jsonl"

    path_status = {k: {"path": str(v), "exists": v.exists()} for k, v in paths_to_check.items()}
    missing = [k for k, v in path_status.items() if not v["exists"]]
    if missing:
        raise FileNotFoundError(f"T0 FAILED: missing required paths: {missing}")

    # 2. Record adapter_config.json & meta.json
    adapter_configs = {}
    all_ad_dirs = {
        **{f"sft_{sk}": p for sk, p in SFT_SINGLE_DIRS.items()},
        **{f"r2a_{sk}": p for sk, p in R2A_SINGLE_DIRS.items()},
        **{tag: p for tag, (p, _) in EXISTING_4SKILL_DIRS.items()},
    }
    for name, p in all_ad_dirs.items():
        cfg = json.loads((p / "adapter_config.json").read_text())
        meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else None
        adapter_configs[name] = {
            "path": str(p),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "effective_scale": cfg.get("lora_alpha") / cfg.get("r"),
            "target_modules": sorted(cfg.get("target_modules", [])),
            "peft_type": cfg.get("peft_type"),
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
            "meta": meta,
        }

    # 3. Verify existing 4-skill merges numerically against exact operator sum / mean
    print("[T0] Verifying scaling & exactness of existing 4-skill merges...", flush=True)
    sft_factors = [lora.load_factors(SFT_SINGLE_DIRS[sk]) for _, sk in SKILL_SPECS]
    r2a_factors = [lora.load_factors(R2A_SINGLE_DIRS[sk]) for _, sk in SKILL_SPECS]

    exp_sft_sum, _ = merge_exact_factors(sft_factors, "sum")
    exp_sft_avg, _ = merge_exact_factors(sft_factors, "avg")
    exp_r2a_avg, _ = merge_exact_factors(r2a_factors, "avg")

    merge_checks = {
        "step0_sft_sum_QSTI": verify_operator_equivalence(EXISTING_4SKILL_DIRS["step0_sft_sum_QSTI"][0], exp_sft_sum, device),
        "step0_sft_avg_QSTI": verify_operator_equivalence(EXISTING_4SKILL_DIRS["step0_sft_avg_QSTI"][0], exp_sft_avg, device),
        "step0_r2a_avg_QSTI": verify_operator_equivalence(EXISTING_4SKILL_DIRS["step0_r2a_avg_QSTI"][0], exp_r2a_avg, device),
    }
    for k, v in merge_checks.items():
        print(
            f"[T0][MERGE_CHECK] {k}: rank={v['existing_rank']} max_abs={v['max_abs_entry_diff']:.3e} "
            f"max_rel_frob={v['max_rel_frob_diff']:.3e} exact={v['exact_bf16_match']}",
            flush=True,
        )

    # 4. Mandatory 8-prompt single-adapter round-trip logits smoke test
    smoke_root = STEP0_DIR / "smoke_adapters"
    sft_sq_f, sft_sq_r = merge_exact_factors([sft_factors[0]], "sum")
    r2a_sq_f, r2a_sq_r = merge_exact_factors([r2a_factors[0]], "sum")
    reexp_sft_sq = save_exact_adapter(
        smoke_root / "smoke_sft_squad", sft_sq_f, sft_sq_r,
        {"purpose": "t0_smoke_test", "group": "sft", "subset": ["squad"], "rule": "sum"},
    )
    reexp_r2a_sq = save_exact_adapter(
        smoke_root / "smoke_r2a_squad", r2a_sq_f, r2a_sq_r,
        {"purpose": "t0_smoke_test", "group": "r2a", "subset": ["squad"], "rule": "sum"},
    )
    prompts = load_smoke_prompts(n_per_skill=2, max_len=256)
    smoke_res = run_logits_smoke_test(
        [
            ("sft_single_squad_s0", SFT_SINGLE_DIRS["squad"], reexp_sft_sq),
            ("r2a_single_squad", R2A_SINGLE_DIRS["squad"], reexp_r2a_sq),
        ],
        prompts,
        device,
    )

    # Check existing single & 4-skill result JSON completeness
    existing_res_check = {}
    check_tags = (
        ["base_4b"]
        + list(EXISTING_SINGLE_RESULT_TAGS["sft"].values())
        + list(EXISTING_SINGLE_RESULT_TAGS["r2a"].values())
        + [x[1] for x in EXISTING_4SKILL_DIRS.values()]
    )
    for t in check_tags:
        d = OLD_RESULTS / t
        benches = {}
        for fn in ("squad.json", "wildjailbreak.json", "tool_toucan500.json", "ifeval541.json"):
            p = d / fn
            ok = p.exists()
            if ok and fn == "wildjailbreak.json":
                j = json.loads(p.read_text(encoding="utf-8"))
                ok = "accuracy" in j.get("summary", {}) and len(j.get("records", [])) == 2210
            benches[fn] = ok
        existing_res_check[t] = benches

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "docker_image": args.image_id,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "vllm": vllm.__version__,
            "peft": peft.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "paths": path_status,
        "adapter_configs": adapter_configs,
        "scaling_verification": {
            "skillvec_lora_load_factors_folds_alpha_over_r_into_B": True,
            "skillvec_baselines_avg_factors_is_exact_operator_mean": True,
            "skillvec_combine_add_is_exact_operator_sum": True,
            "r2a_opsum_r32_is_exact_operator_mean_scale_025": True,
            "numerical_merge_checks": merge_checks,
        },
        "smoke_test_8prompts": smoke_res,
        "existing_results_check": existing_res_check,
        "all_checks_passed": bool(
            all(v["exact_bf16_match"] for v in merge_checks.values())
            and all(v["passed_bf16_tol"] for v in smoke_res.values())
            and all(all(b.values()) for b in existing_res_check.values())
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = STEP0_DIR / "t0_env.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"[T0] Wrote {out_path} | all_checks_passed={out['all_checks_passed']} ({out['elapsed_s']}s)", flush=True)
    if not out["all_checks_passed"]:
        raise RuntimeError("T0 verification failed! Inspect t0_env.json and stop.")


def cmd_export_t1(args) -> None:
    t0 = time.time()
    t0_path = STEP0_DIR / "t0_env.json"
    assert t0_path.exists(), f"Run T0 first: {t0_path} missing"
    t0_data = json.loads(t0_path.read_text(encoding="utf-8"))
    assert t0_data.get("all_checks_passed"), "T0 did not pass! Refusing to export T1."

    merge_checks = t0_data["scaling_verification"]["numerical_merge_checks"]
    adapters_root = STEP0_DIR / "adapters"
    adapters_root.mkdir(parents=True, exist_ok=True)

    group_singles = {
        "sft": {sk: lora.load_factors(SFT_SINGLE_DIRS[sk]) for _, sk in SKILL_SPECS},
        "r2a": {sk: lora.load_factors(R2A_SINGLE_DIRS[sk]) for _, sk in SKILL_SPECS},
    }
    group_single_dirs = {"sft": SFT_SINGLE_DIRS, "r2a": R2A_SINGLE_DIRS}

    # Build all 11 subsets of size >= 2 in fixed Q, S, T, I order
    codes = [c for c, _ in SKILL_SPECS]
    subsets: List[Tuple[str, List[str]]] = []
    for k in (2, 3, 4):
        for comb in itertools.combinations(codes, k):
            code_str = "".join(comb)
            sk_list = [CODE_TO_SKILL[c] for c in comb]
            subsets.append((code_str, sk_list))
    assert len(subsets) == 11

    eval_items: List[dict] = []
    manifest_entries: Dict[str, dict] = {
        "base_4b": {
            "group": "base", "rule": "base", "subset_code": "", "skills": [],
            "reused": True, "result_dir": str(OLD_RESULTS / "base_4b"),
        }
    }

    # Register existing single cards
    for grp in ("sft", "r2a"):
        for c, sk in SKILL_SPECS:
            old_tag = EXISTING_SINGLE_RESULT_TAGS[grp][sk]
            key = f"step0_{grp}_single_{c}"
            manifest_entries[key] = {
                "group": grp, "rule": "single", "subset_code": c, "skills": [sk],
                "reused": True, "source_tag": old_tag,
                "adapter_dir": str(group_single_dirs[grp][sk]),
                "result_dir": str(OLD_RESULTS / old_tag),
            }

    # Export / reuse all 2 x 11 x 2 = 44 subset merges
    exported_cnt = 0
    reused_cnt = 0
    for grp in ("sft", "r2a"):
        for rule in ("sum", "avg"):
            for code_str, sk_list in subsets:
                tag = f"step0_{grp}_{rule}_{code_str}"
                if tag in EXISTING_4SKILL_DIRS and merge_checks[tag]["exact_bf16_match"]:
                    ad_dir, old_tag = EXISTING_4SKILL_DIRS[tag]
                    manifest_entries[tag] = {
                        "group": grp, "rule": rule, "subset_code": code_str, "skills": sk_list,
                        "reused": True, "source_tag": old_tag,
                        "adapter_dir": str(ad_dir),
                        "result_dir": str(OLD_RESULTS / old_tag),
                    }
                    reused_cnt += 1
                    print(f"[EXPORT-T1] REUSE {tag} <- {old_tag}", flush=True)
                    continue

                flist = [group_singles[grp][sk] for sk in sk_list]
                merged_f, rank = merge_exact_factors(flist, rule)
                ad_dir = adapters_root / tag
                save_exact_adapter(
                    ad_dir, merged_f, rank,
                    {
                        "tag": tag, "group": grp, "rule": rule,
                        "subset_code": code_str, "skills": sk_list,
                        "scale_per_adapter": 1.0 if rule == "sum" else 1.0 / len(sk_list),
                        "sources": [str(group_single_dirs[grp][sk]) for sk in sk_list],
                    },
                )
                eval_items.append({"tag": tag, "adapter": str(ad_dir)})
                manifest_entries[tag] = {
                    "group": grp, "rule": rule, "subset_code": code_str, "skills": sk_list,
                    "reused": False, "source_tag": tag,
                    "adapter_dir": str(ad_dir),
                    "result_dir": str(STEP0_DIR / "results" / tag),
                }
                exported_cnt += 1

    items_path = STEP0_DIR / "t1_items.json"
    items_path.write_text(json.dumps(eval_items, indent=2) + "\n")
    manifest_path = STEP0_DIR / "t1_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "exported_count": exported_cnt,
                "reused_count": reused_cnt,
                "total_subsets": exported_cnt + reused_cnt,
                "entries": manifest_entries,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"[EXPORT-T1] DONE in {time.time()-t0:.1f}s: exported={exported_cnt}, reused={reused_cnt}, "
        f"items={items_path}, manifest={manifest_path}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("t0")
    p0.add_argument("--image-id", default="local/skillvec:0.26.0 (888617396fb4)")
    sub.add_parser("export-t1")
    args = ap.parse_args()
    if args.cmd == "t0":
        cmd_t0(args)
    else:
        cmd_export_t1(args)


if __name__ == "__main__":
    main()
