#!/usr/bin/env python3
"""Experiment 3: Zero-Training Pretrained Doc-to-LoRA Multi-Document Context Internalization & Merging.

Directly tests unmodified official `SakanaAI/doc-to-lora` (`qwen_4b_d2l/checkpoint-20000`) on
its native zero-shot closed-book QA setting using SQuAD v1.1 dev (`dev-v1.1.json`, 48 distinct
Wikipedia articles, ZERO fine-tuning):
  - Sweep K in {1, 2, 4, 8} disjoint-article passages per episode
  - Exact upstream `SakanaAI/doc-to-lora` chat + `EVAL_INTX_TEMPLATES["squad"]` prompts
  - Official SQuAD multi-answer EM / F1 / Contains (`skillvec.evaluate.squad.score_prediction`)
  - Compares:
      1. `base_no_ctx`         (closed-book lower bound, no LoRA, no passage)
      2. `in_context_oracle`   (all K passages concatenated in prompt, upper bound)
      3. `d2l_text_concat`     (single-pass D2L over concatenated K passages, r=16)
      4. `d2l_native_concat`   (official D2L `combine_lora`: sum_k ΔW_ctx^k + ΔW_bias, r=8*(K+1))
      5. `d2l_opmean_exact`    (exact mean: (1/K) sum_k ΔW_ctx^k + ΔW_bias, r=8*(K+1))
      6. `d2l_ctx_sqrtk_exact` (orthogonal norm-preserving: (1/sqrt(K)) sum_k ΔW_ctx^k + ΔW_bias, r=8*(K+1))
      7. `d2l_opsum_r8`        (fixed rank-8 SVD of exact mean)
      8. `d2l_ctx_sqrtk_r8`    (fixed rank-8 SVD of (1/sqrt(K))-scaled context + bias)
      9. `d2l_mcknots035_r8`   (fixed rank-8 MC-KnOTS, residual_strength=0.35)
     10. `d2l_ag_iso_cts_r8`   (fixed rank-8 AG-IsoCTS)
     11. `d2l_ag_iso_cts_r16`  (fixed rank-16 AG-IsoCTS, matching 1-doc D2L rank)
  - Also records exact K-way cross-document operator geometry (`op_frob_cos`, `row_ov`, `col_ov`,
    `eff_rank`, `eloss_r8`, `norm_ratio`) averaged across all episodes per K.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

sys.path[:0] = [
    "/data/liuchenyu/SkillMerge/scripts",
    "/data/liuchenyu/ParametricSkills/inference/skilleval",
    "/data/liuchenyu/ParametricSkills/inference/src",
    "/data/liuchenyu/SkillVec/src",
]

from d2l_bridge import (  # noqa: E402
    attach_qwen3_downproj_loradict,
    d2l_native_concat_loradict,
    d2l_raw_and_bias_to_ps_loradict,
    encode_d2l_ctx_features,
    load_d2l_model_and_hypernet,
    ps_loradict_to_qwen3_peft_sd,
)
from harness import write_json_atomic  # noqa: E402
from parametric_skills import merge_adapters  # noqa: E402
from parametric_skills.stage25_fix import (  # noqa: E402
    merge_loradict_opsum_svd,
    operator_space_diagnostics,
    pairwise_adapter_cosine,
)
from skillvec.evaluate import squad  # noqa: E402

SQUAD_DEV_JSON = Path("/data/liuchenyu/SkillVec/work/eval_data/dev-v1.1.json")
CKPT_INIT = Path("/data/liuchenyu/models/doc-to-lora/qwen_4b_d2l/checkpoint-20000/pytorch_model.bin")
BASE_MODEL = Path("/data/liuchenyu/models/Qwen3-4B-Instruct-2507")
OUT_JSON = Path("/data/liuchenyu/SkillMerge/work/route4_d2l/results/route4_d2l_multidoc_zeroshot.json")

UPSTREAM_SQUAD_TEMPLATE = (
    "Answer the following question. Output only the answer and do not output any other words.\n\nQuestion: {input}"
)


def peft_sd_to_ps_loradict(sd: Dict[str, torch.Tensor], device: torch.device) -> dict:
    """Convert Qwen3 down_proj PEFT state_dict back into batch=1 ParametricSkills loradict on `device`."""
    out: dict = {}
    for l in range(36):
        prefix = f"base_model.model.model.layers.{l}.mlp.down_proj"
        a_peft = sd[f"{prefix}.lora_A.weight"].to(device=device, dtype=torch.float32)  # (r, d_in)
        b_peft = sd[f"{prefix}.lora_B.weight"].to(device=device, dtype=torch.float32)  # (d_out, r)
        out[l] = {
            "mlp": {
                "down_proj": {
                    "A": a_peft.transpose(0, 1).unsqueeze(0).contiguous(),  # (1, d_in, r)
                    "B": b_peft.transpose(0, 1).unsqueeze(0).contiguous(),  # (1, r, d_out)
                    "C": None,
                }
            }
        }
    return out


def ps_loradict_to_gpu_peft_sd(loradict: dict, batch_idx: int) -> Dict[str, torch.Tensor]:
    """Keep tensors on GPU in fp32 so reduced-QR inside merge_adapters runs on A100."""
    sd: Dict[str, torch.Tensor] = {}
    for l in sorted(loradict.keys()):
        fac = loradict[l]["mlp"]["down_proj"]
        prefix = f"base_model.model.model.layers.{l}.mlp.down_proj"
        sd[f"{prefix}.lora_A.weight"] = fac["A"][batch_idx].transpose(0, 1).detach().float().contiguous()
        sd[f"{prefix}.lora_B.weight"] = fac["B"][batch_idx].transpose(0, 1).detach().float().contiguous()
    return sd


def build_multidoc_episodes(seed: int = 42) -> Dict[int, List[dict]]:
    """Build deterministic disjoint-article episodes from official SQuAD v1.1 dev set."""
    raw = json.loads(SQUAD_DEV_JSON.read_text(encoding="utf-8"))["data"]
    by_article: List[Tuple[str, List[dict]]] = []
    for art in raw:
        title = art["title"]
        good_paras = []
        for para in art["paragraphs"]:
            ctx = para["context"].strip()
            n_words = len(ctx.split())
            if not (90 <= n_words <= 220):
                continue
            qas = []
            seen_q = set()
            for qa in para["qas"]:
                q = qa["question"].strip()
                ans = sorted({a["text"].strip() for a in qa["answers"] if a["text"].strip()})
                if q and ans and q not in seen_q:
                    seen_q.add(q)
                    qas.append({"id": qa["id"], "question": q, "answers": ans})
            if len(qas) >= 4:
                good_paras.append({"title": title, "context": ctx, "qas": qas})
        if good_paras:
            by_article.append((title, good_paras))

    assert len(by_article) >= 32, f"Too few eligible SQuAD dev articles: {len(by_article)}"
    rng = random.Random(seed)
    # Fixed query budget per K (~160-200 QA per K) across disjoint Wikipedia articles
    plan = {
        1: (40, 4),  # 40 episodes x 1 doc x 4 Qs = 160 QA
        2: (30, 3),  # 30 episodes x 2 docs x 3 Qs = 180 QA
        4: (25, 2),  # 25 episodes x 4 docs x 2 Qs = 200 QA
        8: (20, 1),  # 20 episodes x 8 docs x 1 Q  = 160 QA
    }
    episodes_by_k: Dict[int, List[dict]] = {}
    for k_docs, (n_ep, q_per_doc) in plan.items():
        eps = []
        for ep_idx in range(n_ep):
            chosen_arts = rng.sample(by_article, k_docs)
            docs = []
            queries = []
            for doc_idx, (title, paras) in enumerate(chosen_arts):
                p = rng.choice(paras)
                docs.append({"title": title, "context": p["context"]})
                picked_qas = rng.sample(p["qas"], q_per_doc)
                for qa in picked_qas:
                    queries.append({
                        "doc_idx": doc_idx,
                        "title": title,
                        "id": qa["id"],
                        "question": qa["question"],
                        "answers": qa["answers"],
                    })
            eps.append({"ep_idx": ep_idx, "k_docs": k_docs, "docs": docs, "queries": queries})
        episodes_by_k[k_docs] = eps
    return episodes_by_k


@torch.inference_mode()
def generate_answers(
    base_model,
    tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    loradict: dict | None = None,
    max_new_tokens: int = 48,
) -> List[str]:
    """Batched greedy generation matching upstream `SakanaAI/doc-to-lora` exact chat template."""
    msgs_list = [
        [
            {"role": "system", "content": ""},
            {"role": "user", "content": p},
        ]
        for p in prompts
    ]
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in msgs_list
    ]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    in_len = enc["input_ids"].shape[1]

    def _run():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return base_model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

    if loradict is None:
        out_ids = _run()
    else:
        with attach_qwen3_downproj_loradict(base_model, loradict, doc_indices=None):
            out_ids = _run()

    gen_ids = out_ids[:, in_len:]
    return [s.strip() for s in tokenizer.batch_decode(gen_ids, skip_special_tokens=True)]


def score_batch(preds: Sequence[str], queries: Sequence[dict]) -> List[dict]:
    recs = []
    for pred, q in zip(preds, queries):
        sc = squad.score_prediction(pred, q["answers"])
        recs.append({"id": q["id"], "pred": pred, **sc})
    return recs


def summarize_recs(recs: List[dict], base_recs: List[dict]) -> dict:
    n = max(1, len(recs))
    em = sum(r["exact"] for r in recs) / n
    f1 = sum(r["f1"] for r in recs) / n
    cont = sum(r["contains"] for r in recs) / n
    # Subset where closed-book base got EM == 0 (strictly measures internalized context knowledge!)
    hard_idx = [i for i, br in enumerate(base_recs) if br["exact"] == 0]
    nh = max(1, len(hard_idx))
    hard_em = sum(recs[i]["exact"] for i in hard_idx) / nh
    hard_f1 = sum(recs[i]["f1"] for i in hard_idx) / nh
    return {
        "n": len(recs),
        "exact": round(em, 5),
        "f1": round(f1, 5),
        "contains": round(cont, 5),
        "n_base_wrong": len(hard_idx),
        "ctx_gained_exact": round(hard_em, 5),
        "ctx_gained_f1": round(hard_f1, 5),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    print("[init] Loading frozen Qwen3-4B-Instruct-2507 + unmodified pretrained qwen_4b_d2l...", flush=True)
    base_model, tokenizer, hypernet, meta = load_d2l_model_and_hypernet(CKPT_INIT, BASE_MODEL, device)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model.config.use_cache = True
    lora_alpha = meta["lora_alpha"]

    episodes_by_k = build_multidoc_episodes(seed=42)
    summary: dict = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ckpt": str(CKPT_INIT),
        "dataset": "SQuAD v1.1 dev (disjoint Wikipedia articles, zero fine-tuning)",
        "meta": meta,
        "by_k": {},
    }

    for k_docs in (1, 2, 4, 8):
        tk = time.time()
        eps = episodes_by_k[k_docs]
        recs_by_method: Dict[str, List[dict]] = defaultdict(list)
        geom_accum: Dict[str, List[float]] = defaultdict(list)
        print(f"\n=== Running K={k_docs} ({len(eps)} episodes, {sum(len(e['queries']) for e in eps)} QA) ===", flush=True)

        for ep in eps:
            passages = [d["context"] for d in ep["docs"]]
            queries = ep["queries"]
            q_prompts = [UPSTREAM_SQUAD_TEMPLATE.format(input=q["question"]) for q in queries]
            concat_ctx = "\n\n".join(passages)
            oracle_prompts = [f"{concat_ctx}\n\n{qp}" for qp in q_prompts]

            # 1. Closed-book base & In-context Oracle
            preds_base = generate_answers(base_model, tokenizer, q_prompts, device, loradict=None)
            recs_by_method["base_no_ctx"].extend(score_batch(preds_base, queries))

            preds_oracle = generate_answers(base_model, tokenizer, oracle_prompts, device, loradict=None)
            recs_by_method["in_context_oracle"].extend(score_batch(preds_oracle, queries))

            # 2. Encode K passages independently + generate K unmodified D2L LoRAs
            with torch.inference_mode():
                ctx_feats, ctx_mask, _ = encode_d2l_ctx_features(base_model, tokenizer, passages, device)
                raw_k, _ = hypernet.generate_weights(ctx_feats, ctx_mask)
                bias_dict = hypernet.get_head_bias()
                ld_k_ctx = d2l_raw_and_bias_to_ps_loradict(raw_k, lora_alpha, bias_dict=None, add_bias=False)
                ld_k_full = d2l_raw_and_bias_to_ps_loradict(raw_k, lora_alpha, bias_dict=bias_dict, add_bias=True)

                if k_docs == 1:
                    # Single-doc sanity anchor
                    preds_single = generate_answers(base_model, tokenizer, q_prompts, device, loradict=ld_k_full)
                    recs_by_method["d2l_single_r16"].extend(score_batch(preds_single, queries))
                    continue

                # 3. Single-pass text-concat D2L (r=16)
                cat_feats, cat_mask, _ = encode_d2l_ctx_features(base_model, tokenizer, [concat_ctx], device)
                raw_cat, _ = hypernet.generate_weights(cat_feats, cat_mask)
                ld_cat = d2l_raw_and_bias_to_ps_loradict(raw_cat, lora_alpha, bias_dict=bias_dict, add_bias=True)

                # Geometry diagnostics on first 10 episodes per K (exact & fast)
                if ep["ep_idx"] < 10:
                    peft_ctx_cpu = [ps_loradict_to_qwen3_peft_sd(ld_k_ctx, i) for i in range(k_docs)]
                    peft_full_cpu = [ps_loradict_to_qwen3_peft_sd(ld_k_full, i) for i in range(k_docs)]
                    d_ctx = operator_space_diagnostics(peft_ctx_cpu, trunc_rank=8)
                    c_ctx = pairwise_adapter_cosine(peft_ctx_cpu)
                    d_full = operator_space_diagnostics(peft_full_cpu, trunc_rank=8)
                    geom_accum["pure_ctx_op_frob_cos"].append(d_ctx["mean_op_frob_cos"])
                    geom_accum["pure_ctx_a_cos"].append(c_ctx["mean_a_offdiag_cos"])
                    geom_accum["pure_ctx_b_cos"].append(c_ctx["mean_b_offdiag_cos"])
                    geom_accum["pure_ctx_row_ov"].append(d_ctx["mean_row_subspace_ov"])
                    geom_accum["pure_ctx_col_ov"].append(d_ctx["mean_col_subspace_ov"])
                    geom_accum["pure_ctx_eff_rank"].append(d_ctx["mean_opsum_eff_rank"])
                    geom_accum["pure_ctx_norm_ratio"].append(d_ctx["mean_opsum_norm_ratio"])
                    geom_accum["full_r16_op_frob_cos"].append(d_full["mean_op_frob_cos"])
                    geom_accum["full_r16_eloss_r8"].append(d_full["mean_opsum_eloss_r8"])
                    geom_accum["full_r16_norm_ratio"].append(d_full["mean_opsum_norm_ratio"])

                # Build all merged adapters in memory
                peft_gpu = [ps_loradict_to_gpu_peft_sd(ld_k_full, i) for i in range(k_docs)]
                ld_nat = d2l_native_concat_loradict(raw_k, bias_dict, lora_alpha, ctx_scale=1.0)
                ld_mean = d2l_native_concat_loradict(raw_k, bias_dict, lora_alpha, ctx_scale=1.0 / k_docs)
                ld_sqrtk = d2l_native_concat_loradict(raw_k, bias_dict, lora_alpha, ctx_scale=1.0 / math.sqrt(k_docs))

                ld_opsum_r8 = merge_loradict_opsum_svd(ld_k_full, rank=8)
                ld_sqrtk_r8 = merge_loradict_opsum_svd(ld_sqrtk, rank=8, weights=[1.0])
                ld_mck_r8 = peft_sd_to_ps_loradict(
                    merge_adapters(peft_gpu, method="mc_knots", alpha=1.0, residual_strength=0.35, target_rank=8),
                    device,
                )
                ld_ag_r8 = peft_sd_to_ps_loradict(
                    merge_adapters(peft_gpu, method="ag_iso_cts", alpha=1.0, target_rank=8),
                    device,
                )
                ld_ag_r16 = peft_sd_to_ps_loradict(
                    merge_adapters(peft_gpu, method="ag_iso_cts", alpha=1.0, target_rank=16),
                    device,
                )

                method_lds = [
                    ("d2l_text_concat_r16", ld_cat),
                    ("d2l_native_concat", ld_nat),
                    ("d2l_opmean_exact", ld_mean),
                    ("d2l_ctx_sqrtk_exact", ld_sqrtk),
                    ("d2l_opsum_r8", ld_opsum_r8),
                    ("d2l_ctx_sqrtk_r8", ld_sqrtk_r8),
                    ("d2l_mcknots035_r8", ld_mck_r8),
                    ("d2l_ag_iso_cts_r8", ld_ag_r8),
                    ("d2l_ag_iso_cts_r16", ld_ag_r16),
                ]
                for mname, mld in method_lds:
                    preds = generate_answers(base_model, tokenizer, q_prompts, device, loradict=mld)
                    recs_by_method[mname].extend(score_batch(preds, queries))

            if (ep["ep_idx"] + 1) % 10 == 0 or (ep["ep_idx"] + 1) == len(eps):
                print(f"  [K={k_docs}] ep {ep['ep_idx']+1}/{len(eps)} ({time.time()-tk:.1f}s)", flush=True)

        base_recs = recs_by_method["base_no_ctx"]
        k_res = {
            "n_episodes": len(eps),
            "n_queries": len(base_recs),
            "elapsed_s": round(time.time() - tk, 1),
            "geometry_mean_first10": {k: round(sum(v) / len(v), 5) for k, v in geom_accum.items()},
            "methods": {},
        }
        for mname, mrecs in recs_by_method.items():
            ms = summarize_recs(mrecs, base_recs)
            k_res["methods"][mname] = ms
            print(
                f"  [K={k_docs}] {mname:22s}: EM={ms['exact']*100:5.2f}% F1={ms['f1']*100:5.2f}% "
                f"| BaseWrong EM={ms['ctx_gained_exact']*100:5.2f}% F1={ms['ctx_gained_f1']*100:5.2f}%",
                flush=True,
            )
        summary["by_k"][str(k_docs)] = k_res
        # Save incrementally after every K
        summary["total_elapsed_s"] = round(time.time() - t0, 1)
        write_json_atomic(OUT_JSON, summary)

    print(f"\n[DONE] Multi-doc zero-shot D2L eval written -> {OUT_JSON} ({summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
