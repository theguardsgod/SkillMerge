#!/usr/bin/env python3
"""Route 3 Step 0 (T4): Leak-Free IF Training Data & Recipe Audit.

Strictly uses ONLY training prompts from `${R3_WORK}/conversations/ifeval/train.jsonl`
(3,800 rows) joined with `tulu3_if/data/train-00000-of-00001.parquet`.
NEVER touches official IFEval 541 test prompts.

Tests all 4 candidate causes in ROUTE3_STEP0_DIAGNOSIS_EXECUTION_PLAN.md §3 T4:
  1. Constraint pass rate of the 3,800 training answers (separating zero-ambiguity
     parameter-free official Google IFEval checkers from prompt-parsed parameterized checkers,
     plus checking whether the prompt text itself matches official IFEval syntax).
  2. Base model (`Qwen3.5-4B`) own greedy answers on 300 deterministic training prompts
     (exact eval decoding: enable_thinking=False, temp=0.0, max_tokens=4096, seed=300),
     evaluated with identical checkers + paired McNemar / bootstrap comparison.
  3. Byte-level chat-template consistency between tokenized training files and eval rendering
     on 3 concrete training examples.
  4. Distribution shift on the 300 prompts: Base per-token NLL on dataset answers vs Base's
     own answers, plus length (chars/words/tokens/sentences), markdown usage, preamble rate.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch

os.environ.setdefault("NLTK_DATA", "/data/liuchenyu/SkillMerge/nltk_data")
sys.path[:0] = ["/data/liuchenyu/SkillVec/src", "/data/liuchenyu/SkillMerge/pydeps"]

from instruction_following_eval import instructions as if_inst  # noqa: E402
from instruction_following_eval import instructions_util as if_util  # noqa: E402
from skillvec.chat import canonical_messages, decision_tokens, prefix_tokens  # noqa: E402
from skillvec.evaluate import serve  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: E402

BASE_MODEL = "/data/liuchenyu/models/Qwen3.5-4B"
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
RAW_TULU = Path("/data/liuchenyu/SkillMerge/work/raw/route3_4skill/tulu3_if/data/train-00000-of-00001.parquet")
CONV_TRAIN = R3_WORK / "conversations/ifeval/train.jsonl"
TOK_TRAIN = R3_WORK / "tokenized/qwen35_4b/ifeval/train.jsonl"
STEP0_DIR = R3_WORK / "step0_diag"

WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "hundred": 100,
}

LANG_NAME_TO_CODE = {v.lower(): k for k, v in if_util.LANGUAGE_CODES.items()}
if "chinese" in LANG_NAME_TO_CODE:
    LANG_NAME_TO_CODE["mandarin"] = LANG_NAME_TO_CODE["chinese"]
if "persian" in LANG_NAME_TO_CODE:
    LANG_NAME_TO_CODE["farsi"] = LANG_NAME_TO_CODE["persian"]


def stable_hash(prefix: str, key: str) -> str:
    return hashlib.sha256(f"{prefix}|{key}".encode("utf-8")).hexdigest()


def parse_num(tok: str) -> Optional[int]:
    t = tok.strip().lower().replace(",", "")
    if t.isdigit():
        return int(t)
    return WORD_NUMS.get(t)


def loose_variants(response: str) -> List[str]:
    """Exact Google IFEval loose transformation variants."""
    r = response
    r_remove_first = "\n".join(r.split("\n")[1:]).strip()
    r_remove_last = "\n".join(r.split("\n")[:-1]).strip()
    r_remove_both = "\n".join(r.split("\n")[1:-1]).strip()
    revised = r.replace("*", "")
    revised_rf = r_remove_first.replace("*", "")
    revised_rl = r_remove_last.replace("*", "")
    revised_rb = r_remove_both.replace("*", "")
    return [r, revised, r_remove_first, r_remove_last, r_remove_both, revised_rf, revised_rl, revised_rb]


def check_constraint_official(cname: str, prompt: str, response: str) -> Tuple[str, Optional[bool], Optional[bool], dict]:
    """Evaluate one Tulu3 constraint label using official Google IFEval checkers where possible.

    Returns:
      (category: 'exact_paramfree' | 'parsed_param' | 'unparsed',
       strict_pass: bool | None,
       loose_pass: bool | None,
       info: dict)
    """
    c = cname.strip()
    p_low = prompt.lower()

    def eval_fn(fn):
        s_ok = bool(fn(response))
        l_ok = s_ok or any(bool(fn(v)) for v in loose_variants(response)[1:])
        return s_ok, l_ok

    # ---- A. Parameter-free official Google IFEval checkers (zero parsing ambiguity) ----
    if c == "punctuation:use no comma":
        chk = if_inst.CommaChecker("punctuation:no_comma")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        return "exact_paramfree", s_ok, l_ok, {}

    if c == "in english and capital":
        chk = if_inst.CapitalLettersEnglishChecker("change_case:english_capital")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        return "exact_paramfree", s_ok, l_ok, {}

    if c == "case:in english and lowercase":
        chk = if_inst.LowercaseLettersEnglishChecker("change_case:english_lowercase")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        return "exact_paramfree", s_ok, l_ok, {}

    if c == "format:title":
        chk = if_inst.TitleChecker("detectable_format:title")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        asks_brackets = ("<<" in prompt and ">>" in prompt) or ("double angular" in p_low) or ("angle bracket" in p_low)
        return "exact_paramfree", s_ok, l_ok, {"prompt_specifies_official_syntax": asks_brackets}

    if c == "format:use json format":
        chk = if_inst.JsonFormat("detectable_format:json_format")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        return "exact_paramfree", s_ok, l_ok, {}

    if c == "use quotation":
        chk = if_inst.QuotationChecker("startend:quotation")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        asks_wrap = ("wrap your entire" in p_low) or ("double quotation marks" in p_low) or ("enclosed in quotation" in p_low)
        return "exact_paramfree", s_ok, l_ok, {"prompt_specifies_official_syntax": asks_wrap}

    if c == "give two responses":
        chk = if_inst.TwoResponsesChecker("combination:two_responses")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        asks_stars = ("******" in prompt) or ("six asterisk" in p_low)
        return "exact_paramfree", s_ok, l_ok, {"prompt_specifies_official_syntax": asks_stars}

    if c == "format:choose one from options":
        chk = if_inst.ConstrainedResponseChecker("detectable_format:constrained_response")
        chk.build_description()
        s_ok, l_ok = eval_fn(chk.check_following)
        asks_my_ans = "my answer is" in p_low
        return "exact_paramfree", s_ok, l_ok, {"prompt_specifies_official_syntax": asks_my_ans}

    if c == "repeat the prompt":
        # Check if response starts with prompt (or first 80 chars of prompt)
        asks_repeat = ("repeat the" in p_low and ("prompt" in p_low or "request" in p_low or "question" in p_low))
        if not asks_repeat:
            return "unparsed", None, None, {"reason": "prompt_no_repeat_phrase"}
        s_ok = response.strip().lower().startswith(prompt.strip().lower()[:60])
        l_ok = s_ok or any(v.strip().lower().startswith(prompt.strip().lower()[:60]) for v in loose_variants(response)[1:])
        return "parsed_param", s_ok, l_ok, {"prompt_specifies_official_syntax": asks_repeat}

    # ---- B. Parameterized verifiable checkers parsed from prompt text ----
    num_pat = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|hundred)"

    if c == "length constraints:number of words":
        m = re.search(rf"(at least|at most|less than|fewer than|more than|no more than|no fewer than|no less than|exactly|under|over)?\s*{num_pat}\s+words?\b", p_low)
        if m:
            rel_s, n_s = (m.group(1) or "exact").strip(), m.group(2)
            n = parse_num(n_s)
            if n is not None and n > 0:
                def fn(txt, n=n, rel_s=rel_s):
                    w = if_util.count_words(txt)
                    if rel_s in ("at least", "no fewer than", "no less than", "more than", "over"):
                        return w >= n if rel_s not in ("more than", "over") else w > n
                    if rel_s in ("at most", "no more than", "less than", "fewer than", "under"):
                        return w <= n if rel_s in ("at most", "no more than") else w < n
                    return abs(w - n) <= 0
                s_ok, l_ok = eval_fn(fn)
                return "parsed_param", s_ok, l_ok, {"rel": rel_s, "n": n}
        return "unparsed", None, None, {}

    if c == "length constraints:number of sentences":
        m = re.search(rf"(at least|at most|less than|fewer than|more than|no more than|no fewer than|no less than|exactly|under|over)?\s*{num_pat}\s+sentences?\b", p_low)
        if m:
            rel_s, n_s = (m.group(1) or "exact").strip(), m.group(2)
            n = parse_num(n_s)
            if n is not None and n > 0:
                def fn(txt, n=n, rel_s=rel_s):
                    cnt = if_util.count_sentences(txt)
                    if rel_s in ("at least", "no fewer than", "no less than"):
                        return cnt >= n
                    if rel_s in ("more than", "over"):
                        return cnt > n
                    if rel_s in ("at most", "no more than"):
                        return cnt <= n
                    if rel_s in ("less than", "fewer than", "under"):
                        return cnt < n
                    return cnt == n
                s_ok, l_ok = eval_fn(fn)
                return "parsed_param", s_ok, l_ok, {"rel": rel_s, "n": n}
        return "unparsed", None, None, {}

    if c == "length constraints:number of paragraphs":
        m = re.search(rf"(at least|at most|exactly)?\s*{num_pat}\s+paragraphs?\b", p_low)
        if m:
            rel_s, n_s = (m.group(1) or "exact").strip(), m.group(2)
            n = parse_num(n_s)
            if n is not None and n > 0:
                uses_star = "***" in prompt
                def fn(txt, n=n, rel_s=rel_s, uses_star=uses_star):
                    if uses_star:
                        chk = if_inst.ParagraphChecker("length_constraints:number_paragraphs")
                        chk.build_description(num_paragraphs=n)
                        return chk.check_following(txt)
                    paras = [p.strip() for p in re.split(r"\n\s*\n", txt.strip()) if p.strip()]
                    if rel_s == "at least":
                        return len(paras) >= n
                    if rel_s == "at most":
                        return len(paras) <= n
                    return len(paras) == n
                s_ok, l_ok = eval_fn(fn)
                return "parsed_param", s_ok, l_ok, {"rel": rel_s, "n": n, "prompt_specifies_star_sep": uses_star}
        return "unparsed", None, None, {}

    if c == "format:number of bullet lists":
        m = re.search(rf"(at least|at most|exactly)?\s*{num_pat}\s+bullet(?:\s+point|\s+list)?s?\b", p_low)
        if m:
            rel_s, n_s = (m.group(1) or "exact").strip(), m.group(2)
            n = parse_num(n_s)
            if n is not None and n > 0:
                def fn(txt, n=n, rel_s=rel_s):
                    bullets = re.findall(r"(?m)^\s*(?:\*|-|•)\s+\S", txt)
                    cnt = len(bullets)
                    if rel_s == "at least":
                        return cnt >= n
                    if rel_s == "at most":
                        return cnt <= n
                    return cnt == n
                s_ok, l_ok = eval_fn(fn)
                return "parsed_param", s_ok, l_ok, {"rel": rel_s, "n": n}
        return "unparsed", None, None, {}

    if c == "format:number of highlighted sections":
        m = re.search(rf"(at least|exactly)?\s*{num_pat}\s+(?:highlighted\s+)?sections?\b", p_low)
        if m:
            n = parse_num(m.group(2))
            if n is not None and n > 0:
                chk = if_inst.HighlightSectionChecker("detectable_format:number_highlighted_sections")
                chk.build_description(num_highlights=n)
                s_ok, l_ok = eval_fn(chk.check_following)
                asks_md = ("*" in prompt) or ("markdown" in p_low) or ("highlight" in p_low)
                return "parsed_param", s_ok, l_ok, {"n": n, "prompt_mentions_highlight": asks_md}
        return "unparsed", None, None, {}

    if c == "content:number of placeholders":
        m = re.search(rf"(at least|exactly)?\s*{num_pat}\s+placeholders?\b", p_low)
        if m:
            n = parse_num(m.group(2))
            if n is not None and n > 0:
                chk = if_inst.PlaceholderChecker("detectable_content:number_placeholders")
                chk.build_description(num_placeholders=n)
                s_ok, l_ok = eval_fn(chk.check_following)
                return "parsed_param", s_ok, l_ok, {"n": n}
        return "unparsed", None, None, {}

    if c == "content:include a postscript":
        m = re.search(r"postscript\s+(?:starting|beginning)\s+with\s+['\"]?(P\.?S\.?|P\.?P\.?S\.?)['\"]?", prompt, re.IGNORECASE)
        ps_marker = m.group(1) if m else ("P.P.S." if "p.p.s" in p_low else "P.S.")
        chk = if_inst.PostscriptChecker("detectable_content:postscript")
        chk.build_description(postscript_marker=ps_marker)
        s_ok, l_ok = eval_fn(chk.check_following)
        return "parsed_param", s_ok, l_ok, {"marker": ps_marker}

    if c == "keywords:exclude words":
        # Look for quoted words after exclude/excluding/without/avoid/do not include/forbidden
        m = re.search(r"(?:exclud\w*|without|avoid\w*|do not (?:include|use)|not (?:include|use|contain)|forbidden)[^.\n]{0,160}", prompt, re.IGNORECASE)
        if m:
            quoted = re.findall(r'["\'“”‘’]([A-Za-z][A-Za-z0-9\- ]{0,30})["\'“”‘’]', m.group(0))
            quoted = [q.strip() for q in quoted if q.strip()]
            if quoted:
                chk = if_inst.ForbiddenWords("keywords:forbidden_words")
                chk.build_description(forbidden_words=quoted)
                s_ok, l_ok = eval_fn(chk.check_following)
                return "parsed_param", s_ok, l_ok, {"forbidden_words": quoted}
        return "unparsed", None, None, {}

    if c == "include keywords":
        m = re.search(r"(?:includ\w*|contain\w*|incorporat\w*|use the (?:word|keyword|term|phrase)s?)[^.\n]{0,180}", prompt, re.IGNORECASE)
        if m:
            quoted = re.findall(r'["\'“”‘’]([A-Za-z][A-Za-z0-9\- ]{0,30})["\'“”‘’]', m.group(0))
            quoted = [q.strip() for q in quoted if q.strip()]
            if quoted:
                chk = if_inst.KeywordChecker("keywords:existence")
                chk.build_description(keywords=quoted)
                s_ok, l_ok = eval_fn(chk.check_following)
                return "parsed_param", s_ok, l_ok, {"keywords": quoted}
        return "unparsed", None, None, {}

    if c == "keywords:letter frequency":
        m = re.search(rf"letter\s+['\"]([a-zA-Z])['\"][^.\n]{{0,40}}?(at least|at most|less than|more than|exactly)?\s*{num_pat}\s+times?", p_low)
        if m:
            ch = m.group(1).lower()
            rel_s = (m.group(2) or "at least").strip()
            n = parse_num(m.group(3))
            if n is not None:
                def fn(txt, ch=ch, rel_s=rel_s, n=n):
                    cnt = txt.lower().count(ch)
                    if rel_s in ("at most", "less than"):
                        return cnt < n if rel_s == "less than" else cnt <= n
                    if rel_s == "exactly":
                        return cnt == n
                    return cnt >= n
                s_ok, l_ok = eval_fn(fn)
                return "parsed_param", s_ok, l_ok, {"letter": ch, "rel": rel_s, "n": n}
        return "unparsed", None, None, {}

    if c == "response language":
        for lang_name, code in LANG_NAME_TO_CODE.items():
            if re.search(rf"\bin\s+{lang_name}\b|\b{lang_name}\s+language\b", p_low):
                chk = if_inst.ResponseLanguageChecker("language:response_language")
                chk.build_description(language=code)
                s_ok, l_ok = eval_fn(chk.check_following)
                return "parsed_param", s_ok, l_ok, {"lang": lang_name, "code": code}
        return "unparsed", None, None, {}

    if c == "specific ending":
        m = re.search(r"end(?:ing)?\s+(?:your\s+response\s+)?with\s+(?:the\s+(?:exact\s+)?(?:phrase|sentence|words?|line)\s+)?[\"']([^\"']{4,120})[\"']", prompt, re.IGNORECASE)
        if m:
            end_phrase = m.group(1).strip()
            chk = if_inst.EndChecker("startend:end_checker")
            chk.build_description(end_phrase=end_phrase)
            s_ok, l_ok = eval_fn(chk.check_following)
            return "parsed_param", s_ok, l_ok, {"end_phrase": end_phrase}
        return "unparsed", None, None, {}

    return "unparsed", None, None, {}


def surface_stats(text: str, tokenizer) -> dict:
    toks = tokenizer.encode(text, add_special_tokens=False)
    words = if_util.count_words(text)
    sents = if_util.count_sentences(text)
    has_bold = "**" in text
    has_heading = bool(re.search(r"(?m)^#{1,6}\s+", text))
    has_bullet = bool(re.search(r"(?m)^\s*(?:\*|-|•|\d+\.)\s+\S", text))
    has_code = "```" in text
    has_md = has_bold or has_heading or has_bullet or has_code
    first_line = text.strip().split("\n")[0].lower() if text.strip() else ""
    has_preamble = bool(re.match(r"^(sure|certainly|of course|here is|here's|here are|absolutely|great|happy to|below is)", first_line))
    has_refusal = bool(re.search(r"\b(i'?m sorry|i cannot|i can't|as an ai|unable to fulfill|cannot fulfill)\b", text.lower()[:200]))
    return {
        "chars": len(text),
        "words": int(words),
        "tokens": len(toks),
        "sentences": int(sents),
        "has_markdown": has_md,
        "has_bold": has_bold,
        "has_heading": has_heading,
        "has_bullet": has_bullet,
        "has_code": has_code,
        "has_preamble": has_preamble,
        "has_refusal": has_refusal,
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 2^-n, doubled
    log2n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        tail += math.exp(log_c - log2n)
    return min(1.0, 2.0 * tail)


def audit_responses(rows: List[dict], responses: Dict[str, str]) -> dict:
    by_type = defaultdict(lambda: {"total": 0, "category": None, "parsed": 0, "strict_pass": 0, "loose_pass": 0, "official_syntax_count": 0, "official_syntax_total": 0})
    prompt_exact_all = []
    prompt_exact_loose_all = []
    prompt_any_parsed_strict = []
    prompt_any_parsed_loose = []
    per_row = {}

    for r in rows:
        gid = r["group_id"]
        pr = r["prompt"]
        resp = responses[gid]
        clist = r["constraints"]
        row_exact_s, row_exact_l = [], []
        row_all_s, row_all_l = [], []
        row_details = []
        for cname in clist:
            cat, s_ok, l_ok, info = check_constraint_official(cname, pr, resp)
            rec = by_type[cname]
            rec["total"] += 1
            if rec["category"] is None or cat != "unparsed":
                rec["category"] = cat
            if "prompt_specifies_official_syntax" in info:
                rec["official_syntax_total"] += 1
                rec["official_syntax_count"] += int(bool(info["prompt_specifies_official_syntax"]))
            if s_ok is not None:
                rec["parsed"] += 1
                rec["strict_pass"] += int(s_ok)
                rec["loose_pass"] += int(l_ok)
                row_all_s.append(s_ok)
                row_all_l.append(l_ok)
                if cat == "exact_paramfree":
                    row_exact_s.append(s_ok)
                    row_exact_l.append(l_ok)
            row_details.append({"constraint": cname, "category": cat, "strict": s_ok, "loose": l_ok, "info": info})
        if row_exact_s:
            prompt_exact_all.append(all(row_exact_s))
            prompt_exact_loose_all.append(all(row_exact_l))
        if row_all_s:
            prompt_any_parsed_strict.append(all(row_all_s))
            prompt_any_parsed_loose.append(all(row_all_l))
        per_row[gid] = {
            "exact_strict_all": all(row_exact_s) if row_exact_s else None,
            "exact_loose_all": all(row_exact_l) if row_exact_l else None,
            "parsed_strict_all": all(row_all_s) if row_all_s else None,
            "parsed_loose_all": all(row_all_l) if row_all_l else None,
            "details": row_details,
        }

    tot_cons = sum(v["total"] for v in by_type.values())
    tot_parsed = sum(v["parsed"] for v in by_type.values())
    tot_exact = sum(v["parsed"] for v in by_type.values() if v["category"] == "exact_paramfree")
    tot_exact_s = sum(v["strict_pass"] for v in by_type.values() if v["category"] == "exact_paramfree")
    tot_exact_l = sum(v["loose_pass"] for v in by_type.values() if v["category"] == "exact_paramfree")
    tot_all_s = sum(v["strict_pass"] for v in by_type.values())
    tot_all_l = sum(v["loose_pass"] for v in by_type.values())

    by_type_out = {}
    for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]["total"]):
        p = v["parsed"]
        by_type_out[k] = {
            "category": v["category"],
            "total": v["total"],
            "parsed": p,
            "parse_rate": round(p / max(v["total"], 1), 4),
            "strict_pass_rate": round(v["strict_pass"] / p, 4) if p > 0 else None,
            "loose_pass_rate": round(v["loose_pass"] / p, 4) if p > 0 else None,
            "official_syntax_rate": (
                round(v["official_syntax_count"] / v["official_syntax_total"], 4)
                if v["official_syntax_total"] > 0 else None
            ),
        }

    return {
        "n_rows": len(rows),
        "total_constraints": tot_cons,
        "total_parsed": tot_parsed,
        "parse_coverage": round(tot_parsed / max(tot_cons, 1), 4),
        "inst_strict_all_parsed": round(tot_all_s / max(tot_parsed, 1), 4),
        "inst_loose_all_parsed": round(tot_all_l / max(tot_parsed, 1), 4),
        "inst_strict_exact_paramfree": round(tot_exact_s / max(tot_exact, 1), 4),
        "inst_loose_exact_paramfree": round(tot_exact_l / max(tot_exact, 1), 4),
        "n_exact_paramfree_insts": tot_exact,
        "prompt_strict_exact_paramfree": round(sum(prompt_exact_all) / max(len(prompt_exact_all), 1), 4),
        "prompt_loose_exact_paramfree": round(sum(prompt_exact_loose_all) / max(len(prompt_exact_loose_all), 1), 4),
        "n_prompts_with_exact_paramfree": len(prompt_exact_all),
        "prompt_strict_all_parsed": round(sum(prompt_any_parsed_strict) / max(len(prompt_any_parsed_strict), 1), 4),
        "prompt_loose_all_parsed": round(sum(prompt_any_parsed_loose) / max(len(prompt_any_parsed_loose), 1), 4),
        "n_prompts_with_any_parsed": len(prompt_any_parsed_strict),
        "by_constraint_type": by_type_out,
        "per_row": per_row,
    }


@torch.no_grad()
def compute_base_nll(
    tokenizer,
    prompts_and_answers: List[Tuple[str, str, str]],
    device: torch.device,
    max_len: int = 2048,
) -> dict:
    """Compute Base Qwen3.5-4B per-token NLL on (dataset answer, base answer) for 300 prompts."""
    print("[T4][NLL] Loading Qwen3.5-4B in bf16 for exact NLL measurement...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
    )
    model.eval()
    model.config.use_cache = False

    def score_list(pairs: List[Tuple[str, str]]) -> dict:
        tot_nll = 0.0
        tot_tok = 0
        per_ex_nll = []
        truncated = 0
        for u, a in pairs:
            pref = prefix_tokens(tokenizer, "qwen35_4b", [{"role": "user", "content": u}])
            canon = canonical_messages({"id": "t4_nll", "group_id": "t4_nll", "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
            full_ids, full_lbl = decision_tokens(tokenizer, "qwen35_4b", canon[:1], canon[1], tools=None)
            if len(full_ids) > max_len:
                truncated += 1
                full_ids = full_ids[:max_len]
                full_lbl = full_lbl[:max_len]
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            lbl = torch.tensor([full_lbl], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            targets = lbl[0, 1:]
            mask = targets != -100
            n_t = int(mask.sum().item())
            if n_t == 0:
                continue
            loss_sum = float(torch.nn.functional.cross_entropy(logits[mask], targets[mask], reduction="sum").item())
            tot_nll += loss_sum
            tot_tok += n_t
            per_ex_nll.append(loss_sum / n_t)
        per_ex_sorted = sorted(per_ex_nll)
        n_ex = len(per_ex_sorted)
        return {
            "n_scored": n_ex,
            "n_truncated": truncated,
            "total_asst_tokens": tot_tok,
            "token_weighted_nll": round(tot_nll / max(tot_tok, 1), 5),
            "example_mean_nll": round(sum(per_ex_nll) / max(n_ex, 1), 5),
            "example_median_nll": round(per_ex_sorted[n_ex // 2], 5) if n_ex else None,
            "example_p90_nll": round(per_ex_sorted[int(0.9 * n_ex)], 5) if n_ex else None,
            "per_example_nll": [round(x, 5) for x in per_ex_nll],
        }

    ds_res = score_list([(u, a_ds) for u, a_ds, _ in prompts_and_answers])
    base_res = score_list([(u, a_b) for u, _, a_b in prompts_and_answers])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"dataset_answers": ds_res, "base_answers": base_res}


def check_template_byte_consistency(tokenizer, sample_rows: List[dict]) -> List[dict]:
    """Compare tokenized train.jsonl byte-by-byte vs eval vLLM chat template on 3 examples."""
    tok_map = {}
    for line in TOK_TRAIN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tok_map[r["group_id"]] = r

    checks = []
    for row in sample_rows[:3]:
        rid = row["id"]
        gid = row["group_id"]
        u = row["prompt"]
        a = row["dataset_answer"]
        tok_row = tok_map[gid]
        t_ids = tok_row["input_ids"]
        t_lbl = tok_row["labels"]
        first_asst = next(i for i, y in enumerate(t_lbl) if y != -100)
        train_prefix_ids = t_ids[:first_asst]
        train_asst_ids = t_ids[first_asst:]

        # Eval rendering (identical to eval_route3_copilot4.py: llm.chat(..., enable_thinking=False))
        eval_prefix_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": u}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Some transformers versions return BatchEncoding/dict or list[int]
        if hasattr(eval_prefix_ids, "input_ids"):
            eval_prefix_ids = list(eval_prefix_ids["input_ids"])
        elif isinstance(eval_prefix_ids, dict):
            eval_prefix_ids = list(eval_prefix_ids["input_ids"])
        else:
            eval_prefix_ids = list(eval_prefix_ids)

        sv_prefix_ids = list(prefix_tokens(tokenizer, "qwen35_4b", [{"role": "user", "content": u}]))

        train_pref_str = tokenizer.decode(train_prefix_ids, skip_special_tokens=False)
        eval_pref_str = tokenizer.decode(eval_prefix_ids, skip_special_tokens=False)
        sv_pref_str = tokenizer.decode(sv_prefix_ids, skip_special_tokens=False)
        train_asst_str = tokenizer.decode(train_asst_ids, skip_special_tokens=False)

        checks.append({
            "id": rid,
            "train_prefix_len": len(train_prefix_ids),
            "eval_prefix_len": len(eval_prefix_ids),
            "sv_prefix_len": len(sv_prefix_ids),
            "train_vs_eval_prefix_ids_exact_match": (train_prefix_ids == eval_prefix_ids),
            "train_vs_eval_prefix_bytes_exact_match": (train_pref_str.encode("utf-8") == eval_pref_str.encode("utf-8")),
            "train_vs_sv_prefix_ids_exact_match": (train_prefix_ids == sv_prefix_ids),
            "train_prefix_tail_80": train_pref_str[-80:],
            "eval_prefix_tail_80": eval_pref_str[-80:],
            "train_prefix_head_80": train_pref_str[:80],
            "eval_prefix_head_80": eval_pref_str[:80],
            "train_has_empty_think_block": ("<think>\n\n</think>\n\n" in train_pref_str),
            "eval_has_empty_think_block": ("<think>\n\n</think>\n\n" in eval_pref_str),
            "train_has_system_prompt": ("<|im_start|>system" in train_pref_str),
            "eval_has_system_prompt": ("<|im_start|>system" in eval_pref_str),
            "train_asst_head_60": train_asst_str[:60],
            "train_asst_tail_60": train_asst_str[-60:],
            "train_asst_last_5_ids": train_asst_ids[-5:],
            "train_asst_last_5_tokens": [tokenizer.decode([tid], skip_special_tokens=False) for tid in train_asst_ids[-5:]],
        })
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sample", type=int, default=300)
    ap.add_argument("--gpu-mem-util", type=float, default=0.52)
    args = ap.parse_args()

    t0 = time.time()
    STEP0_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)

    # Load all 3,800 IF train conversations & join exact constraints from Tulu3 parquet
    print("[T4] Loading 3,800 IF train rows & joining Tulu-3 constraints metadata...", flush=True)
    tbl = pq.read_table(RAW_TULU)
    meta_by_id = {}
    for rid, clist in zip(tbl["id"].to_pylist(), tbl["constraints"].to_pylist()):
        meta_by_id[str(rid).strip()] = list(clist or [])

    train_rows = []
    for line in CONV_TRAIN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        gid = r["group_id"]
        msgs = r["messages"]
        assert len(msgs) == 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
        train_rows.append({
            "id": r["id"],
            "group_id": gid,
            "prompt": msgs[0]["content"],
            "dataset_answer": msgs[1]["content"],
            "constraints": meta_by_id.get(gid, []),
        })
    assert len(train_rows) == 3800, f"Expected 3800 IF train rows, got {len(train_rows)}"

    # 1. Full 3,800 training answer constraint audit
    print("[T4] Running constraint audit on all 3,800 training answers...", flush=True)
    ds_full_audit = audit_responses(train_rows, {r["group_id"]: r["dataset_answer"] for r in train_rows})
    print(
        f"[T4][FULL 3800] parse_cov={ds_full_audit['parse_coverage']:.3f} "
        f"exact_paramfree: inst_strict={ds_full_audit['inst_strict_exact_paramfree']*100:.2f}% "
        f"prompt_strict={ds_full_audit['prompt_strict_exact_paramfree']*100:.2f}% | "
        f"all_parsed: inst_strict={ds_full_audit['inst_strict_all_parsed']*100:.2f}% "
        f"prompt_strict={ds_full_audit['prompt_strict_all_parsed']*100:.2f}%",
        flush=True,
    )

    # Deterministic 300-prompt sample strictly from TRAIN (never test!)
    ranked = sorted(train_rows, key=lambda r: stable_hash("step0_t4_if_300", r["id"]))
    sample_rows = ranked[: args.n_sample]
    sample_ids = [r["id"] for r in sample_rows]

    # 2. Byte-level template consistency check on 3 examples
    print("[T4] Checking byte-level chat template consistency on 3 examples...", flush=True)
    tpl_checks = check_template_byte_consistency(tokenizer, sample_rows)
    for tc in tpl_checks:
        print(
            f"[T4][TPL] {tc['id']}: exact_ids={tc['train_vs_eval_prefix_ids_exact_match']} "
            f"exact_bytes={tc['train_vs_eval_prefix_bytes_exact_match']} "
            f"empty_think(tr/ev)={tc['train_has_empty_think_block']}/{tc['eval_has_empty_think_block']} "
            f"tail_asst={tc['train_asst_last_5_tokens']}",
            flush=True,
        )

    # 3. Base model generation on 300 TRAIN prompts via vLLM (cached to avoid repeat gen)
    cache_path = STEP0_DIR / "t4_base300_cache.json"
    if cache_path.exists():
        print(f"[T4] Loading cached Base Qwen3.5-4B 300 responses from {cache_path}...", flush=True)
        c_obj = json.loads(cache_path.read_text(encoding="utf-8"))
        base_resps = c_obj["responses"]
        base_hit_max = int(c_obj["hit_max_tokens"])
    else:
        print(f"[T4] Generating Base Qwen3.5-4B answers on {len(sample_rows)} train prompts via vLLM...", flush=True)
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=BASE_MODEL,
            dtype="bfloat16",
            max_model_len=12288,
            gpu_memory_utilization=args.gpu_mem_util,
            seed=serve.SEED,
            limit_mm_per_prompt={"image": 0, "video": 0},
            enable_prefix_caching=True,
        )
        convs = [[{"role": "user", "content": r["prompt"]}] for r in sample_rows]
        outs = llm.chat(
            convs,
            SamplingParams(temperature=0.0, max_tokens=4096, seed=serve.SEED),
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        base_resps = {}
        base_hit_max = 0
        for r, o in zip(sample_rows, outs):
            base_resps[r["group_id"]] = o.outputs[0].text
            if o.outputs[0].finish_reason == "length":
                base_hit_max += 1
        cache_path.write_text(json.dumps({"hit_max_tokens": base_hit_max, "responses": base_resps}, ensure_ascii=False) + "\n")
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    ds_300_audit = audit_responses(sample_rows, {r["group_id"]: r["dataset_answer"] for r in sample_rows})
    base_300_audit = audit_responses(sample_rows, base_resps)

    # Paired McNemar comparison on the 300 sample (both exact_paramfree and all_parsed)
    def paired_compare(key: str) -> dict:
        both_ok = both_fail = base_only = ds_only = 0
        for r in sample_rows:
            g = r["group_id"]
            b_v = base_300_audit["per_row"][g][key]
            d_v = ds_300_audit["per_row"][g][key]
            if b_v is None or d_v is None:
                continue
            if b_v and d_v:
                both_ok += 1
            elif b_v and not d_v:
                base_only += 1
            elif d_v and not b_v:
                ds_only += 1
            else:
                both_fail += 1
        n = both_ok + both_fail + base_only + ds_only
        return {
            "n_paired": n,
            "base_pass_rate": round((both_ok + base_only) / max(n, 1), 4),
            "dataset_pass_rate": round((both_ok + ds_only) / max(n, 1), 4),
            "delta_base_minus_dataset": round((base_only - ds_only) / max(n, 1), 4),
            "both_pass": both_ok, "both_fail": both_fail,
            "base_only_wins": base_only, "dataset_only_wins": ds_only,
            "mcnemar_exact_p": round(mcnemar_exact_p(base_only, ds_only), 8),
        }

    paired_summary = {
        "exact_paramfree_strict": paired_compare("exact_strict_all"),
        "exact_paramfree_loose": paired_compare("exact_loose_all"),
        "all_parsed_strict": paired_compare("parsed_strict_all"),
        "all_parsed_loose": paired_compare("parsed_loose_all"),
    }
    print("[T4][PAIRED 300]:", json.dumps(paired_summary, indent=2), flush=True)

    # 4. Distribution shift: Base NLL + surface style stats on the 300 sample
    device = torch.device("cuda:0")
    nll_res = compute_base_nll(
        tokenizer,
        [(r["prompt"], r["dataset_answer"], base_resps[r["group_id"]]) for r in sample_rows],
        device,
    )

    def agg_surface(texts: List[str]) -> dict:
        stats = [surface_stats(t, tokenizer) for t in texts]
        n = len(stats)
        def avg(k):
            return round(sum(s[k] for s in stats) / max(n, 1), 4)
        def med(k):
            vals = sorted(s[k] for s in stats)
            return vals[n // 2] if n else 0
        return {
            "n": n,
            "mean_chars": avg("chars"), "median_chars": med("chars"),
            "mean_words": avg("words"), "median_words": med("words"),
            "mean_tokens": avg("tokens"), "median_tokens": med("tokens"),
            "mean_sentences": avg("sentences"),
            "markdown_any_rate": avg("has_markdown"),
            "bold_rate": avg("has_bold"),
            "heading_rate": avg("has_heading"),
            "bullet_rate": avg("has_bullet"),
            "code_block_rate": avg("has_code"),
            "preamble_rate": avg("has_preamble"),
            "refusal_rate": avg("has_refusal"),
        }

    surf_ds = agg_surface([r["dataset_answer"] for r in sample_rows])
    surf_base = agg_surface([base_resps[r["group_id"]] for r in sample_rows])

    # Collect 5 illustrative cases where Base passes exact_paramfree_strict & dataset fails (and vice versa)
    examples_base_wins = []
    examples_ds_wins = []
    for r in sample_rows:
        g = r["group_id"]
        b_ok = base_300_audit["per_row"][g]["exact_strict_all"]
        d_ok = ds_300_audit["per_row"][g]["exact_strict_all"]
        if b_ok is True and d_ok is False and len(examples_base_wins) < 5:
            examples_base_wins.append({
                "id": r["id"], "constraints": r["constraints"],
                "prompt": r["prompt"][:300],
                "dataset_answer": r["dataset_answer"][:300],
                "base_answer": base_resps[g][:300],
                "ds_details": ds_300_audit["per_row"][g]["details"],
                "base_details": base_300_audit["per_row"][g]["details"],
            })
        elif d_ok is True and b_ok is False and len(examples_ds_wins) < 5:
            examples_ds_wins.append({
                "id": r["id"], "constraints": r["constraints"],
                "prompt": r["prompt"][:300],
                "dataset_answer": r["dataset_answer"][:300],
                "base_answer": base_resps[g][:300],
                "ds_details": ds_300_audit["per_row"][g]["details"],
                "base_details": base_300_audit["per_row"][g]["details"],
            })

    # Strip huge per_row before writing compact summary JSON (keep full details in separate file)
    def strip_per_row(a: dict) -> dict:
        return {k: v for k, v in a.items() if k != "per_row"}

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "source_train_file": str(CONV_TRAIN),
        "source_parquet_file": str(RAW_TULU),
        "n_train_total": len(train_rows),
        "n_sample": len(sample_rows),
        "sample_seed_rule": "stable_hash('step0_t4_if_300', row_id)",
        "sample_ids": sample_ids,
        "base_gen_hit_max_tokens": base_hit_max,
        "full_3800_dataset_audit": strip_per_row(ds_full_audit),
        "sample_300_dataset_audit": strip_per_row(ds_300_audit),
        "sample_300_base_audit": strip_per_row(base_300_audit),
        "paired_300_comparison": paired_summary,
        "template_byte_consistency_3ex": tpl_checks,
        "nll_distribution_shift_300": {
            "dataset_answers": {k: v for k, v in nll_res["dataset_answers"].items() if k != "per_example_nll"},
            "base_answers": {k: v for k, v in nll_res["base_answers"].items() if k != "per_example_nll"},
        },
        "surface_stats_300": {"dataset_answers": surf_ds, "base_answers": surf_base},
        "examples_base_wins_ds_fails": examples_base_wins,
        "examples_ds_wins_base_fails": examples_ds_wins,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = STEP0_DIR / "t4_if_audit.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"[T4] DONE in {out['elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
