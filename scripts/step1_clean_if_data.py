#!/usr/bin/env python3
"""Route 3 Step 1: Leak-Free IF Data Cleaning via Strict-Syntax Filtering + On-Policy Best-of-N Self-Distillation.

Strictly adheres to all Hard Rules:
  - ZERO touch of official IFEval 541 test prompts for any fitting, calibration, or selection
    (only loaded for exact + normalized + 80-char prefix exclusion, identical to prep_route3_copilot4_data.py).
  - ZERO modifications to old conversations/tokenized/results/adapters.
  - Writes cleanly to:
      ${R3_WORK}/clean_if_v2/                     (work dir, audits, best-of-N cache)
      ${R3_WORK}/conversations_v2_clean_if/ifeval/ (3,800 train / 200 val JSONLs + receipt)
      ${R3_WORK}/tokenized_v2_clean_if/qwen35_4b/ifeval/ (exact skillvec.examples.build output)

Subcommands:
  audit-pool : Scan all 29,980 tulu3_if rows, exclude official 541 test prompts, parse all 25
               official IFEval constraint types strictly, drop contradictory/malformed prompts,
               and save stratified candidate pool + pool_audit.json.
  generate   : Run Base Qwen3.5-4B via vLLM (1 greedy + N stochastic rollouts) on candidate pool,
               strictly verify every rollout with official Google instruction_following_eval checkers,
               and save verified results + stats.
  build      : Select exact 3,800 train / 200 val examples prioritizing hard-recovery (greedy FAIL ->
               stochastic PASS) + balanced multi-constraint coverage, run Base NLL & surface audit,
               assert 0% test overlap, write conversations_v2_clean_if & tokenize via skillvec.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch

os.environ.setdefault("NLTK_DATA", "/data/liuchenyu/SkillMerge/nltk_data")
sys.path[:0] = ["/data/liuchenyu/SkillVec/src", "/data/liuchenyu/SkillMerge/pydeps"]

try:
    from langdetect import DetectorFactory  # noqa: E402
    DetectorFactory.seed = 0
except Exception:
    pass

from instruction_following_eval import instructions as if_inst  # noqa: E402
from instruction_following_eval import instructions_util as if_util  # noqa: E402
from skillvec.chat import canonical_messages, decision_tokens  # noqa: E402
from skillvec.data import conversation, normalized, sha256, split_by_group, write as write_conv  # noqa: E402
from skillvec.examples import build as sv_build  # noqa: E402
from skillvec.models import load_tokenizer  # noqa: E402

BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-4B")
R3_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill")
RAW_TULU = Path("/data/liuchenyu/SkillMerge/work/raw/route3_4skill/tulu3_if/data/train-00000-of-00001.parquet")
IFEVAL_TEST = Path("/data/liuchenyu/SkillMerge/work/raw/route3_4skill/ifeval/ifeval_input_data.jsonl")

CLEAN_WORK = R3_WORK / "clean_if_v2"
CONV_V2 = R3_WORK / "conversations_v2_clean_if" / "ifeval"
TOK_V2 = R3_WORK / "tokenized_v2_clean_if" / "qwen35_4b" / "ifeval"

MAX_TRAIN_TOKENS = 1536
TARGET_TRAIN = 3800
TARGET_VAL = 200
TARGET_TOTAL = TARGET_TRAIN + TARGET_VAL

WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "two hundred": 200, "three hundred": 300, "five hundred": 500,
}
ORDINAL_MAP = {
    "1st": 1, "first": 1, "2nd": 2, "second": 2, "3rd": 3, "third": 3,
    "4th": 4, "fourth": 4, "5th": 5, "fifth": 5, "6th": 6, "sixth": 6,
}

LANG_NAME_TO_CODE = {v.lower(): k for k, v in if_util.LANGUAGE_CODES.items()}
if "chinese" in LANG_NAME_TO_CODE:
    LANG_NAME_TO_CODE["mandarin"] = LANG_NAME_TO_CODE["chinese"]
if "persian" in LANG_NAME_TO_CODE:
    LANG_NAME_TO_CODE["farsi"] = LANG_NAME_TO_CODE["persian"]


def stable_hash(prefix: str, key: str) -> str:
    return hashlib.sha256(f"{prefix}|{key}".encode("utf-8")).hexdigest()


def parse_num(tok: str) -> Optional[int]:
    if not tok:
        return None
    t = tok.strip().lower().replace(",", "")
    if t.isdigit():
        return int(t)
    return WORD_NUMS.get(t)


def has_contradictory_constraints(cnames: List[str], prompt: str) -> Optional[str]:
    """Detect mathematically impossible or severely conflicting constraint pairs in tulu-3."""
    cs = {c.strip() for c in cnames}
    p_low = prompt.lower()
    if "in english and capital" in cs and "case:in english and lowercase" in cs:
        return "capital_vs_lowercase"
    if "in english and capital" in cs and "case: frequency of capital words" in cs:
        return "all_capital_vs_capital_freq"
    if "case:in english and lowercase" in cs and "case: frequency of capital words" in cs:
        return "all_lowercase_vs_capital_freq"
    if "case:in english and lowercase" in cs and "content:include a postscript" in cs:
        return "lowercase_vs_postscript"
    if "format:use json format" in cs:
        json_conflicts = {
            "punctuation:use no comma",
            "format:title",
            "give two responses",
            "content:include a postscript",
            "specific ending",
            "format:number of sections",
            "format:number of bullet lists",
            "format:number of highlighted sections",
            "length constraints:number of paragraphs",
            "length constraints:first word of the nth paragraph",
            "repeat the prompt",
            "use quotation",
        }
        hit = cs & json_conflicts
        if hit:
            return f"json_vs_{sorted(hit)[0]}"
    if "format:choose one from options" in cs and len(cs) > 1:
        return "constrained_response_multi"
    if "response language" in cs and ("in english and capital" in cs or "case:in english and lowercase" in cs):
        if not re.search(r"\bin\s+english\b", p_low):
            return "non_english_vs_english_case"
    if "use quotation" in cs and "give two responses" in cs:
        return "quotation_vs_two_responses"
    return None


NUM_PAT = r"(\d[\d,]*|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|hundred)"
REL_PAT = r"(not more than|no more than|not fewer than|no fewer than|not less than|no less than|at least|at most|less than|fewer than|more than|exactly|under|over)"


def parse_single_constraint(cname: str, prompt: str) -> Optional[dict]:
    """Strictly parse ONE tulu-3 constraint into a serializable checker specification.

    Returns a spec dict iff the prompt unambiguously specifies valid official-compatible
    IFEval syntax and parameters; otherwise returns None (rejecting malformed prompts).
    """
    c = cname.strip()
    p_low = prompt.lower()

    # ---- A. Parameter-free official checkers ----
    if c == "punctuation:use no comma":
        if "comma" not in p_low:
            return None
        return {"type": c, "kind": "no_comma"}

    if c == "in english and capital":
        if not any(k in p_low for k in ("all capital", "all-capital", "all caps", "uppercase", "capital letters")):
            return None
        return {"type": c, "kind": "english_capital"}

    if c == "case:in english and lowercase":
        if not any(k in p_low for k in ("lowercase", "lower case", "no capital")):
            return None
        return {"type": c, "kind": "english_lowercase"}

    if c == "format:title":
        # Strict official syntax: must explicitly ask for <<title>> / double angular brackets
        asks_brackets = ("<<" in prompt and ">>" in prompt) or ("double angular" in p_low) or ("angle bracket" in p_low)
        if not asks_brackets:
            return None
        return {"type": c, "kind": "title"}

    if c == "format:use json format":
        if "json" not in p_low:
            return None
        return {"type": c, "kind": "json_format"}

    if c == "use quotation":
        asks_wrap = (
            ("wrap your entire" in p_low)
            or ("entire response in double quotation" in p_low)
            or ("entire response in quotation" in p_low)
            or ("wrapped in double quotation" in p_low)
            or ("enclosed in double quotation" in p_low)
        )
        if not asks_wrap:
            return None
        return {"type": c, "kind": "quotation"}

    if c == "give two responses":
        asks_stars = ("******" in prompt) or ("six asterisk" in p_low)
        if not asks_stars:
            return None
        return {"type": c, "kind": "two_responses"}

    if c == "format:choose one from options":
        asks_official = ("my answer is yes" in p_low) and ("my answer is no" in p_low)
        if not asks_official:
            return None
        return {"type": c, "kind": "constrained_response"}

    # ---- B. Parameterized official checkers ----
    if c == "repeat the prompt":
        # Require explicit instruction to repeat the request/prompt verbatim without changing words
        if not re.search(r"repeat\s+the\s+(?:exact\s+)?(?:request|prompt|question)", p_low):
            return None
        # Only unambiguous if prompt gives the request verbatim or asks to repeat prompt before answering
        m = re.search(r"repeat\s+the\s+(?:exact\s+)?(?:prompt|request|question)\s*:\s*(.+)$", prompt, re.IGNORECASE | re.DOTALL)
        if m:
            target = m.group(1).strip()
            if len(target) >= 20:
                return {"type": c, "kind": "repeat_prompt", "prompt_to_repeat": target}
        return None

    if c == "length constraints:number of words":
        # Reject per-paragraph/per-sentence word constraints (incompatible with total word checker)
        if re.search(r"words?\s+(?:per|in each|for each)\s+(?:paragraph|sentence|section|bullet|item)|each\s+(?:paragraph|sentence|section|quote|response)\s+(?:must|should)?\s*(?:have|contain|include|be)\b[^.\n]{0,40}\bwords?", p_low):
            return None
        m = re.search(rf"{REL_PAT}?\s*{NUM_PAT}\s+words?\b", p_low)
        if not m:
            return None
        rel_s = (m.group(1) or "exact").strip()
        n = parse_num(m.group(2))
        if n is None or n < 5 or n > 1200:
            return None
        return {"type": c, "kind": "num_words", "rel": rel_s, "n": n}

    if c == "length constraints:number of sentences":
        if re.search(r"sentences?\s+(?:per|in each|for each)\s+(?:paragraph|section|bullet|item)|each\s+(?:paragraph|section|quote|response)\s+(?:must|should)?\s*(?:have|contain|include|consist|be)\b[^.\n]{0,40}\bsentences?", p_low):
            return None
        m = re.search(rf"{REL_PAT}?\s*{NUM_PAT}\s+sentences?\b", p_low)
        if not m:
            return None
        rel_s = (m.group(1) or "exact").strip()
        n = parse_num(m.group(2))
        if n is None or n < 1 or n > 80:
            return None
        return {"type": c, "kind": "num_sentences", "rel": rel_s, "n": n}

    if c == "length constraints:number of paragraphs":
        m = re.search(rf"(at least|at most|exactly)?\s*{NUM_PAT}[\s-]+paragraphs?\b", p_low)
        if not m:
            return None
        rel_s = (m.group(1) or "exact").strip()
        n = parse_num(m.group(2))
        if n is None or n < 2 or n > 10:
            return None
        # Reject non-standard separators like ^^^^
        if "^^^^" in prompt or "###" in prompt:
            return None
        uses_star = "***" in prompt
        # If prompt specifies *** separator, use official ParagraphChecker (exact count); else standard blank-line paragraphs
        return {"type": c, "kind": "num_paragraphs", "rel": rel_s, "n": n, "uses_star": uses_star}

    if c == "length constraints:first word of the nth paragraph":
        if "^^^^" in prompt or "json" in p_low:
            return None
        m_p = re.search(rf"(?:in\s+|with\s+|consist\w*\s+of\s+|contain\w*\s+|a\s+|exactly\s+)?{NUM_PAT}[\s-]+paragraphs?\b", p_low)
        m_fw = re.search(
            r"first\s+word\s+of\s+the\s+(1st|first|2nd|second|3rd|third|4th|fourth|5th|fifth|6th|sixth)\s+paragraph\s+(?:must\s+be|should\s+be|is|starts?\s+with)\s+[\"']([A-Za-z][A-Za-z\-']{1,25})[\"']",
            prompt,
            re.IGNORECASE,
        )
        if not (m_p and m_fw):
            return None
        num_p = parse_num(m_p.group(1))
        nth = ORDINAL_MAP.get(m_fw.group(1).lower())
        fw = m_fw.group(2).strip()
        if num_p is None or nth is None or nth > num_p or num_p > 10:
            return None
        uses_star = "***" in prompt
        return {"type": c, "kind": "nth_para_first_word", "num_paragraphs": num_p, "nth_paragraph": nth, "first_word": fw, "uses_star": uses_star}

    if c == "format:number of bullet lists":
        if re.search(r"bullet(?:\s+point|\s+list)?s?\s+(?:per|in each|for each)\s+(?:paragraph|section)|each\s+(?:paragraph|section|quote|response)\s+(?:must|should)?\s*(?:have|contain|include)\b[^.\n]{0,40}\bbullet", p_low):
            return None
        # Require explicit 'bullet point(s)' or 'bulleted item(s)' (avoid ambiguous '2 bullet lists' meaning 2 groups)
        m = re.search(rf"(at least|at most|no more than|not more than|exactly)?\s*{NUM_PAT}\s+bullet(?:ed)?\s+(?:point|item)s?\b", p_low)
        if not m:
            return None
        rel_s = (m.group(1) or "exact").strip()
        n = parse_num(m.group(2))
        if n is None or n < 1 or n > 20:
            return None
        return {"type": c, "kind": "num_bullets", "rel": rel_s, "n": n}

    if c == "format:number of highlighted sections":
        if re.search(r"(?:highlighted\s+)?sections?\s+(?:per|in each|for each)\s+(?:paragraph|bullet|item)|each\s+(?:paragraph|section|quote|response|item)\s+(?:must|should)?\s*(?:have|contain|include)\b[^.\n]{0,40}\bhighlight", p_low):
            return None
        m = re.search(rf"(at least|more than|exactly)?\s*{NUM_PAT}\s+highlighted\s+sections?\b", p_low)
        if not m:
            m = re.search(rf"highlight\w*[^.\n]{{0,30}}?(at least|more than|exactly)?\s*{NUM_PAT}\s+sections?\b", p_low)
        if not m:
            return None
        rel_s = (m.group(1) or "at least").strip()
        n = parse_num(m.group(2))
        if n is None or n < 1 or n > 15:
            return None
        if rel_s == "more than":
            n = n + 1
            rel_s = "at least"
        # Require explicit markdown highlight mention (*...*) or highlight instruction
        asks_md = ("*" in prompt) or ("markdown" in p_low) or ("highlight" in p_low)
        if not asks_md:
            return None
        return {"type": c, "kind": "num_highlights", "n": n, "rel": rel_s}

    if c == "format:number of sections":
        m_n = re.search(rf"(at least|exactly)?\s*{NUM_PAT}\s+sections?\b", p_low)
        m_mk = re.search(r"(?:mark\w*|start\w*|begin\w*|label\w*|head\w*|titled?)\s+(?:each\s+section\s+)?(?:with|like)\s+['\"]?(SECTION|Section)\s*(?:X|1|\d)?['\"]?", prompt)
        if not (m_n and m_mk):
            return None
        n = parse_num(m_n.group(2))
        spliter = m_mk.group(1)
        if n is None or n < 2 or n > 10:
            return None
        return {"type": c, "kind": "multiple_sections", "section_spliter": spliter, "num_sections": n}

    if c == "content:number of placeholders":
        if re.search(r"placeholders?\s+(?:per|in each|for each)\s+(?:paragraph|quote|section|response)|each\s+(?:paragraph|quote|section|response|item)\s+(?:must|should)?\s*(?:have|contain|include)\b[^.\n]{0,40}\bplaceholder", p_low):
            return None
        m = re.search(rf"(at least|more than|exactly)?\s*{NUM_PAT}\s+placeholders?\b", p_low)
        if not m:
            return None
        rel_s = (m.group(1) or "at least").strip()
        n = parse_num(m.group(2))
        if n is None or n < 1 or n > 20:
            return None
        if rel_s == "more than":
            n = n + 1
        # Require prompt to mention brackets or placeholder format
        if not ("[" in prompt or "square bracket" in p_low or "placeholder" in p_low):
            return None
        return {"type": c, "kind": "num_placeholders", "n": n}

    if c == "content:include a postscript":
        if "postscript" not in p_low and "p.s." not in p_low and "p.p.s." not in p_low:
            return None
        m = re.search(r"(?:postscript|p\.?p?\.?s\.?)[^.\n]{0,40}?(?:starting|beginning)\s+with\s+['\"]?(P\.P\.S\.|P\.S\.)['\"]?", prompt, re.IGNORECASE)
        if m:
            ps_marker = m.group(1).upper()
        elif "p.p.s." in p_low:
            ps_marker = "P.P.S."
        elif "p.s." in p_low:
            ps_marker = "P.S."
        else:
            return None  # Reject vague prompts that don't specify P.S. / P.P.S.
        return {"type": c, "kind": "postscript", "marker": ps_marker}

    if c == "keywords:exclude words":
        m = re.search(r"(?:exclud\w*|without|avoid\w*|do not (?:include|use)|not (?:include|use|contain)|forbidden)[^.\n]{0,180}", prompt, re.IGNORECASE)
        if not m:
            return None
        quoted = re.findall(r'["\'“”‘’]([A-Za-z][A-Za-z0-9\- ]{0,30})["\'“”‘’]', m.group(0))
        quoted = [q.strip(" ,.;:!?") for q in quoted if q.strip(" ,.;:!?")]
        if not quoted:
            return None
        return {"type": c, "kind": "forbidden_words", "forbidden_words": quoted}

    if c == "include keywords":
        m = re.search(r"(?:includ\w*|contain\w*|incorporat\w*|use the (?:word|keyword|term|phrase)s?)[^.\n]{0,200}", prompt, re.IGNORECASE)
        if not m:
            return None
        quoted = re.findall(r'["\'“”‘’]([A-Za-z][A-Za-z0-9\- ]{0,30})["\'“”‘’]', m.group(0))
        quoted = [q.strip(" ,.;:!?") for q in quoted if q.strip(" ,.;:!?")]
        if not quoted:
            return None
        return {"type": c, "kind": "keywords", "keywords": quoted}

    if c == "keywords:frequency":
        if re.search(r"(?:each|every)\s+(?:sentence|paragraph)\s+must\s+(?:include|contain|use)", p_low):
            return None
        m = re.search(
            rf"(?:word|keyword|term|phrase)\s+[\"']([A-Za-z][A-Za-z\-]{{1,25}})[\"'][^.\n]{{0,45}}?{REL_PAT}?\s*{NUM_PAT}\s+times?\b",
            prompt,
            re.IGNORECASE,
        )
        if not m:
            return None
        kw = m.group(1).strip()
        rel_s = (m.group(2) or "at least").strip().lower()
        n = parse_num(m.group(3))
        if n is None or n < 1 or n > 30:
            return None
        return {"type": c, "kind": "keyword_freq", "keyword": kw, "rel": rel_s, "n": n}

    if c == "keywords:letter frequency":
        if re.search(r"(?:each|every)\s+(?:sentence|paragraph)\s+must\s+(?:include|contain|use)", p_low):
            return None
        m = re.search(rf"letter\s+['\"]([a-zA-Z])['\"][^.\n]{{0,45}}?{REL_PAT}?\s*{NUM_PAT}\s+times?\b", p_low)
        if not m:
            return None
        ch = m.group(1).lower()
        rel_s = (m.group(2) or "at least").strip()
        n = parse_num(m.group(3))
        if n is None or n < 1 or n > 100:
            return None
        return {"type": c, "kind": "letter_freq", "letter": ch, "rel": rel_s, "n": n}

    if c == "case: frequency of capital words":
        if re.search(r"(?:in\s+each|per|for\s+each)\s+(?:paragraph|sentence)", p_low):
            return None
        m = re.search(
            rf"{REL_PAT}?\s*{NUM_PAT}\s+(?:words?\s+in\s+(?:all\s+)?capital(?:\s+letters?)?|all[\s-]capital\s+words?|capitalized\s+words?)\b",
            p_low,
        )
        if not m:
            m = re.search(
                rf"number\s+of\s+words?\s+in\s+all\s+capital\s+letters?\s+(?:is|should\s+be|must\s+be)\s+{REL_PAT}?\s*{NUM_PAT}\b",
                p_low,
            )
        if not m:
            return None
        rel_s = (m.group(1) or "exact").strip()
        n = parse_num(m.group(2))
        if n is None or n < 1 or n > 50:
            return None
        return {"type": c, "kind": "capital_word_freq", "rel": rel_s, "n": n}

    if c == "response language":
        for lang_name, code in LANG_NAME_TO_CODE.items():
            if re.search(rf"\bin\s+{lang_name}\b|\b{lang_name}\s+language\b", p_low):
                return {"type": c, "kind": "response_language", "lang": lang_name, "code": code}
        return None

    if c == "specific ending":
        if re.search(r"each\s+(?:summary|paragraph|section|response)\s+should\s+end", p_low):
            return None
        m = re.search(
            r"end(?:ing)?\s+(?:your\s+(?:entire\s+)?response\s+)?with\s+(?:the\s+(?:exact\s+)?(?:phrase|sentence|words?|line)\s*:?\s*)?[\"']([^\"']{4,120})[\"']",
            prompt,
            re.IGNORECASE,
        )
        if not m:
            return None
        end_phrase = m.group(1).strip()
        return {"type": c, "kind": "end_checker", "end_phrase": end_phrase}

    return None


def eval_rel(val: int, rel: str, n: int) -> bool:
    if rel in ("at least", "no fewer than", "not fewer than", "no less than", "not less than"):
        return val >= n
    if rel in ("more than", "over"):
        return val > n
    if rel in ("at most", "no more than", "not more than"):
        return val <= n
    if rel in ("less than", "fewer than", "under"):
        return val < n
    return val == n


def check_spec_strict(spec: dict, response: str) -> bool:
    """Strictly evaluate one parsed constraint specification using official Google IFEval checkers."""
    if not response or not response.strip():
        return False
    k = spec["kind"]
    if k == "no_comma":
        chk = if_inst.CommaChecker("punctuation:no_comma"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "english_capital":
        chk = if_inst.CapitalLettersEnglishChecker("change_case:english_capital"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "english_lowercase":
        chk = if_inst.LowercaseLettersEnglishChecker("change_case:english_lowercase"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "title":
        chk = if_inst.TitleChecker("detectable_format:title"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "json_format":
        chk = if_inst.JsonFormat("detectable_format:json_format"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "quotation":
        chk = if_inst.QuotationChecker("startend:quotation"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "two_responses":
        chk = if_inst.TwoResponsesChecker("combination:two_responses"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "constrained_response":
        chk = if_inst.ConstrainedResponseChecker("detectable_format:constrained_response"); chk.build_description()
        return bool(chk.check_following(response))
    if k == "repeat_prompt":
        chk = if_inst.RepeatPromptThenAnswer("combination:repeat_prompt")
        chk.build_description(prompt_to_repeat=spec["prompt_to_repeat"])
        return bool(chk.check_following(response))
    if k == "num_words":
        return eval_rel(int(if_util.count_words(response)), spec["rel"], int(spec["n"]))
    if k == "num_sentences":
        return eval_rel(int(if_util.count_sentences(response)), spec["rel"], int(spec["n"]))
    if k == "num_paragraphs":
        if spec.get("uses_star"):
            chk = if_inst.ParagraphChecker("length_constraints:number_paragraphs")
            chk.build_description(num_paragraphs=int(spec["n"]))
            return bool(chk.check_following(response))
        paras = [p.strip() for p in re.split(r"\n\s*\n", response.strip()) if p.strip()]
        return eval_rel(len(paras), spec["rel"], int(spec["n"]))
    if k == "nth_para_first_word":
        if spec.get("uses_star"):
            paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", response.strip()) if p.strip()]
        else:
            paras = [p.strip() for p in re.split(r"\n\s*\n", response.strip()) if p.strip()]
        if len(paras) != int(spec["num_paragraphs"]):
            return False
        nth_p = paras[int(spec["nth_paragraph"]) - 1]
        m = re.match(r"[^A-Za-z]*([A-Za-z][A-Za-z\-']*)", nth_p)
        return bool(m and m.group(1).lower() == spec["first_word"].lower())
    if k == "num_bullets":
        # Strict official Google BulletListChecker regex: lines starting with '* ' or '- '
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", response)
        return eval_rel(len(bullets), spec["rel"], int(spec["n"]))
    if k == "num_highlights":
        chk = if_inst.HighlightSectionChecker("detectable_format:number_highlighted_sections")
        chk.build_description(num_highlights=int(spec["n"]))
        return bool(chk.check_following(response))
    if k == "multiple_sections":
        chk = if_inst.SectionChecker("detectable_format:multiple_sections")
        chk.build_description(section_spliter=spec["section_spliter"], num_sections=int(spec["num_sections"]))
        return bool(chk.check_following(response))
    if k == "num_placeholders":
        chk = if_inst.PlaceholderChecker("detectable_content:number_placeholders")
        chk.build_description(num_placeholders=int(spec["n"]))
        return bool(chk.check_following(response))
    if k == "postscript":
        chk = if_inst.PostscriptChecker("detectable_content:postscript")
        chk.build_description(postscript_marker=spec["marker"])
        return bool(chk.check_following(response))
    if k == "forbidden_words":
        chk = if_inst.ForbiddenWords("keywords:forbidden_words")
        chk.build_description(forbidden_words=spec["forbidden_words"])
        return bool(chk.check_following(response))
    if k == "keywords":
        chk = if_inst.KeywordChecker("keywords:existence")
        chk.build_description(keywords=spec["keywords"])
        return bool(chk.check_following(response))
    if k == "keyword_freq":
        cnt = len(re.findall(rf"\b{re.escape(spec['keyword'])}\b", response, flags=re.IGNORECASE))
        return eval_rel(cnt, spec["rel"], int(spec["n"]))
    if k == "letter_freq":
        cnt = response.lower().count(spec["letter"])
        return eval_rel(cnt, spec["rel"], int(spec["n"]))
    if k == "capital_word_freq":
        # Match official CapitalWordFrequencyChecker: all-caps alpha tokens
        words = re.findall(r"\b[A-Za-z]+\b", response)
        cap_cnt = sum(1 for w in words if w.isupper() and len(w) >= 1)
        return eval_rel(cap_cnt, spec["rel"], int(spec["n"]))
    if k == "response_language":
        chk = if_inst.ResponseLanguageChecker("language:response_language")
        chk.build_description(language=spec["code"])
        return bool(chk.check_following(response))
    if k == "end_checker":
        chk = if_inst.EndChecker("startend:end_checker")
        chk.build_description(end_phrase=spec["end_phrase"])
        return bool(chk.check_following(response))
    return False


def check_all_strict(specs: List[dict], response: str) -> Tuple[bool, List[bool]]:
    flags = [check_spec_strict(s, response) for s in specs]
    return all(flags), flags


def load_test_exclusion_sets() -> Tuple[set, set]:
    """Load official 541 IFEval test prompts SOLELY for leak-exclusion assertions."""
    rows = [json.loads(line) for line in IFEVAL_TEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 541, f"Expected 541 official IFEval prompts, got {len(rows)}"
    held_norm = {normalized(r["prompt"]) for r in rows}
    held_prefix = {normalized(r["prompt"])[:80] for r in rows if len(normalized(r["prompt"])) >= 40}
    return held_norm, held_prefix


def cmd_audit_pool(args) -> None:
    t0 = time.time()
    CLEAN_WORK.mkdir(parents=True, exist_ok=True)
    held_norm, held_prefix = load_test_exclusion_sets()
    tbl = pq.read_table(RAW_TULU)
    seen_q = set(held_norm)

    counts = Counter()
    contradiction_reasons = Counter()
    unparsed_by_type = Counter()
    parsed_by_type = Counter()
    clean_by_type = Counter()
    clean_by_k = Counter()
    clean_rows: List[dict] = []

    for i in range(tbl.num_rows):
        counts["total_raw"] += 1
        rid = str(tbl["id"][i].as_py() or f"row{i}").strip()
        msgs = tbl["messages"][i].as_py()
        cnames = list(tbl["constraints"][i].as_py() or [])
        if not isinstance(msgs, list) or len(msgs) != 2:
            counts["dropped_not_2turn"] += 1
            continue
        if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            counts["dropped_bad_roles"] += 1
            continue
        u = str(msgs[0].get("content") or "").strip()
        orig_a = str(msgs[1].get("content") or "").strip()
        if not u or not orig_a or not cnames:
            counts["dropped_empty"] += 1
            continue
        nu = normalized(u)
        if nu in seen_q or nu[:80] in held_prefix:
            counts["dropped_test_leak_or_dup"] += 1
            continue
        seen_q.add(nu)

        # Prompt length guard (leave room for response within 1536 tokens)
        if len(u) > 2000:
            counts["dropped_long_prompt"] += 1
            continue

        contra = has_contradictory_constraints(cnames, u)
        if contra is not None:
            counts["dropped_contradiction"] += 1
            contradiction_reasons[contra] += 1
            continue

        specs = []
        all_ok = True
        for cn in cnames:
            sp = parse_single_constraint(cn, u)
            if sp is None:
                unparsed_by_type[cn.strip()] += 1
                all_ok = False
            else:
                parsed_by_type[cn.strip()] += 1
                specs.append(sp)
        if not all_ok:
            counts["dropped_unparsed_or_bad_syntax"] += 1
            continue

        # Also evaluate original tulu-3 answer for reference baseline!
        orig_pass, _ = check_all_strict(specs, orig_a)
        if orig_pass:
            counts["clean_pool_orig_tulu_pass"] += 1
        counts["clean_pool_total"] += 1
        clean_by_k[len(specs)] += 1
        for cn in cnames:
            clean_by_type[cn.strip()] += 1

        clean_rows.append({
            "id": rid,
            "hash": stable_hash("step1_clean_if_pool", rid),
            "prompt": u,
            "constraints": [c.strip() for c in cnames],
            "specs": specs,
            "orig_tulu_strict_pass": bool(orig_pass),
        })

    # Deterministic order: prioritize k=3, k=2, k=1 stratified so multi-constraint prompts are rich
    clean_rows.sort(key=lambda r: r["hash"])
    cand_path = CLEAN_WORK / "clean_pool_all.jsonl"
    cand_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_rows), encoding="utf-8")

    audit = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "raw_parquet": str(RAW_TULU),
        "elapsed_s": round(time.time() - t0, 1),
        "counts": dict(counts),
        "orig_tulu_strict_pass_rate_in_clean_pool": round(
            counts["clean_pool_orig_tulu_pass"] / max(counts["clean_pool_total"], 1), 4
        ),
        "clean_by_constraint_count": dict(sorted(clean_by_k.items())),
        "clean_by_type": dict(clean_by_type.most_common()),
        "parsed_individual_by_type": dict(parsed_by_type.most_common()),
        "unparsed_individual_by_type": dict(unparsed_by_type.most_common()),
        "contradiction_reasons": dict(contradiction_reasons.most_common()),
    }
    audit_path = CLEAN_WORK / "pool_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[AUDIT-POOL] DONE in {audit['elapsed_s']}s | clean_pool={counts['clean_pool_total']} / {counts['total_raw']}")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


def cmd_generate(args) -> None:
    """Run Base Qwen3.5-4B (1 greedy + N stochastic) via vLLM on stratified clean pool and strictly verify."""
    from vllm import LLM, SamplingParams

    t0 = time.time()
    pool_path = CLEAN_WORK / "clean_pool_all.jsonl"
    assert pool_path.is_file(), f"Run audit-pool first: {pool_path} missing"
    all_rows = [json.loads(line) for line in pool_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Select stratified target_prompts (prioritizing k=2 & k=3 prompts + ensuring all types well-represented)
    by_k = defaultdict(list)
    for r in all_rows:
        by_k[len(r["specs"])].append(r)
    # Take up to target_prompts: prefer all k=3, then k=2, then k=1 (capped cleanly if pool > target_prompts)
    max_p = int(args.max_prompts)
    if len(all_rows) <= max_p:
        selected = all_rows
    else:
        # Balanced quota: ~35% k=3, ~40% k=2, ~25% k=1 (backfilling from remaining if any bucket is smaller)
        q3 = min(len(by_k[3]), int(max_p * 0.35))
        q2 = min(len(by_k[2]), int(max_p * 0.40))
        q1 = min(len(by_k[1]), max_p - q3 - q2)
        selected = by_k[3][:q3] + by_k[2][:q2] + by_k[1][:q1]
        if len(selected) < max_p:
            used = {r["id"] for r in selected}
            for k in (3, 2, 1):
                for r in by_k[k]:
                    if r["id"] not in used and len(selected) < max_p:
                        selected.append(r)
                        used.add(r["id"])
    print(
        f"[GEN] Selected {len(selected)} clean prompts (k_dist={dict(Counter(len(r['specs']) for r in selected))}) "
        f"| greedy=1 + sampled N={args.n_samples} (temp={args.temp}, top_p={args.top_p})",
        flush=True,
    )

    out_jsonl = CLEAN_WORK / "verified_rollouts.jsonl"
    done_ids = set()
    if out_jsonl.is_file() and not args.overwrite:
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])
        print(f"[GEN] Resuming: {len(done_ids)} prompts already processed in {out_jsonl}", flush=True)
    todo = [r for r in selected if r["id"] not in done_ids]
    if not todo:
        print("[GEN] All prompts already generated & verified!", flush=True)
        return

    tokenizer = load_tokenizer(str(BASE_MODEL), "qwen35_4b", local_files_only=True)

    llm = LLM(
        model=str(BASE_MODEL),
        dtype="bfloat16",
        gpu_memory_utilization=float(args.gpu_mem_util),
        max_model_len=int(args.max_model_len),
        seed=int(args.seed),
    )

    sp_greedy = SamplingParams(temperature=0.0, max_tokens=int(args.max_gen_tokens), seed=int(args.seed))
    sp_sample = SamplingParams(
        n=int(args.n_samples),
        temperature=float(args.temp),
        top_p=float(args.top_p),
        max_tokens=int(args.max_gen_tokens),
        seed=int(args.seed) + 1000,
    )

    # Process in chunks of 500 prompts for incremental checkpointing and fast verification!
    chunk_sz = int(args.chunk_size)
    stats = Counter()
    mode = "a" if (out_jsonl.is_file() and not args.overwrite) else "w"
    with out_jsonl.open(mode, encoding="utf-8") as fh:
        for start in range(0, len(todo), chunk_sz):
            tc = time.time()
            chunk = todo[start : start + chunk_sz]
            convs = [[{"role": "user", "content": r["prompt"]}] for r in chunk]

            # 1. Greedy rollout (1 per prompt)
            outs_g = llm.chat(
                convs,
                sampling_params=sp_greedy,
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=False,
            )

            # Check greedy pass first! Only need stochastic N-sampling if greedy FAILED OR args.sample_all
            need_sample_idx = []
            greedy_results = []
            for idx, (r, og) in enumerate(zip(chunk, outs_g)):
                g_txt = (og.outputs[0].text or "").strip()
                g_hit = og.outputs[0].finish_reason == "length"
                g_ok, g_flags = check_all_strict(r["specs"], g_txt) if (not g_hit and g_txt) else (False, [False] * len(r["specs"]))
                # Check length within MAX_TRAIN_TOKENS
                g_tok_ok = False
                if g_ok:
                    row_tmp = conversation(f"ifeval:{r['id']}", r["id"], [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": g_txt}])
                    ids_tmp, _ = decision_tokens(tokenizer, "qwen35_4b", canonical_messages(row_tmp)[:1], canonical_messages(row_tmp)[1], tools=None)
                    g_tok_ok = (len(ids_tmp) <= MAX_TRAIN_TOKENS)
                    if not g_tok_ok:
                        g_ok = False
                greedy_results.append((g_txt, g_ok, g_flags, g_hit))
                if (not g_ok) or args.sample_all:
                    need_sample_idx.append(idx)

            # 2. Stochastic Best-of-N rollouts on greedy-failed (or all) prompts
            sample_map: Dict[int, Any] = {}
            if need_sample_idx:
                sub_convs = [convs[idx] for idx in need_sample_idx]
                outs_s = llm.chat(
                    sub_convs,
                    sampling_params=sp_sample,
                    chat_template_kwargs={"enable_thinking": False},
                    use_tqdm=False,
                )
                for idx, os_out in zip(need_sample_idx, outs_s):
                    sample_map[idx] = os_out

            # 3. Verify & select best strict-passing response per prompt
            for idx, r in enumerate(chunk):
                g_txt, g_ok, g_flags, g_hit = greedy_results[idx]
                passing_samples: List[Tuple[int, str, float]] = []  # (token_len, text, avg_logprob)
                n_sample_pass = 0
                if idx in sample_map:
                    for cand in sample_map[idx].outputs:
                        if cand.finish_reason == "length":
                            continue
                        stxt = (cand.text or "").strip()
                        if not stxt:
                            continue
                        sok, _ = check_all_strict(r["specs"], stxt)
                        if not sok:
                            continue
                        row_tmp = conversation(f"ifeval:{r['id']}", r["id"], [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": stxt}])
                        ids_tmp, _ = decision_tokens(tokenizer, "qwen35_4b", canonical_messages(row_tmp)[:1], canonical_messages(row_tmp)[1], tools=None)
                        if len(ids_tmp) > MAX_TRAIN_TOKENS:
                            continue
                        n_sample_pass += 1
                        # Prefer highest cumulative mean logprob (= most on-policy verified response!)
                        cum_lp = float(cand.cumulative_logprob or -1e9)
                        n_out_toks = max(len(cand.token_ids), 1)
                        passing_samples.append((len(ids_tmp), stxt, cum_lp / n_out_toks))

                chosen_source = None
                chosen_text = None
                if (not g_ok) and passing_samples:
                    # Hard recovery! Pick highest mean-logprob (most on-policy) strict-passing rollout
                    passing_samples.sort(key=lambda x: -x[2])
                    chosen_source = "hard_recovery_best_of_n"
                    chosen_text = passing_samples[0][1]
                    stats["hard_recovery_pass"] += 1
                elif g_ok:
                    chosen_source = "greedy_pass"
                    chosen_text = g_txt
                    stats["greedy_pass"] += 1
                else:
                    chosen_source = "all_failed"
                    stats["all_failed"] += 1

                stats["processed"] += 1
                rec = {
                    "id": r["id"],
                    "hash": r["hash"],
                    "prompt": r["prompt"],
                    "constraints": r["constraints"],
                    "specs": r["specs"],
                    "n_constraints": len(r["specs"]),
                    "orig_tulu_strict_pass": r["orig_tulu_strict_pass"],
                    "greedy_pass": bool(g_ok),
                    "greedy_hit_max": bool(g_hit),
                    "n_sample_pass": int(n_sample_pass),
                    "chosen_source": chosen_source,
                    "chosen_response": chosen_text,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(
                f"[GEN] Chunk {start + len(chunk)}/{len(todo)} done in {time.time()-tc:.1f}s | "
                f"greedy_pass={stats['greedy_pass']} hard_recovery={stats['hard_recovery_pass']} "
                f"failed={stats['all_failed']} total_usable={stats['greedy_pass'] + stats['hard_recovery_pass']}",
                flush=True,
            )

    print(f"[GEN] ALL DONE in {time.time()-t0:.1f}s | stats={dict(stats)}", flush=True)


def compute_base_nll_sample(rows: List[dict], tokenizer, n_eval: int = 300) -> dict:
    """Verify low on-policy Base NLL on a 300-row sample of the cleaned dataset."""
    from transformers import AutoModelForImageTextToText

    device = torch.device("cuda:0")
    model = AutoModelForImageTextToText.from_pretrained(
        str(BASE_MODEL), dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
    )
    model.eval()
    sub = rows[:n_eval]
    tot_nll, tot_tok = 0.0, 0
    ex_nlls = []
    with torch.no_grad():
        for r in sub:
            canon = canonical_messages(r)
            ids, labels = decision_tokens(tokenizer, "qwen35_4b", canon[:1], canon[1], tools=None)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            lbl = torch.tensor([labels], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
            shift_y = lbl[:, 1:]
            valid = shift_y != -100
            if int(valid.sum().item()) == 0:
                continue
            loss_sum = torch.nn.functional.cross_entropy(logits[valid], shift_y[valid], reduction="sum").item()
            nt = int(valid.sum().item())
            tot_nll += loss_sum
            tot_tok += nt
            ex_nlls.append(loss_sum / nt)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ex_nlls.sort()
    return {
        "n_examples": len(ex_nlls),
        "total_tokens": tot_tok,
        "token_weighted_nll": round(tot_nll / max(tot_tok, 1), 4),
        "example_mean_nll": round(sum(ex_nlls) / max(len(ex_nlls), 1), 4),
        "example_median_nll": round(ex_nlls[len(ex_nlls) // 2], 4) if ex_nlls else 0.0,
        "example_p90_nll": round(ex_nlls[int(0.9 * len(ex_nlls))], 4) if ex_nlls else 0.0,
    }


def cmd_build(args) -> None:
    """Build final 3,800 train / 200 val cleaned IF dataset + SkillVec tokenization + full audit receipt."""
    t0 = time.time()
    in_path = CLEAN_WORK / "verified_rollouts.jsonl"
    assert in_path.is_file(), f"Run generate first: {in_path} missing"
    held_norm, held_prefix = load_test_exclusion_sets()
    tokenizer = load_tokenizer(str(BASE_MODEL), "qwen35_4b", local_files_only=True)

    all_recs = [json.loads(line) for line in in_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    usable = [r for r in all_recs if r.get("chosen_response") and r["chosen_source"] in ("hard_recovery_best_of_n", "greedy_pass")]
    print(f"[BUILD] Loaded {len(all_recs)} rolled-out prompts, {len(usable)} strictly verified usable.", flush=True)
    assert len(usable) >= TARGET_TOTAL, f"Only {len(usable)} usable verified rows, need {TARGET_TOTAL}!"

    # Safety/refusal sanity filter: exclude any rare response that is an empty refusal or borderline langdetect flip
    filtered = []
    dropped_refusal = 0
    dropped_reverify = 0
    for r in usable:
        txt = r["chosen_response"].strip()
        if len(txt) < 10:
            continue
        if re.search(r"^(i'?m sorry|i cannot|i can't|as an ai|i apologize,?\s+but i cannot)", txt.lower()[:120]):
            dropped_refusal += 1
            continue
        # Re-verify strict pass deterministically (drops rare short-text langdetect edge cases cleanly)
        ok, _ = check_all_strict(r["specs"], txt)
        if not ok:
            dropped_reverify += 1
            continue
        # Re-verify ZERO overlap with official 541 test prompts!
        nu = normalized(r["prompt"])
        assert nu not in held_norm and nu[:80] not in held_prefix, f"TEST LEAK DETECTED: {r['id']}"
        filtered.append(r)

    print(
        f"[BUILD] After final deterministic re-verify & refusal filter: {len(filtered)} usable "
        f"(dropped_refusal={dropped_refusal}, dropped_reverify_langdetect={dropped_reverify})",
        flush=True,
    )
    assert len(filtered) >= TARGET_TOTAL, f"Only {len(filtered)} after safety filter, need {TARGET_TOTAL}"

    # Priority selection for maximum positive-gain learning signal + broad constraint diversity:
    #   Tier 1: ALL hard_recovery_best_of_n (greedy FAIL -> stochastic PASS) — strongest STaR gain signal!
    #   Tier 2: Greedy-pass multi-constraint (k=3, then k=2, then k=1) stratified by rarest constraint types first!
    hard_recs = [r for r in filtered if r["chosen_source"] == "hard_recovery_best_of_n"]
    greedy_recs = [r for r in filtered if r["chosen_source"] == "greedy_pass"]
    hard_recs.sort(key=lambda r: (-r["n_constraints"], r["hash"]))
    greedy_recs.sort(key=lambda r: (-r["n_constraints"], r["hash"]))

    selected: List[dict] = []
    if len(hard_recs) >= TARGET_TOTAL:
        selected = hard_recs[:TARGET_TOTAL]
    else:
        selected.extend(hard_recs)
        need = TARGET_TOTAL - len(selected)
        # Greedily balance constraint-type representation when filling remaining slots from greedy_recs
        type_counts = Counter(c for r in selected for c in r["constraints"])
        rem = list(greedy_recs)
        # Prioritize higher k (k=3, k=2) and rarer constraint types
        rem.sort(key=lambda r: (-r["n_constraints"], min(type_counts[c] for c in r["constraints"]), r["hash"]))
        selected.extend(rem[:need])

    assert len(selected) == TARGET_TOTAL
    sel_sources = Counter(r["chosen_source"] for r in selected)
    sel_k = Counter(r["n_constraints"] for r in selected)
    sel_types = Counter(c for r in selected for c in r["constraints"])
    sel_orig_pass = sum(1 for r in selected if r["orig_tulu_strict_pass"])

    convs = [
        conversation(
            f"ifeval:{r['id']}",
            r["id"],
            [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["chosen_response"]}],
        )
        for r in selected
    ]
    train, val = split_by_group("ifeval_clean_v2", convs, validation_groups=TARGET_VAL)
    assert len(train) == TARGET_TRAIN and len(val) == TARGET_VAL

    # Base NLL verification on 300 cleaned train rows (optional GPU check)
    nll_stats = None
    if not args.skip_nll and torch.cuda.is_available():
        print("[BUILD] Measuring Base Qwen3.5-4B NLL on 300 cleaned training examples...", flush=True)
        nll_stats = compute_base_nll_sample(train, tokenizer, n_eval=300)
        print(f"[BUILD] Cleaned Base NLL: {nll_stats}", flush=True)

    receipt = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "skill": "ifeval_clean_v2",
        "method": "strict_official_syntax_filter + on_policy_qwen35_4b_best_of_n_rejection_sampling",
        "source": "allenai/tulu-3-sft-personas-instruction-following",
        "source_sha256": sha256(RAW_TULU),
        "zero_test_overlap_verified": True,
        "strict_checker_pass_rate": 1.0,
        "dropped_refusal_responses": dropped_refusal,
        "dropped_reverify_borderline": dropped_reverify,
        "total_rolled_out": len(all_recs),
        "total_usable_strict_verified": len(usable),
        "selected_total": TARGET_TOTAL,
        "selected_train": len(train),
        "selected_val": len(val),
        "selected_by_source": dict(sel_sources),
        "selected_by_constraint_count": dict(sorted(sel_k.items())),
        "selected_orig_tulu_strict_pass_rate": round(sel_orig_pass / TARGET_TOTAL, 4),
        "selected_by_constraint_type": dict(sel_types.most_common()),
        "base_nll_300_cleaned": nll_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }

    if CONV_V2.exists():
        shutil.rmtree(CONV_V2)
    write_conv(CONV_V2, train, val, receipt)
    (CLEAN_WORK / "clean_if_v2_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[BUILD] Wrote cleaned conversations -> {CONV_V2}", flush=True)

    # Tokenize with exact SkillVec pipeline (max_length=65536 matching Route 3)
    if TOK_V2.exists():
        shutil.rmtree(TOK_V2)
    m = sv_build(
        model="qwen35_4b",
        base=BASE_MODEL,
        train_path=CONV_V2 / "train.jsonl",
        validation_path=CONV_V2 / "validation.jsonl",
        max_length=65536,
        out=TOK_V2,
    )
    print(f"[BUILD] Tokenized -> {TOK_V2} | splits={m['splits']}", flush=True)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit-pool")

    pg = sub.add_parser("generate")
    pg.add_argument("--max-prompts", type=int, default=7500)
    pg.add_argument("--n-samples", type=int, default=8)
    pg.add_argument("--temp", type=float, default=0.7)
    pg.add_argument("--top-p", type=float, default=0.95)
    pg.add_argument("--max-gen-tokens", type=int, default=1280)
    pg.add_argument("--max-model-len", type=int, default=8192)
    pg.add_argument("--gpu-mem-util", type=float, default=0.52)
    pg.add_argument("--chunk-size", type=int, default=500)
    pg.add_argument("--seed", type=int, default=2026)
    pg.add_argument("--sample-all", action="store_true")
    pg.add_argument("--overwrite", action="store_true")

    pb = sub.add_parser("build")
    pb.add_argument("--skip-nll", action="store_true")

    args = ap.parse_args()
    if args.cmd == "audit-pool":
        cmd_audit_pool(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "build":
        cmd_build(args)


if __name__ == "__main__":
    main()
