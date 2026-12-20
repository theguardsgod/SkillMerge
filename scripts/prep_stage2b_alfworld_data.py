#!/usr/bin/env python3
"""Prepare Stage-2B ALFWorld 5-skill + Joint tokenized datasets for Qwen3.5-9B (enable_thinking=True).

Reads the exact same training data used by ParametricSkills / LatentSkill / skill2steer:
  /data/liuchenyu/skill2steer/data/alfworld_clean_onpolicy/train.json
Filters the 4,997 ALFWorld rows into the 5 ALFWorld task skills:
  pick_and_place, cool, clean, heat, look_at_obj_in_light
Deduplicates exact identical conversations per skill (matching upstream safety.py) and groups by
ALFWorld task instruction (`Your task is to: ...`) so no problem/episode leaks across train/val.
Tokenizes via upstream skillvec.examples.build (qwen35_9b, enable_thinking=True) and pools into joint_alf5.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/data/liuchenyu/SkillMerge/scripts")
from build_qwen35_9b_p import register_qwen35_9b  # noqa: E402
from skillvec import data as sv_data, examples as sv_examples  # noqa: E402

SRC_JSON = Path("/data/liuchenyu/skill2steer/data/alfworld_clean_onpolicy/train.json")
BASE_MODEL = Path("/data/liuchenyu/models/Qwen3.5-9B")
SM_WORK = Path("/data/liuchenyu/SkillMerge/work")
CONV_ROOT = SM_WORK / "conversations/alfworld5"
TOK_ROOT = SM_WORK / "tokenized/qwen35_9b"

SKILL_HEADERS = {
    "pick_and_place": "### Pick And Place Skills",
    "cool": "### Cool Skills",
    "clean": "### Clean Skills",
    "heat": "### Heat Skills",
    "look_at_obj_in_light": "### Look At Obj In Light Skills",
}
TASK_RE = re.compile(r"Your task is to:\s*([^\n]+)")


def detect_skill(context: str) -> str | None:
    for skill, header in SKILL_HEADERS.items():
        if header in context:
            return skill
    return None


def extract_group_key(skill: str, user_content: str) -> str:
    m = TASK_RE.search(user_content)
    task = m.group(1).strip().lower() if m else user_content[:200]
    th = hashlib.sha256(f"{skill}|{task}".encode("utf-8")).hexdigest()[:16]
    return f"{skill}:{th}"


def main() -> None:
    register_qwen35_9b(thinking=True)
    raw = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    by_skill: dict[str, list[dict]] = {s: [] for s in SKILL_HEADERS}
    seen_conv: dict[str, set[str]] = {s: set() for s in SKILL_HEADERS}
    dup_counts: dict[str, int] = {s: 0 for s in SKILL_HEADERS}

    for idx, row in enumerate(raw):
        skill = detect_skill(row["context"])
        if skill is None:
            continue
        convs = row["conversations"]
        assert len(convs) >= 2 and convs[0]["role"] == "user" and convs[-1]["role"] == "assistant"
        messages = [{"role": m["role"], "content": str(m["content"])} for m in convs]
        conv_sig = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if conv_sig in seen_conv[skill]:
            dup_counts[skill] += 1
            continue
        seen_conv[skill].add(conv_sig)
        gid = extract_group_key(skill, messages[0]["content"])
        by_skill[skill].append(sv_data.conversation(f"alf:{skill}:{idx}:{conv_sig[:12]}", gid, messages))

    summary = {}
    for skill, rows in by_skill.items():
        assert len(rows) > 0, f"Empty skill: {skill}"
        cdir = CONV_ROOT / skill
        if not (cdir / "train.jsonl").exists():
            n_groups = len({r["group_id"] for r in rows})
            val_groups = max(1, round(0.05 * n_groups))
            train, val = sv_data.split_by_group(f"alf_{skill}", rows, validation_groups=val_groups)
            sv_data.write(
                cdir,
                train,
                val,
                {
                    "skill": skill,
                    "source": str(SRC_JSON),
                    "kept_rows": len(rows),
                    "dropped_exact_duplicates": dup_counts[skill],
                    "unique_task_groups": n_groups,
                    "train_rows": len(train),
                    "val_rows": len(val),
                },
            )
            print(
                f"[CONV] {skill}: kept={len(rows)} dups={dup_counts[skill]} groups={n_groups} "
                f"train={len(train)} val={len(val)}",
                flush=True,
            )
        tdir = TOK_ROOT / skill
        if not (tdir / "manifest.json").exists():
            manifest = sv_examples.build(
                "qwen35_9b",
                BASE_MODEL,
                cdir / "train.jsonl",
                cdir / "validation.jsonl",
                max_length=16384,
                out=tdir,
            )
        else:
            manifest = json.loads((tdir / "manifest.json").read_text())
        summary[skill] = {
            "train_examples": manifest["splits"]["train"]["examples"],
            "val_examples": manifest["splits"]["validation"]["examples"],
            "train_max_len": manifest["splits"]["train"]["max_length"],
            "train_sup_tokens": manifest["splits"]["train"]["supervised_tokens"],
            "dropped_dups": dup_counts[skill],
        }
        print(f"[TOK] {skill}: {summary[skill]}", flush=True)

    jdir = TOK_ROOT / "joint_alf5"
    if not (jdir / "manifest.json").exists():
        jmanifest = sv_examples.pool(TOK_ROOT, list(SKILL_HEADERS.keys()), jdir)
    else:
        jmanifest = json.loads((jdir / "manifest.json").read_text())
    summary["joint_alf5"] = jmanifest["splits"]
    (TOK_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PREP_STAGE2B_DATA_OK", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
