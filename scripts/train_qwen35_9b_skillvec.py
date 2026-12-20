#!/usr/bin/env python3
"""Train one Qwen3.5-9B LoRA adapter via upstream skillvec.train (exact paper recipe, thinking=True).

Dynamically registers qwen35_9b without modifying upstream SkillVec, and defaults
--max-seq-length to 16384 to match prep_stage2b_alfworld_data.py's manifest budget.
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/data/liuchenyu/SkillMerge/scripts")
from build_qwen35_9b_p import register_qwen35_9b  # noqa: E402
from skillvec import train as sv_train  # noqa: E402


def main() -> None:
    register_qwen35_9b(thinking=True)
    argv = list(sys.argv[1:])
    if "--max-seq-length" not in argv:
        argv += ["--max-seq-length", "16384"]
    sv_train.main(argv)


if __name__ == "__main__":
    main()
