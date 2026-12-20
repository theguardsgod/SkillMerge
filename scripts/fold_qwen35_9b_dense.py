#!/usr/bin/env python3
"""Fold a dense Stage-2B merge recipe (TIES or MagMax) into Qwen3.5-9B base weights via upstream skillvec.materialize."""
from __future__ import annotations

import sys

sys.path[:0] = [
    "/data/liuchenyu/SkillVec/src",
    "/data/liuchenyu/SkillMerge/scripts",
]
from build_qwen35_9b_p import register_qwen35_9b  # noqa: E402
from skillvec import materialize  # noqa: E402


def main() -> None:
    register_qwen35_9b(thinking=True)
    materialize.main(sys.argv[1:])


if __name__ == "__main__":
    main()
