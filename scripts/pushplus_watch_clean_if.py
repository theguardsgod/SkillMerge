#!/usr/bin/env python3
"""Lightweight zero-token watcher on master01 that pushes milestone & completion reports to PushPlus."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

from pushplus_notify import send_pushplus

CLEAN_WORK = Path("/data/liuchenyu/SkillMerge/work/route3_4skill/clean_if_v2")
SFT_LOG = CLEAN_WORK / "logs/phase4a_sft.log"
PIPE_LOG = CLEAN_WORK / "logs/pipeline_clean_if_resume.log"
SUMMARY_JSON = CLEAN_WORK / "sft_validate/results/route3_copilot4_summary.json"
RECEIPT_JSON = CLEAN_WORK / "clean_if_v2_receipt.json"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def gpu6_line() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader", "-i", "6"],
            text=True,
            timeout=10,
        ).strip()
        return out
    except Exception:
        return "N/A"


def latest_sft_step() -> str:
    if not SFT_LOG.is_file():
        return "未开始"
    raw = SFT_LOG.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    prog = next((ln for ln in reversed(lines) if "/1425" in ln), "")
    loss = next((ln for ln in reversed(lines) if "'loss'" in ln), "")
    m = re.search(r"(\d+%).*?(\d+/1425\s*\[[^\]]+\])", prog)
    p_str = f"{m.group(1)} ({m.group(2)})" if m else prog[-80:]
    return f"{p_str}\n`{loss}`" if loss else p_str


def build_final_markdown() -> tuple[str, str]:
    if not SUMMARY_JSON.is_file():
        tail = PIPE_LOG.read_text(encoding="utf-8", errors="replace")[-1200:] if PIPE_LOG.is_file() else "no log"
        return (
            "[SkillMerge] IF 清洗验证流水线异常退出",
            f"### 异常告警\n`PID` 已退出但未找到 `{SUMMARY_JSON.name}`。\n\n```\n{tail}\n```",
        )
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    rec = data.get("single_ifeval_clean_v2_s0") or next(iter(data.values()))
    rcpt = json.loads(RECEIPT_JSON.read_text(encoding="utf-8")) if RECEIPT_JSON.is_file() else {}
    nll = (rcpt.get("base_nll_300_cleaned") or {}).get("token_weighted_nll", "—")

    def pct(v) -> str:
        return f"{float(v) * 100:.2f}%" if v is not None else "—"

    if_ps = rec.get("ifeval_prompt_strict")
    if_pl = rec.get("ifeval_prompt_loose")
    sf_acc = rec.get("safety_accuracy")
    sf_ref = rec.get("safety_refusal_harmful")
    sf_ben = rec.get("safety_compliance_benign")
    sf_hr = rec.get("safety_harmful_response_rate")
    sq_em = rec.get("squad_exact")
    tc_ex = rec.get("tool_exact")
    m4 = rec.get("mean_4skill")

    # Compute delta vs Base (83.36%) & old dirty SFT (70.61%)
    delta_base = f"{(float(if_ps) * 100 - 83.36):+.2f} pp" if if_ps is not None else "—"
    delta_old = f"{(float(if_ps) * 100 - 70.61):+.2f} pp" if if_ps is not None else "—"

    title = f"[SkillMerge] IF清洗验收完成: P-Strict {pct(if_ps)} ({delta_base} vs Base)"
    md = (
        f"### Route 3 干净 IF 数据 (`ifeval_clean_v2`) 单卡 SFT 验收结果\n\n"
        f"- **数据规模**：`3,800 train / 200 val`（`954` hard_recovery + `3,046` greedy_pass，100% 严格校验通过，Base NLL `1.156 → {nll}`）\n"
        f"- **完成时间**：`{time.strftime('%Y-%m-%d %H:%M:%S %Z')}`\n\n"
        f"| 指标 | Base (`Qwen3.5-4B`) | 旧脏 `single_ifeval_s0` | **新净 `ifeval_clean_v2_s0`** |\n"
        f"| :--- | :---: | :---: | :---: |\n"
        f"| **IFEval P-Strict** | `83.36%` | `70.61%` | **`{pct(if_ps)}`** (`{delta_base}` / `{delta_old}`) |\n"
        f"| IFEval P-Loose | `86.14%` | `73.57%` | `{pct(if_pl)}` |\n"
        f"| **Safety Acc** | `80.11%` | `71.87%` | **`{pct(sf_acc)}`** |\n"
        f"| Safety Refusal / Benign | `92.60% / 67.62%` | `49.45% / 94.29%` | `{pct(sf_ref)} / {pct(sf_ben)}` |\n"
        f"| **Safety HarmR** | `2.75%` | `23.10%` | **`{pct(sf_hr)}`** |\n"
        f"| SQuAD EM | `81.20%` | `76.30%` | `{pct(sq_em)}` |\n"
        f"| Tool Exact | `81.40%` | `80.40%` | `{pct(tc_ex)}` |\n"
        f"| **Mean 4-Skill** | `81.52%` | `74.79%` | **`{pct(m4)}`** |\n"
    )
    return title, md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--send-start", action="store_true")
    args = ap.parse_args()

    if args.send_start:
        md = (
            f"### PushPlus 实验进度推送已启用\n\n"
            f"- **主机 / GPU**：`master01` GPU 6 (`{gpu6_line()}`)\n"
            f"- **当前任务**：Route 3 IF 清洗验证卡 `single_ifeval_clean_v2_s0`（`PID {args.pid}`）\n"
            f"- **数据构建**：Phase 1–3 已完成（`3,800/200`，100% 官方严格校验通过，Base NLL `1.156 → 0.649`）\n"
            f"- **训练实时进度**：{latest_sft_step()}\n"
            f"- **后续推送**：Phase 4A 完训转评测、以及 Phase 4B + WildGuard 裁判全套成绩出炉时自动推送。"
        )
        res = send_pushplus("[SkillMerge] PushPlus 已接通 | IF清洗验证 SFT 进行中", md)
        print("START_PUSH:", json.dumps(res, ensure_ascii=False), flush=True)

    pushed_4a = False
    while pid_alive(args.pid):
        if not pushed_4a and PIPE_LOG.is_file():
            txt = PIPE_LOG.read_text(encoding="utf-8", errors="replace")
            if "PHASE 4A DONE" in txt:
                pushed_4a = True
                try:
                    send_pushplus(
                        "[SkillMerge] IF清洗验证 SFT 完训，已进入 4 基准评测",
                        f"- **时间**：`{time.strftime('%Y-%m-%d %H:%M:%S %Z')}`\n"
                        f"- **状态**：`single_ifeval_clean_v2_s0` 3-epoch 训练完成，正在 GPU 6 跑 SQuAD / WildJailbreak / Toucan / IFEval + WildGuard 裁判（预计 ~8 分钟出最终成绩）。",
                    )
                except Exception as exc:
                    print("PHASE4A_PUSH_ERR:", exc, flush=True)
        time.sleep(args.poll_sec)

    # Give filesystem 3 seconds to flush summary JSON
    time.sleep(3)
    title, md = build_final_markdown()
    res = send_pushplus(title, md)
    print("FINAL_PUSH:", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
