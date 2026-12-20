# SkillMerge

Code, skill configurations, benchmark results, and diagnostic/analysis reports for **SkillMerge** — multi-skill LoRA / hypernetwork merging experiments across Qwen3.5-4B, Qwen3.5-9B, and Qwen3-4B (SkillVec reproduction, Route 1 base-ability preservation, Route 2 SQuAD+Safety, Route 3 Copilot 4-skill stack, and Route 4 Doc-to-LoRA cross-paradigm comparisons).

## Repository Layout

```text
SkillMerge/
├── README.md
├── configs/                 # Skill prompt/specification cards (Copilot-4 & SQuAD+Safety)
├── scripts/                 # Training, data prep, export, evaluation, diagnostic & campaign scripts
├── results/                 # Aggregated evaluation JSONs, receipts, audits & spectral diagnostics
└── *.md                     # Structured experiment, audit, review & diagnosis reports
```

## Analysis & Experiment Reports

| Report | Scope & Highlights |
| :--- | :--- |
| [SKILLVEC_REPRODUCTION_AND_COMPARISON_REPORT.md](SKILLVEC_REPRODUCTION_AND_COMPARISON_REPORT.md) | SkillVec Stage 1 (Qwen3.5-4B) & Stage 2A/2B (Qwen3.5-9B ALFWorld 5-in-1) reproduction, cross-paradigm merging comparison, McNemar/ablation analysis, Route 1 (base abilities) & Route 2 (SQuAD + Safety). |
| [ROUTE3_R1_R2_TRACK_A_REVIEW.md](ROUTE3_R1_R2_TRACK_A_REVIEW.md) | Route 3 method design review comparing R2 subset merging, Track A out-of-domain KL silencing, and R1-B interference suppression. |
| [ROUTE3_STEP0_DIAGNOSIS_EXECUTION_PLAN.md](ROUTE3_STEP0_DIAGNOSIS_EXECUTION_PLAN.md) | Execution protocol for zero-training Step 0 diagnostics (T0–T5) on the 4-skill Copilot stack. |
| [ROUTE3_STEP0_DIAGNOSIS_REPORT.md](ROUTE3_STEP0_DIAGNOSIS_REPORT.md) | Complete Step 0 (T0–T5) diagnosis report covering all 15 subset evaluations, generalized input-separability spectra (`T2`), modularity/interference analysis (`T3`), and `w_merge=0` controlled ablation (`T5`). |
| [ROUTE3_STEP0_IF_AUDIT.md](ROUTE3_STEP0_IF_AUDIT.md) | Zero-leakage training-data and recipe audit (`T4`) explaining instruction-following degradation on IFEval. |
| [ROUTE3_CLEAN_IF_V2_REPORT.md](ROUTE3_CLEAN_IF_V2_REPORT.md) | Zero-leakage IFEval training pool cleaning (`ifeval_clean_v2`) and single-adapter SFT validation report. |

## Directories Overview

### `configs/`
- [configs/copilot4_skills/](configs/copilot4_skills/): Skill cards for Route 3 (`ifeval.md`, `safety.md`, `squad.md`, `tool_calling.md`).
- [configs/squad_safety_skills/](configs/squad_safety_skills/): Skill cards for Route 2 (`squad.md`, `safety.md`).

### `scripts/`
- **SkillVec Stage 1 / 2A / 2B (ALFWorld 5-in-1)**: `build_qwen35_9b_p.py`, `prep_stage2b_alfworld_data.py`, `train_qwen35_9b_skillvec.py`, `export_stage2a_p_transfer.py`, `export_stage2b_merges.py`, `export_stage2b_ablations.py`, `analyze_paired_mcnemar.py`, `run_stage2*.sh`.
- **Route 1 (Base Abilities) & Route 2 (SQuAD + Safety)**: `run_route1_base_abilities.py`, `run_route1_campaign.sh`, `train_route2_squad_safety_hypernet.py`, `eval_route2_squad_safety.py`, `run_route2_campaign.sh`.
- **Route 3 (Copilot 4-Skill Stack, Step 0–2)**: `prep_route3_copilot4_data.py`, `train_route3_copilot4_hypernet*.py`, `train_route3_r2_r1b_hypernet.py`, `eval_route3_copilot4.py`, `step0_*.py/.sh`, `step1_*.py/.sh`, `step2_*.py/.sh`, `run_route3_*.sh`.
- **Route 4 (Doc-to-LoRA / Qwen3-4B)**: `d2l_bridge.py`, `train_route4_d2l_hypernet.py`, `eval_route4_*.py`, `export_route4_d2l_sqrt2_ablation.py`, `run_route4_*.py/.sh`.
- **Utilities**: `pushplus_notify.py`, `pushplus_watch_clean_if.py` (reads notification token from `PUSHPLUS_TOKEN` env var or `~/.config/pushplus_token`; no credentials stored in repo).

### `results/`
Contains all aggregated JSON evaluation summaries, export/folding receipts, McNemar failure breakdowns, IF pool audits, Step 0 T0–T5 diagnostic artifacts (including `step0_t2_spectra.json`), and Phase 0 `clean_v2` baseline results (`phase0_clean_v2_summary.json`, `export_clean_v2_baselines_report.json`).

## Notes
- Large model checkpoints, datasets, and raw per-sample generations remain on the compute server (`master01`) and are not committed to Git.
- Local secrets/credentials (e.g., `master01.txt`), editor/agent scratch directories (`.workbuddy/`), and Python caches (`__pycache__/`) are excluded via `.gitignore`.
