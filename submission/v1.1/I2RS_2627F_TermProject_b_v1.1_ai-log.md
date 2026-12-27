# AI Usage Log — I2RS_2627F Term Project, Group b, v1.1 (DRAFT)

Personal identifiers beyond the public author block are omitted. This log covers work after the v0.3 submission; the v0.2 and v0.3 logs remain valid for earlier sessions.

## 1. Tools

| Tool | Period | Use |
|---|---|---|
| Grok Build (AI coding assistant) | 17–21 December 2026 | Validation-only H&M transaction loader, GPU mini-batch VBPR implementation and 20-trial × 5-seed validation campaign, cold-user switching cascade demo, RQ2 one-at-a-time ablation runner, RQ1/RQ2 Holm-corrected significance and effect-size script, Word IEEE-layout v1.0 report generator, v1.0 revision log, and supplementary package script |
| Claude (Anthropic) | 14–27 December 2026 | RQ1 retrieval, detector and diagnostic code; H&M catalogue image-embedding notebook; `photo_to_candidates` helpers and candidate viewer; RQ3 verifier fix, explanations and proposed audit labels; demonstration scenarios; branch merges; report generator, tables and text edits; repair of VBPR and the v1.1 RQ2 tuning, runs and tests; demo with the evaluated model; revision and AI logs |

## 2. Sessions

| ID | Request (summary) | Output | Report / repo use |
|---|---|---|---|
| G1 | Implement validation-only loader (dropping test-week rows while reading), frozen VBPR hyperparameter grid (`configs/vbpr_grid.json`), GPU mini-batch VBPR, cold-start slice metrics, and unit tests | `src/data/transactions.py`, `src/models/vbpr.py`, `src/models/visual.py`, `configs/vbpr_grid.json`, `tests/test_rq2_remaining.py` | Section III-D, III-E, III-F, III-G; Table II |
| G2 | Run equal-budget (20 trials, seed 42) full-window validation tuning and 5-seed (42–46) evaluation for Popularity, Repurchase, ALS, BPR, and FashionCLIP-VBPR | `scripts/run_vbpr.py`, `outputs/rq2_validation/baseline_results.json` | Section III-F, IV-C; Table II (selected configs and trial ranges) |
| G3 | Implement cascade and weighted hybrid re-ranking with cold-user visual-order switching for the demonstration | `src/models/hybrid.py`, `scripts/hybrid_demo.py`, unit tests | Section III-E (demo-only cascade/switching layer) |
| G4 | Run one-at-a-time RQ2 ablations (no visual term, popularity-only, no cold-user fallback, no repeated items, 84-day fit window for VBPR/ALS/BPR) across seeds 42–46 saving per-user AP@K and Recall@K | `scripts/run_rq2_ablation.py`, `outputs/rq2_ablation/` | Section IV-C, IV-D; Tables IV, V, VIII |
| G5 | Compute paired bootstrap 95% CIs, per-user paired t-tests, seed-level check t-tests, Cohen's d_z, relative changes, exact McNemar tests for RQ1, and Holm step-down adjustments | `scripts/rq_significance.py`, `outputs/rq2_ablation/significance.json` | Section III-D, IV-C, IV-D, IV-E; Tables VI, VIII, IX |
| G6 | Build programmatic IEEE two-column Word (`.docx`) report generator reading all numbers from run outputs, draft v1.0 Sections I–VI, write the v0.3 → v1.0 revision log, and package the v1.0 submission zip | `scripts/report_docx.py`, `scripts/build_report_v10.py`, `scripts/report_v10_text.py`, `scripts/report_v10_results.py`, `scripts/package_v10.py`, `submission/v1.0/` | Full v1.0 report, revision log, supplementary zip |
| G7 (Claude) | Merge team branches (RQ3 pipeline, demo UI, v1.0 table fixes); tests 125 passed, 1 skipped. RQ3: template calibration (seeds 42, 43), verifier description-cue fix with two unit tests, `--generator file` option, **wrote the 200 RQ3 explanations itself from the RQ3 prompt** (Qwen3-4B unavailable), proposed the 147 audit labels (marked `[annotator: Claude, pending author review]`). Redrew Fig. 1 and all tables as SVG; updated RQ3 text | `src/explain/verifier.py`, `scripts/run_rq3.py`, `scripts/rq3_export_summary.py`, `scripts/report_svg.py`, `outputs/rq3/claude_gen/`, `reports/rq3_*.json` | Sections I, III-E, IV-C, V-A, V-D, VI, AI statement; Table VIII; Fig. 1 |
| C7 (Claude) | Embed 105,100 H&M catalogue images with frozen CLIP and FashionCLIP on Kaggle T4 GPU (`v_i = 0` for 442 missing images) and add photo-to-candidates helpers | `notebooks/hm_item_vectors_kaggle.ipynb`, `src/retrieval/` helpers | Input features to VBPR in RQ2 (Table III) |
| C8 (Claude) | RQ1 retrieval, detector and diagnostic code with result summaries (14 December) | `src/retrieval/`, `scripts/rq1_*.py`, `reports/rq1_*.json` | Section IV-C; Tables VI, VII |
| C9 (Claude) | v1.0 report edits on Alara's branch (20–22 December): table layout, authors' interpretation notes placed in the text and checked against the result files, Gini correction, Table I pointer | `scripts/report_v10_*.py`, `scripts/report_docx.py` | Sections III-C, V-A, V-C; all tables |
| C10 (Claude) | v1.1 (22–27 December): title and abstract after the instructor's feedback, table font, template-based demonstration scenarios and Table X | `scripts/demo_scenarios.py`, `scripts/build_report_v10.py` | Title, abstract, III-E, V-D; Table X |
| C11 (Claude) | Merge of Alara's report into the v1.1 line (26 December) | `v1.1-integration` | — |
| C12 (Claude) | v1.1 report draft (27 December): RQ3 passages rewritten, introduction, limitations, conclusion and AI statement updated, text shortened to eight pages, typed RQ1 and RQ2 numbers checked against the result files, revision and AI logs drafted | `submission/v1.1/`, `scripts/build_report_v10.py`, `scripts/report_v10_*.py` | Abstract, I, III-E, IV-C, V, VI, AI statement |
| C13 (Claude) | RQ2 part of v1.1 (27 December): script for the report numbers from the saved runs, method text and tables for two fit windows and two views, reference file; drafts of the RQ2 discussion and conclusion | `scripts/rq2_report_v11.py`, `scripts/report_v11_rq2.py`, `scripts/export_references_bib.py`, `submission/v1.1/references.bib` | III-D to III-F, IV, V, VI; Tables II, IV, V, VIII, IX |
| C14 (Claude) | RQ2 re-run for v1.1 (27 December): found that the image term of the v1.0 VBPR was switched off by the optimiser and repaired it; view of articles new to the customer; new VBPR trials, five-seed runs and paired tests on two fit windows, run on a team laptop and on Kaggle; demo connected to the evaluated VBPR and its screenshots; cards and package script | `src/models/vbpr.py`, `scripts/run_rq2_v11.py`, `scripts/rq2_eval.py`, `scripts/rq2_significance_v11.py`, `configs/vbpr_v11_grid.json`, `src/demo_ui/service.py`, `scripts/package_v11.py`, `cards/` | III-D to III-F, IV, V-B; all v1.1 RQ2 numbers |

## 3. Limits

- All H&M numbers are validation-only (`2020-09-09..2020-09-15`); `load_validation_frames(final=False)` drops test-week rows (`2020-09-16..2020-09-22`) while reading the CSV, and no test-week score was computed.
- RQ1 and RQ2 numbers are read by `scripts/build_report_v10.py` from `outputs/rq2_ablation/significance.json`, `outputs/rq2_validation/baseline_results.json`, `reports/rq1_*.json`, and `reports/detector_*_summary.json`. The dataset statistics and the numbers inside the authors' interpretation notes (V-A, V-C) are typed; the RQ1 and RQ2 values among them were checked against the result files.
- RQ3 explanations and audit labels come from the same model (Claude); the authors reviewed the labels afterwards. The notes column of `audit_filled.csv` still carries the mark from the proposal. All RQ3 runs use the validation week.
- The authors must read and confirm this draft before submission and remain responsible for the submitted work.
