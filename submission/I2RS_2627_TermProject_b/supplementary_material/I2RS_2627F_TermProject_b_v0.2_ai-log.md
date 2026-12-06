# AI Usage Log — I2RS_2627F Term Project, Group b, v0.2

Personal data beyond public emails in the report author block is omitted. Sessions are identified by tool and purpose. This log covers work after v0.1 (1 Dec 2026) through the v0.2 methodology freeze (6 Dec 2026).

## 1. Tools

| Tool | Period | Use |
|---|---|---|
| Google Gemini | ~5–6 Dec 2026 | Drafting/editing Section III and related I–II wording (team member B) |
| Anthropic Claude | ~5–6 Dec 2026 | Drafting/editing methodology prose and structure (team member B) |
| Cursor (Composer / agent) | 5–6 Dec 2026 | Repository skeleton, metrics, baselines, protocol lock, submission packaging (team member A machine) |

AI outputs were treated as drafting and coding assistance. Decisions P1–P12, cold-start definitions, and citation responsibility remain with the team.

## 2. Session E — methodology draft (Alara / B)

| # | Request (paraphrase) | AI output | Report use |
|---|---|---|---|
| E1 | Draft Section III from architecture plan, split report, and dataset notes | Structured Data and Methodology draft with tables and protocol items | Revised by the team into the v0.2 PDF draft |
| E2 | Align I–II wording with hybrid taxonomy and Street2Shop exclusion | Suggested revision sentences | Reflected in revision log rows 1–18 |
| E3 | Mark open decisions as `[P#]` | Decision tags in the draft | Approved 6 Dec 2026; tags to be removed in camera-ready TeX |

## 3. Session F — repository and protocol lock (Zeynep / A, Cursor)

| # | Request (paraphrase) | AI output | Use |
|---|---|---|---|
| F1 | Build `src/` split, metrics, runlog, tests; move explore script | Code + README + pytest | Merged to `main` |
| F2 | Implement popularity, repurchase, ALS, BPR with equal trial budget | `src/models/*`, `scripts/run_baselines.py` | Trial MAP table on July+ subset (not test week) |
| F3 | Lock P2/P4/P7 in config and code; package v0.2 zip materials | `split_config.json` cold=0; `filter_already_liked_items=False`; seed-42 tuning sample; submission folder | This package |

## 4. What the AI did not do

- It did not invent experimental test-week results; no `--final` test metrics are claimed in v0.2.
- It did not replace reading of cited papers; `[TEAM: okundu mu?]` markers in the draft flag human citation checks before camera-ready.
- It did not accept Kaggle/DeepFashion licence terms on behalf of members who have not signed them.
