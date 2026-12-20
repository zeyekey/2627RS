# Photo-to-Shop (I2RS 2627F)

Course project for **I2RS 2627F**: upload a garment photo → retrieve matching H&M catalogue items → re-rank by purchase history → produce a short, catalogue-grounded description.

We do **not** train new foundation models. We combine off-the-shelf models and compare them fairly under a fixed protocol.

| RQ | Track | Question |
|----|--------|----------|
| RQ1 | B | FashionCLIP vs CLIP Recall@K on DeepFashion consumer-to-shop |
| RQ2 | A | Does adding a visual term (VBPR-style) to ALS/BPR improve next-week ranking on H&M? (MAP@12; cold-start items reported separately) |
| RQ3 | C | What fraction of LLM description claims are supported by catalogue attributes? |

Architecture and team plan: see `Photo-to-Shop Architecture and Team Plan.pdf`.

## Local demo interface

On Windows, double-click `run_demo_ui.bat`, or run
`python scripts/run_demo_ui.py --data D:\irs_proje` from the repository root.
The interface opens at http://127.0.0.1:8501. See [docs/demo_ui.md](docs/demo_ui.md)
for dependencies, visual retrieval modes and validation checks.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ recommended (see pins in `requirements.txt`).

## Data (not in git)

Download the Kaggle competition data:

**[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)**

Place files under `data/` (gitignored):

```text
data/
  transactions_train.csv
  articles.csv
  customers.csv          # optional for some analyses
  images/                # article images, H&M folder layout
```

Never commit raw data or images.

## Config

- `configs/default.yaml` — paths, `k`, `seed`
- `configs/split_config.json` — **frozen** train/val/test dates (do not change after locking for the report)

Load resolved paths:

```python
from src.config import load_config
cfg = load_config("configs/default.yaml")
```

`load_config` treats the YAML’s parent’s parent as the project root (`configs/` → repo root).

### Locked split (full H&M dump)

| Period | Dates | Notes |
|--------|--------|--------|
| Train | ≤ 2020-09-08 | |
| Validation | 2020-09-09 … 2020-09-15 | Tuning / protocol checks only |
| Test | 2020-09-16 … 2020-09-22 | **Only with `--final`** |

Popularity sanity baseline on validation: **MAP@12 = 0.00660** (see `configs/split_report.txt`).

## Team roles (CRediT / workstreams)

| Stream | Owner | Focus |
|--------|--------|--------|
| **A** | Zeynep Kurt | Data split, RQ2 personalization (baselines → visual term) |
| **B** | Zeynep Alara Taş | Detection, embeddings, FAISS, RQ1 |
| **C** | Pariya Jahanbakhsh | Metrics scaffolding, RQ3 explanations + verification |

## Leakage rules

- Do **not** look at the test week unless `--final` is set.
- **No k-core filter** (k=1): all users and items remain so cold-start can be measured (P1).
- Hyperparameter tuning and neighbourhood / count statistics use **train only** (final fit may use train+validation before a single test evaluation).
- Missing purchase ≠ negative: implicit feedback under **MNAR**; unobserved user–item pairs are **unknown**, never true negatives. The same assumption is documented in `src/models/` and `src/eval/metrics.py`.
- Cold item / cold user = **zero purchases in the fit window** (`configs/split_config.json`). MAP@12 is reported overall, cold, and warm (P2).
- Cascade hybrid + mixed presentation lists are **demo-only**, not scored offline (P3, P8).

## RQ2 baselines (workflow A)

Shared interface: `fit(train)` / `recommend(user_ids, k=12)` for

- `popularity` — top items from the last N days of the fit window  
- `repurchase` — user’s recent unique purchases, padded with popularity  
- `als` / `bpr` — `implicit` library (equal tuning budget; previously purchased items are **not** filtered out — P4)

```bash
# Prefer a date-covered trial subset (first N CSV rows are early 2018 dates and miss the locked split)
python scripts/run_baselines.py --data data/trial --out outputs/baselines_trial

# Full data, validation metrics only
python scripts/run_baselines.py --data data --out outputs/baselines

# Single test evaluation after val tuning + refit on train+val
python scripts/run_baselines.py --data data --out outputs/baselines --final
```

Each model gets the same `--trial-budget` (**20**). For popularity/repurchase the grid is 20 window lengths; for ALS/BPR the first **20** configs of a fixed grid are used (deterministic order; tuning seed **42** — P7). Reporting uses five seeds (mean ± std MAP@12), with a separate cold-item slice (≤0 purchases in the fit window, including never-seen items).

## Tests

```bash
pytest
```

Synthetic unit tests live under `tests/` (no real H&M rows required).

## Scripts

Time split + cold-start exploration (validation-only unless `--final`):

```bash
python scripts/hm_split_explore.py --data data --out outputs/split
python scripts/hm_split_explore.py --data data --out outputs/split_trial --nrows 2000000
python scripts/hm_split_explore.py --data data --out outputs/split_final --final
```

Each run also writes a JSON record under `outputs/.../runs/` with config, seed, UTC time, and git commit.

## Layout

```text
configs/          default.yaml, frozen split_config.json, split_report.txt
scripts/          CLI entry points
src/
  config.py
  data/           split, images
  eval/           metrics, ranking, runlog
  models/         popularity, repurchase, ALS, BPR
tests/
outputs/          run logs and reports (gitignored)
data/             local Kaggle dump (gitignored)
```

## Reproducibility

Every reported number should be recoverable from:

1. Frozen `configs/split_config.json`
2. Code at a recorded git commit
3. The JSON run log under `outputs/runs/` (config, seed, `date_utc`, `git_commit`, metrics)
