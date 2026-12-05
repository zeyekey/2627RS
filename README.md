# Photo-to-Shop (I2RS 2627F)

Course project for **I2RS 2627F**: upload a garment photo → retrieve matching H&M catalogue items → re-rank by purchase history → produce a short, catalogue-grounded description.

We do **not** train new foundation models. We combine off-the-shelf models and compare them fairly under a fixed protocol.

| RQ | Track | Question |
|----|--------|----------|
| RQ1 | B | FashionCLIP vs CLIP Recall@K on DeepFashion consumer-to-shop |
| RQ2 | A | Does adding a visual term (VBPR-style) to ALS/BPR improve next-week ranking on H&M? (MAP@12; cold-start items reported separately) |
| RQ3 | C | What fraction of LLM description claims are supported by catalogue attributes? |

Architecture and team plan: see `Photo-to-Shop Architecture and Team Plan.pdf`.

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

## Leakage rules

- Do **not** look at the test week unless `--final` is set.
- Filtering (k-core, etc.), hyperparameter tuning, and neighbourhood statistics use **train only** (final fit may use train+validation before a single test evaluation).
- Missing purchase ≠ negative: implicit feedback under **MNAR**; unobserved user–item pairs are **unknown**, never true negatives. The same assumption is documented in `src/models/` and `src/eval/metrics.py`.

## RQ2 baselines (workflow A)

Shared interface: `fit(train)` / `recommend(user_ids, k=12)` for

- `popularity` — top items from the last N days of the fit window  
- `repurchase` — user’s recent unique purchases, padded with popularity  
- `als` / `bpr` — `implicit` library (equal tuning budget)

```bash
# Small trial (does not touch the test week)
python scripts/run_baselines.py --data data --out outputs/baselines --nrows 2000000

# Full data, validation metrics only
python scripts/run_baselines.py --data data --out outputs/baselines

# Single test evaluation after val tuning + refit on train+val
python scripts/run_baselines.py --data data --out outputs/baselines --final
```

Each model gets the same `--trial-budget` (default 20). Reporting uses five seeds (mean ± std MAP@12), with a separate cold-item slice (default: ≤0 purchases in the fit window, including never-seen items).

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
