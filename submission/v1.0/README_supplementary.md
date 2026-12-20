# Supplementary Material — I2RS_2627F Term Project, Group b, v1.0

This archive accompanies *Snap and Match: Evaluating Fashion-Specific Retrieval and Visually-Aware Personalization for Open Photo-to-Shop Recommendation* (v1.0). Raw datasets (`transactions_train.csv`, `articles.csv`, H&M catalogue images, DeepFashion images), customer hashes, and credentials are excluded in accordance with the dataset licences.

## Contents

- `rq2_ablation/`
  - `significance.json`: all RQ1 exact McNemar tests (Holm over 6 tests) and all RQ2 paired user t-tests, 1,000-resample paired bootstrap 95% CIs, seed-level check t-tests, Cohen's `d_z`, relative changes, and Holm-adjusted p-values (Holm over 48 tests = 12 comparisons × 4 metrics), plus 5-seed mean ± std summaries.
  - `users.json`: validation user count (`72,019`), boolean cold-user mask (`5,395` cold users), and full vs. 84-day train window counts (`2020-06-17..2020-09-08`). Contains no customer IDs.
  - `per_user/*.json` and `per_user/*.npz`: aggregate slice/beyond-accuracy metrics and anonymous aligned per-user `AP@10/12/20` and `Recall@10/12/20` arrays for every model and ablation seed.
- `rq2_validation/baseline_results.json`: 20-trial hyperparameter search logs (seed 42) and initial 5-seed validation summaries for Popularity, Repurchase, ALS, BPR, and VBPR.
- `rq1_results/`: DeepFashion consumer-to-shop Recall@K, 1,000-query bootstrap intervals, query agreement counts, beyond-accuracy statistics, and Grounding DINO detector summaries (`gt`, `det`, `det-both`).
- `configs/`: frozen temporal split (`split_config.json`), pre-registered VBPR search space (`vbpr_grid.json`), and pre-registered detector config (`rq1_detector.json`).
- `code/`: scripts used to run the RQ2 ablations (`run_rq2_ablation.py`), compute significance (`rq_significance.py`), and build the Word/PDF report directly from the JSON outputs (`build_report_v10.py`, `report_v10_text.py`, `report_v10_results.py`, `report_docx.py`, `docx_to_pdf.ps1`, `package_v10.py`), plus `vbpr.py`.

## Rebuilding the report from the saved outputs

From the repository root (with `python-docx` installed):

```powershell
python scripts/rq_significance.py
python scripts/build_report_v10.py --out submission/v1.0/I2RS_2627F_TermProject_b_v1.0.docx
powershell -ExecutionPolicy Bypass -File scripts/docx_to_pdf.ps1 -Docx submission/v1.0/I2RS_2627F_TermProject_b_v1.0.docx
```
