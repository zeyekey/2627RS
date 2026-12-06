# Tuesday session brief (v0.2)

Bring: this note, `configs/split_report.txt`, `reports/hm_veri_ozeti.json`, `reports/deepfashion_split_stats.json`, and a laptop with `pytest` green on https://github.com/zeyekey/2627RS.

## Locked protocol (do not reopen in discussion)

| Item | Decision |
|------|----------|
| Split | Train ≤ 2020-09-08; val 09-09–15; test 09-16–22 (`configs/split_config.json`) |
| k-core | None (k=1) |
| Cold | 0 purchases in fit window; MAP overall / cold / warm |
| Ranking | Full catalogue; MAP@12 & Recall@12; MNAR |
| Tuning | 20 trials/model; seed-42 sample if grid larger; val only; `--final` once later |
| Hybrid | Cascade 100→12 + deduped visual side list; **demo only** |
| RQ1 | 47,434 queries / 11,312 gallery; item-level Recall@K; FlatIP; CLIP vs FashionCLIP |
| Roles | A Zeynep Kurt · B Alara · C Pariya |

## What we can show from code/data

- **Explore / EDA:** val popularity MAP@12 = **0.00660** (full log split report); cold shares on **validation** only.
- **Baseline smoke (July+ subset, budget 5, 3 seeds, no test):** repurchase **0.025** ≫ popularity **0.007** ≫ ALS ~0.0055 ≫ BPR ~0.0028 (`outputs/baselines_trial/`, gitignored locally).
- **DeepFashion stats** in `reports/deepfashion_split_stats.json` (Alara).
- **H&M özet** in `reports/hm_veri_ozeti.json` (Alara notebook).

## Honest gaps (say them out loud)

- Camera-ready PDF still needs TeX pass to drop `[P#]` / `[TEAM]` (edits written in the submission zip).
- Full 20×5 baseline table on the entire train window not required to defend methodology; scheduled after v0.2.
- No `--final` test numbers yet (by design).
- RQ1/RQ3 experiments not run; methodology only.

## One-sentence pitch

We froze a leakage-free time split and equal-budget baselines, defined cold-start as zero fit-window purchases, and will demo—not offline-score—the photo×history hybrid because no public set links street photos to H&M customers.
