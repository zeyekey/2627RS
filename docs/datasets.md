# Datasets

Status as of 2026-12-05. Raw data, images and passwords never go into git (`/data/` is gitignored and the repository is public). Only aggregate summaries live in `reports/`.

| Dataset | Role in the project | Status | How to get it | Terms |
|---|---|---|---|---|
| **H&M Personalized Fashion Recommendations** (Kaggle) | Catalogue (`articles.csv` + images) for the visual index; transactions for RQ2; `articles.csv` attributes are the evidence set for RQ3 | Available. 31,788,324 transactions, 105,542 articles, 442 articles without an image (`reports/hm_veri_ozeti.json`) | Kaggle account + accept the competition rules (each member with their own account) | Non-commercial / academic use; do not pass the data to anyone who has not accepted the rules |
| **DeepFashion Consumer-to-Shop** | RQ1 main benchmark (FashionCLIP vs CLIP, Recall@K) | Available. Test split: 47,434 consumer queries, 11,312 shop images, 8,471 items (`reports/deepfashion_split_stats.json`) | Official Google Drive linked from the [project page](http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html); images are in a password-protected zip, the password comes after emailing the signed release agreement | Non-commercial research only; no further copying or distribution outside internal use within one organisation |
| **DeepFashion2** | RQ1 backup | Requested (Google Form submitted 2026-12-05), password pending | Form linked from the [GitHub page](https://github.com/switchablenorms/DeepFashion2) | Non-commercial research only; no copying or distribution |
| **STL-Fashion** (Shop The Look) | Second RQ1 backup | Open: 72,198 scene–product pairs; images load from Pinterest URLs | [kang205/STL-Dataset](https://github.com/kang205/STL-Dataset) | **Licence not yet checked** — verify before use |
| **Exact Street2Shop** | Related work only (team decision 2026-11-30) | Official page returns 404; only image-URL lists circulate | — | — |

## Local layout

```text
data/
  transactions_train.csv
  articles.csv
  images/                       # H&M layout: images/<first 3 digits>/<10-digit id>.jpg
  deepfashion/
    Eval/list_eval_partition.txt
    Anno/list_bbox_consumer2shop.txt
    Anno/list_item_consumer2shop.txt
    img/...                     # unpacked from Img/img.zip (password not stored anywhere in the repo)
```

From the official DeepFashion Drive folder only these are needed for RQ1: `Consumer-to-shop Clothes Retrieval Benchmark/Img/img.zip` (2.51 GB, not `img_highres.zip`), `Anno/list_bbox_consumer2shop.txt`, `Anno/list_item_consumer2shop.txt`, `Eval/list_eval_partition.txt` and `README.txt`.

## RQ1 protocol notes (to be confirmed by the team)

- Train, val and test share no items, and no model is trained, so RQ1 can run directly on the test split: consumer images as queries, test shop images as the gallery. Published papers may define the gallery differently; check before comparing numbers.
- Score at the item level: a query is a hit when any shop image of its item is in the top K. 2,032 of the 8,471 test items have 2–10 shop images, so image-level recall would give different numbers.
- Ground-truth boxes exist for all 239,557 images (194,165 consumer, 45,392 shop), so results can be reported with ground-truth crops and with detector crops.

## Reproducing the summaries

```bash
# H&M (Kaggle notebook, H&M competition data attached)
notebooks/hm_veri_analizi.ipynb        # writes veri_ozeti.json to /kaggle/working

# DeepFashion (annotation files only, no images needed)
python scripts/deepfashion_split_stats.py --data data/deepfashion --out outputs/deepfashion
```
