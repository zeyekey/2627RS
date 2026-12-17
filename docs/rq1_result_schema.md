# RQ1 results and photo-to-candidates: file formats (workstream B)

This note answers the RQ3 handoff request (E6.2) and gives workstream A the candidate
format for the hybrid step. It describes files that exist on branch `alara/dev`.

## 1. Where the RQ1 code and results are

| What | Path |
| --- | --- |
| Retrieval (CLIP vs FashionCLIP, exact search, Recall@K) | `scripts/rq1_retrieval.py`, `src/retrieval/` |
| Grounding DINO detector (fixed settings) | `scripts/rq1_detect.py`, `configs/rq1_detector.json` |
| Bootstrap, breakdowns, beyond-accuracy | `scripts/rq1_analysis.py` |
| Detector-outcome breakdowns (report Table VIII) | `scripts/rq1_diagnostics.py` |
| Photo to H&M candidates (demo, hybrid input) | `src/retrieval/candidates.py`, `scripts/photo_to_candidates.py` |
| Result files (numbers only) | `reports/rq1_*.json`, `reports/detector_*_summary.json` |
| How to run | `docs/rq1.md` |

All RQ1 numbers come from the DeepFashion consumer-to-shop **test** split: 47,434 query
photos, 11,312 shop images, 8,471 items. The encoders are frozen, so there is no
training or tuning on that split.

## 2. RQ1 result files (for the final-table collector)

Every file is JSON. Recall values are shares (0 to 1), not percentages.

**`reports/rq1_results_<crop>.json`**, with `<crop>` = `gt`, `det` or `det_both`

| Key | Meaning |
| --- | --- |
| `crop` | `gt`: ground-truth boxes; `det`: detector crops on queries, ground-truth boxes on shop images; `det_both`: detector crops on both sides |
| `n_queries`, `n_gallery_images`, `n_gallery_items` | 47434, 11312, 8471 |
| `hit_definition` | a query is a hit if any shop image of its item is in the top K images |
| `detector` | the fixed detector settings (only for `det`, `det_both`) |
| `results.<encoder>.recall_at_k` | `{"1": .., "5": .., "10": .., "20": .., "50": ..}`; `<encoder>` = `clip`, `fashionclip` |
| `results.<encoder>.model_id` | Hugging Face model id |

**`reports/rq1_analysis_<crop>.json`**

| Key | Meaning |
| --- | --- |
| `recall_at_k.<encoder>` | same values as above, recomputed from the saved rankings |
| `bootstrap_over_queries.<encoder or fashionclip_minus_clip>` | 95% percentile intervals, 1,000 paired resamples over queries, seed 42 |
| `bootstrap_over_items` | the same, resampling items (check for queries that share an item) |
| `recall_by_top_category`, `recall_by_clothes_type`, `recall_by_shop_images_per_item` | per-group Recall@K with group sizes |
| `query_agreement` | per K: queries hit by both encoders, only one, or neither |
| `beyond_accuracy.<encoder>` | `item_coverage_at_k`, `shop_image_concentration_at_10` (N10 never retrieved, top-1% share, max, skewness) |
| `reproducibility` | rebuilt ranks vs saved ranks, trial vs full run |

**`reports/rq1_diagnostics.json`**: Recall@10 by detector outcome (query box IoU,
no box, gallery box status) for all three crop conditions, the category of the top-1
shop image on missed queries, hub images, and per-category box statistics.

**`reports/rq1_runlog_<crop>.json`**: run configuration, seed, date and metrics.

Suggested rows for the final RQ1 table: for each `crop` and `encoder`,
`recall_at_k["10"]` and `["20"]` from `rq1_analysis_<crop>.json` with their
`bootstrap_over_queries` intervals.

## 3. H&M catalogue vectors (input to VBPR and to the demo)

Produced on Kaggle by `notebooks/hm_item_vectors_kaggle.py`. These files come from H&M
images: share them only inside the team, never in the public repository.

| File | Content |
| --- | --- |
| `article_ids.npy` | int64, `articles.csv` sorted by `article_id` (format as 10 digits with leading zeros) |
| `has_image.npy` | bool, False for articles without a catalogue image |
| `clip_vectors_fp16.npy`, `fashionclip_vectors_fp16.npy` | float16 (n_articles, 512), L2-normalised; zero rows where `has_image` is False |
| `manifest.json` | model ids, preprocessing, checks, SHA-256 of every `.npy` |

All four arrays have the same row order. For VBPR, row *i* is the visual feature of
article *i* (zero vector if no image, as in Section III of the report).

## 4. Photo-to-candidates output (`photo_to_candidates/v1`)

`scripts/photo_to_candidates.py` writes one JSON per photo:

```json
{
  "schema": "photo_to_candidates/v1",
  "photo": "street_01.jpg",
  "image_size": [640, 960],
  "encoder": "fashionclip",
  "encoder_model_id": "patrickjohncyh/fashion-clip",
  "detector": {"model_id": "IDEA-Research/grounding-dino-tiny", "prompt": "...", "box_threshold": 0.35, "nms_iou": 0.5, "max_boxes": 3},
  "crop_selection": "all",
  "crops": [{"crop_id": 0, "box": [12, 80, 300, 410], "label": "t-shirt", "score": 0.47, "fallback": false}],
  "used_crop_ids": [0],
  "k": 100,
  "index": {"vector_file": "fashionclip_vectors_fp16.npy", "vector_sha256": "...", "n_indexed": 105100},
  "candidates": [
    {"rank": 1, "article_id": "0108775015", "visual_score": 0.812345, "crop_id": 0}
  ]
}
```

- `visual_score` is the cosine similarity (−1 to 1) between the article's catalogue
  image and its best-matching crop; `candidates` are sorted by it, ties by lower
  `article_id`.
- `crop_id` says which garment in the photo the article matched.
- `fallback: true` means the detector found nothing and the whole photo was used.
- `crop_selection: "user"` means the shopper picked garments (`--crop-ids`).

**For workstream A (hybrid).** The plan's two options both start from this list:
(1) sort the K candidates by the personal score; (2) a weighted sum
`a × visual + (1 − a) × personal`, both rescaled to 0–1 within the list, with `a`
chosen on the validation week and `a = 1` for a shopper with no history. Join on
`article_id` as a 10-digit string. The choice of option and `a` is open (plan part 6,
owners A and B).

**For workstream C (RQ3).** Pass the `article_id` values of the final list to the
explanation pipeline; no other field is needed.

## 5. What the demo setting shares with RQ1, and what it does not

| | RQ1 evaluation (DeepFashion) | Demo (H&M catalogue) |
| --- | --- | --- |
| Query side | detector crops, max over crops (`det`) | same detector, same settings, same max over crops |
| Encoder | CLIP and FashionCLIP, frozen | FashionCLIP by default (better in RQ1) |
| Gallery side | shop images cropped to ground-truth boxes (`det`) or detector boxes (`det_both`) | whole H&M catalogue image, not cropped |
| Search | exact | exact over about 105K articles |

The gallery side differs: H&M catalogue images were not cropped (at the 1.2 images/s of the RQ1
query pass, about 105K images would take about a day), and no labelled
photo-to-H&M pairs exist to measure Recall@K on this setting. The demo must therefore
say that its candidate lists come from the RQ1-evaluated query pipeline over an
unevaluated gallery.
