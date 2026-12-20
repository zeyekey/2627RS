# Workstream B: items for the team to review (17 Dec)

Branch `alara/dev`. Nothing here changes an RQ1 number. Data files (H&M vectors, photos,
candidate JSONs) are never committed: `/data/` and `/outputs/` are git-ignored, and this
repository is public.

## 1. H&M catalogue vectors (input to VBPR and to the demo)

- Made on Kaggle with `notebooks/hm_item_vectors_kaggle.py` (commit 21235c5), GPU T4.
- Shared with the team only, in a private Drive folder (link in the team chat, not here).
- Files: `article_ids.npy`, `has_image.npy`, `clip_vectors_fp16.npy`,
  `fashionclip_vectors_fp16.npy`, `manifest.json`. Format: `docs/rq1_result_schema.md`, section 3.
- Checks written by the notebook into `manifest.json`:

  | Check | CLIP | FashionCLIP |
  | --- | --- | --- |
  | Vector norms (articles with an image) | 0.9998 to 1.0002 | 0.9999 to 1.0001 |
  | Zero vectors exactly for the 442 articles without an image | yes | yes |
  | Article is its own nearest neighbour (sample, seed 42) | 0.999 | 1.0 |
  | Top-5 neighbours with the same product code | 0.0466 | 0.0992 |

- After download, every file's SHA-256 matched `manifest.json`. 208 rows are exact copies of
  another row in both files (identical vectors, most likely articles that share one catalogue image).
- Use: row `i` of every `.npy` is article `article_ids[i]`; leave rows with
  `has_image == False` out of a visual index (`CatalogueIndex.load` does this).

## 2. Photo test with the evaluated function

- `7_foto_aday.bat` runs `scripts/photo_to_candidates.py` (FashionCLIP, then CLIP) on every
  photo in `data/fotolar/` and writes one JSON per photo to `outputs/candidates/`.
- Run on 3 photos of a team member (own photos, kept on her laptop). This is a working
  check of the demo path, not an evaluation; do not report it as a result.
- What the output shows (counts only):
  - The detector found the trousers in all 3 photos, an upper garment in all 3, and a
    jacket in 1. Its labels can be wrong: all 3 trousers (cargo, jeans, joggers) were
    labelled `jeans`, and a t-shirt `blouse`.
  - In the one list (an article's score is its best match over the crops), the trousers
    crop gave 70 to 100 of the top 100 candidates for every photo and encoder. One
    t-shirt never reached the top 100 with either encoder.
  - With CLIP, the same three articles are in the top 10 of all three photos; with
    FashionCLIP, no article is.

## 3. Experiment: one list per garment (not evaluated)

- `scripts/deneme_parca_aday.py` and `8_foto_aday_parca.bat`. For every crop the detector
  finds, it calls the evaluated `photo_to_candidates(..., crop_ids=[crop])`, so each garment
  gets its own top-K. Output: `outputs/candidates_parca/`, schema
  `photo_to_candidates_per_garment/deneme`. Tests: `tests/test_deneme_parca_aday.py`.
- What RQ1 measured and what it did not: the `gt` condition searched with one ground-truth
  box per query; the `det` condition searched with all detector crops (best match over the
  crops). A single detector crop chosen by the shopper was not measured as its own condition.

## 4. Viewer for candidate lists

- `notebooks/hm_candidate_viewer_kaggle.py` shows the top 10 of each list with H&M product
  images and names. It reads candidate JSON files from a private Kaggle dataset; the photos
  themselves are not needed.
- The private Kaggle notebook `hm-aday-izleyici-deneme` shows the one-list and per-garment
  results of section 2 and 3 side by side; ask for collaborator access.

## 5. Decisions for the team

| # | Question | Who |
| --- | --- | --- |
| D1 | Demo: one list per photo, or one list per garment (section 3)? If per garment, the report must say that this setting was not measured separately, and the revision log needs a line. | A, B, C |
| D2 | Hybrid step: re-rank the photo candidates by the personal score, or a weighted sum of visual and personal scores? | A, B |
| D3 | Should the demo or the explanations show the detector's garment label, given the label errors in section 2? | B, C |
| D4 | Merge `alara/dev` into `main` (RQ1 code, candidates, this note). | all |

## AI use

The code, the `.bat` helpers, the viewer and this note were written with Claude (AI
assistant) at the request of workstream B, and must be declared in the AI log.
