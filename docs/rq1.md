# RQ1 — consumer-to-shop retrieval (workstream B)

CLIP ViT-B/32 vs FashionCLIP on the DeepFashion Consumer-to-Shop **test** split
(Section III, P5, P10, P11):

- queries: 47,434 test consumer images; gallery: 11,312 test shop images (8,471 items)
- item-level Recall@K, K ∈ {1, 5, 10, 20, 50}: a query is a hit when any shop image of its item is in the top K
- frozen encoders, each with its own image processor (224 px), L2-normalised 512-d vectors
- exact search with FAISS `IndexFlatIP`
- crops: `gt` (ground-truth boxes); `det` (Grounding DINO boxes on the queries, gallery as in `gt`);
  `det_both` (Grounding DINO boxes on queries and shop images). Detector settings are fixed in
  `configs/rq1_detector.json` before any detector run; both detector conditions are reported.
  Several boxes per image: the pair score is the maximum cosine similarity over crop pairs.

## Setup (Windows)

Double-click the numbered files in the repository root, in order:

1. `1_kurulum.bat` - creates `.venv` (Python 3.13), installs PyTorch with CUDA 12.6 and `requirements-rq1.txt`, runs the RQ1 tests
2. `2_gorselleri_ac.bat` - unpacks the test-split images from `img.zip` (password typed at the prompt, never stored)
3. `3_deneme_rq1.bat` - trial run on the first 500 queries
4. `4_tam_rq1.bat` - full run (ground-truth boxes)
5. `5_dedektor_deneme.bat` - detector trial on the first 200 query images (downloads Grounding DINO
   tiny once; prints speed, share of images with a box and overlap with the ground-truth box; no Recall@K)
6. `6_dedektor_tam.bat` - detector on all query and shop images, then both detector conditions and
   the follow-up analysis. Long run: keep the laptop plugged in; if it stops, run it again and it
   continues where it stopped.

Manual equivalent:

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-rq1.txt
```

## Data (never committed)

```text
data/deepfashion/
  img/...                          # unpacked from the password-protected img.zip
  Anno/list_bbox_consumer2shop.txt
  Eval/list_eval_partition.txt
```

The DeepFashion agreement allows copies only for internal use at one site of the
organisation, so the images stay on a team member's own machine (no Kaggle/Colab upload).

## Run

```bat
python -m pytest -q
python scripts/rq1_retrieval.py --data data/deepfashion --crop gt --limit-queries 500
python scripts/rq1_retrieval.py --data data/deepfashion --crop gt
python scripts/rq1_analysis.py  --data data/deepfashion --crop gt          # no GPU needed
python scripts/rq1_detect.py    --data data/deepfashion --side both
python scripts/rq1_retrieval.py --data data/deepfashion --crop det
python scripts/rq1_retrieval.py --data data/deepfashion --crop det_both
python scripts/rq1_analysis.py  --data data/deepfashion --crop det
python scripts/rq1_analysis.py  --data data/deepfashion --crop det_both
```

`rq1_analysis.py` re-ranks from the saved embeddings/rankings and checks that the ranks
reproduce, then writes `rq1_analysis_<crop>.json`: paired bootstrap 95% intervals (queries and,
as a check, items), Recall@K by category, clothes type and number of shop images per item,
query-level agreement of the two encoders, and beyond-accuracy numbers (item coverage of the
top-K lists, concentration of retrieved shop images). It also stores SHA-256 hashes of the RQ1
code files, because runs from a folder without git record `git_commit: unknown`.

Outputs go to `outputs/rq1/` (gitignored): cached embeddings, `rq1_results_gt.json`
and the run log `rq1_runlog_gt.json` (config, seed, UTC time, git commit, package
versions). Only the small results/run-log/analysis/detector-summary JSON files should be copied
to `reports/`; never the boxes CSV (image names of the licensed data), embeddings or images.

`rq1_diagnostics.py` (no GPU) splits Recall@10 by detector outcome and writes
`rq1_diagnostics.json` (report Table VIII). File formats: `docs/rq1_result_schema.md`.

## Photo to H&M candidates (demo and hybrid input)

The catalogue vectors are made on Kaggle with `notebooks/hm_item_vectors_kaggle.py`
(team-only files; download the `hm_vectors` folder from the notebook's Output tab).
Then, on a machine with the RQ1 requirements:

```bat
python scripts/photo_to_candidates.py --photo my_photo.jpg --vectors data/hm_vectors --articles data/hm/articles.csv --show 10
```

The photo is cropped with the fixed RQ1 detector settings, each crop is embedded with
FashionCLIP, and the whole H&M catalogue is searched exactly; an article's score is its
best cosine similarity over the crops. One JSON per photo goes to `outputs/candidates/`
(format in `docs/rq1_result_schema.md`, section 4). `--crop-ids` searches only the garments
the shopper picks; `--no-detector` uses the whole photo. Use your own photos for a shared
demo; DeepFashion images stay on this machine.

On Windows, `7_foto_aday.bat` runs this for every photo in `data/fotolar/` with both
encoders. A per-garment experiment (`8_foto_aday_parca.bat`, not evaluated) and the items
the team should review are in `docs/b_review_notes.md`.
