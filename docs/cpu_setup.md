# Running workstream B code without a GPU

Everything in workstream B runs on a CPU. Only the full RQ1 runs on 47,434
DeepFashion photos are too slow without a GPU, and those results are already in
`reports/`.

## 1. What you need for which step

| Step | Needs torch? | Needs H&M vectors? | Needs H&M csv? |
| --- | --- | --- | --- |
| Photo to candidates (`7_foto_aday.bat`, `scripts/photo_to_candidates.py`) | yes | yes | only for `--show` names |
| Scenario users and top-10 table (`11_senaryolar.bat`, model `repurchase`) | no | no | yes |
| Same with `MODEL=vbpr` | no | yes | yes |
| Demo UI (`run_demo_ui.bat`) | yes, to encode a new photo | yes | yes |

If you only need the hybrid lists or the report table, you can skip torch: ask
Alara for her `outputs/candidates/*.json` files (team Drive), put them in your
`outputs/candidates/` folder and run `11_senaryolar.bat`. These files hold H&M
article ids and crop boxes, no images; keep them inside the team.

## 2. Install (Windows)

Double-click `1b_kurulum_cpu.bat`. It makes `.venv`, installs the CPU build of
PyTorch and the packages in `requirements.txt` and `requirements-rq1.txt`, and
runs a few tests. By hand:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt -r requirements-rq1.txt

`1_kurulum.bat` installs the CUDA build (about 2.5 to 3 GB). On a computer without
an NVIDIA GPU that build still runs on the CPU, but the download is much larger
for nothing.

If `implicit` does not install, ALS and BPR will not run; Repurchase, Popularity
and VBPR still do.

## 3. First run downloads the models

The first call to FashionCLIP, CLIP or Grounding DINO downloads the model from
Hugging Face, about 2 GB for all three, into `%USERPROFILE%\.cache\huggingface`.
This happens once. A slow first run is the download, not the code.

## 4. Photo to candidates on a CPU

    python scripts/photo_to_candidates.py --photo data/fotolar/foto2.jpg --vectors data/hm_vectors ^
        --encoder fashionclip --device cpu --k 100

- The detector (Grounding DINO) is the slowest step on a CPU. `--no-detector`
  searches with the whole photo instead of garment crops (the same as the
  pipeline's fallback when no box is found). Say so if you report such a list.
- `--crop-ids 0` searches with one garment only, after a first run has shown the
  crop ids.
- The vector search itself is fast: exact search over about 105K articles.

## 5. Where the files go

| What | Default place | Override |
| --- | --- | --- |
| H&M `articles.csv`, `transactions_train.csv` | `data\hm\` | `--data`, or `set HM_DATA=D:\irs_proje` for `11_senaryolar.bat` |
| H&M vectors (team Drive, `2627RS_hm_vectors`) | `data\hm_vectors\`, the folder that holds `fashionclip_vectors_fp16.npy` | `--vectors`, `set VECTORS=...`, or `PHOTO_SHOP_VECTORS` for the UI |
| Your photos | `data\fotolar\` | `--photo` |

`data/` and `outputs/` are ignored by git: H&M files, vectors, photos and outputs
never go to GitHub.
