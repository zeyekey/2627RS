# Photo-to-Shop: code

## Setup

Python 3.12 is recommended. On Windows, PyTorch 2.14 with Python 3.15.0 crashes when it is used outside the main thread, which stops the demo.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-rq1.txt   # RQ1 and photo search in the demo; install PyTorch first
```

## Data

Not included, because the licences do not allow it. `python scripts/get_data.py --out data` downloads the H&M tables; `docs/datasets.md` lists every source. Expected places: `data/transactions_train.csv`, `data/articles.csv`, `data/images/`, `data/hm_vectors/hm_vectors/`, `data/deepfashion/`.

## One command

```
python scripts/run_all.py
```

runs the tests, RQ1, RQ2 and RQ3. A part whose data is missing is skipped and named at the end. `--only tests` works without any data; `--dry-run` prints the commands. RQ2 needs an NVIDIA GPU with 4 GB for VBPR. All H&M runs use the validation week; the test week is dropped while the file is read.

## What each step writes

| Step | Output | In the report |
|---|---|---|
| `rq1_retrieval.py`, `rq1_analysis.py`, `rq1_diagnostics.py` | `outputs/rq1/` | RQ1 tables |
| `run_baselines.py` | `outputs/rq2_validation/baseline_results.json` | Selected settings |
| `run_rq2_v11.py`, `rq2_significance_v11.py`, `rq2_report_v11.py` | `outputs/rq2_v11/`, `outputs/rq2_v11_84d/`, `reports/rq2_v11.json` | RQ2 results and tests |
| `run_rq3.py`, `rq3_export_summary.py` | `outputs/rq3/` | RQ3 numbers |
| `run_demo_ui.py` | local web page | Demonstration |

`configs/` holds the split, the search grids, the detector settings and the RQ3 prompt. `src/` has `data`, `models` (with training), `eval`, `retrieval`, `explain` and `demo_ui`. `tests/` checks the metrics on hand-computed examples; its last output is `tests/test_output.txt`.
