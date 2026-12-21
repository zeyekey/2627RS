# RQ3 run guide

Run commands from the repository root. H&M files, generated explanations, claims, and audit sheets stay local under `data/` or ignored `outputs/`.

## A. Windows dry run

```powershell
cd D:\irs_proje\2627RS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-rq3.txt
python scripts/run_rq3.py --dry-run --out outputs/rq3/dry_run --note ""
```

The synthetic run should write `explanations.jsonl`, `claims.csv`, `audit_template.csv`, `rq3_run.json`, and `runs/rq3_run.json` under `outputs/rq3/dry_run`.

## B. Kaggle setup and model smoke test

Attach the H&M competition data to a Kaggle notebook, then clone/attach this repository. Enable a GPU runtime (the planned runtime is 2 × T4) and internet access for the first model-weight download. Install the RQ3 dependencies and try three synthetic catalogue items:

```python
!pip install -r /kaggle/working/2627RS/requirements-rq3.txt
%cd /kaggle/working/2627RS
!python scripts/rq3_smoke_model.py --model-config configs/rq3_model.yaml
```

If the repo is attached at a different path, adjust the paths above. The model smoke script must finish successfully before starting the data run.
If you select `8bit` or `4bit` in the model config, install `bitsandbytes` separately in the notebook first.

## C. Validation development run

Use only the validation week while tuning. Start with 30 sampled articles, and inspect the local files under the chosen output folder. Do not use test-week data or metrics for development.

```powershell
python scripts/run_rq3.py --data <H&M-data-dir> --out outputs/rq3/dev --period validation --n 30 --seed 42 --unit article --generator hf --model-config configs/rq3_model.yaml --note ""
```

Inspect `explanations.jsonl`, `claims.csv`, `rq3_run.json`, and `runs/rq3_run.json`. You may tune the prompt, synonym table, and verifier rules using validation output only. Re-run validation as needed and record each protocol change in your own notes. Keep `--unit article` unless the team explicitly changes the protocol.

## D. Freeze and final test-week run

Before the final run, pin `revision` in `configs/rq3_model.yaml` to a model commit hash, review the prompt/model/synonym/verifier files, and commit the frozen configuration. The runner rejects an unpinned revision or uncommitted frozen files unless `--allow-dirty` is explicitly supplied and recorded in the run log.

```powershell
python scripts/run_rq3.py --data <H&M-data-dir> --out outputs/rq3/final --period test --final --n 200 --seed 42 --unit article --generator hf --note "<your protocol note>"
```

Run this once after the protocol is frozen. Do not rerun after viewing final numbers except to fix a documented bug; preserve the original run and note the bug and rerun reason.

## E. Human audit

Open `outputs/rq3/final/audit_template.csv` locally and fill `human_label` with exactly `supported`, `unsupported`, or `not_checkable` for every row. The template samples up to 50 explanations and includes all claims for each selected explanation. Plan for one label per row; with 50 explanations, the sheet will often contain roughly 50–200 claim rows, but use its actual row count.

## F–G. Score and export aggregates

```powershell
python scripts/rq3_score_audit.py --audit outputs/rq3/final/audit_template.csv --claims outputs/rq3/final/claims.csv --out outputs/rq3/audit_scored --export-summary reports/rq3_summary.json
```

Review `rq3_audit_results.json`, `rq3_table.md`, and `rq3_table.tex` under `outputs/rq3/audit_scored`. Only the aggregate summary belongs in `reports/rq3_summary.json`; never commit article text, claims, completed audit sheets, model outputs, or keys.
