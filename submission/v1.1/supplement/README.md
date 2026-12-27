# Supplementary material, v1.1 (I2RS 2627F, Group b)

| Folder | Content |
|---|---|
| `paper_source/` | Word source of the report, figures, references |
| `history/` | Contents of the earlier hand-ins v0.1, v0.2, v0.3 and v1.0 with their revision logs |
| `code/` | The repository without data: setup and commands in `code/README.md` |
| `data/` | No data set may be passed on; `get_data.py` and `README.md` say how to obtain each one |
| `runs/` | One folder per experiment, `YYMMDDHHMM-name`: settings, metrics, log, and a note |
| `cards/` | Dataset card, metric card, decision log |
| `demo/` | How to run the demonstration |

## Where each number comes from

| Part of the report | Run |
|---|---|
| RQ1 tables | `runs/2612061356-rq1-gt`, `runs/2612141320-rq1-det`, `runs/2612141322-rq1-det-both` |
| RQ2 results, tests and image-term ablation | `runs/2612272058-rq2-v11-comparison` (the numbers and tests of the report); its inputs are in `runs/2612271613-rq2-v11-full` and `runs/2612271613-rq2-v11-84d` |
| RQ2 tuning of popularity, repurchase, ALS and BPR | `runs/2612181946-rq2-v1.0-tuning` |
| RQ3 | `runs/2612211418-rq3-llm`, `runs/2612211400-rq3-calibration` |

Files with one value per customer keep a fixed order and carry no customer id.
