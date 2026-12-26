# Template-based demo scenarios (example top-10 for the report)

The instructor asked for an example output: "for a shopper like this profile, the
hybrid top-10 is this". This note shows how to make that table. It is a
demonstration of the cascade, not an evaluated result.

## What it does

1. `scripts/demo_scenarios.py select` reads H&M purchases up to `train_end`
   (validation and test rows are dropped while the file is read) and picks one
   customer per template in `configs/demo_scenarios.json`:

   | Role | Rule |
   | --- | --- |
   | `new_shopper` | no fit-window purchase (synthetic id `new-shopper-demo`) |
   | `trousers_buyer` | at least 10 purchases, at least 50% `product_type_name` = Trousers |
   | `dress_buyer` | at least 10 purchases, at least 50% Dress |
   | `repeat_buyer` | at least 10 purchases, at least 30% repeated purchases |

   Within a template the script picks a typical match, not the most extreme one:
   the purchase count closest to the median of the matching customers, then the
   share closest to their median share, then the smallest id. (Taking the highest
   share picked bulk buyers, e.g. 100 purchases of one article.) The choice is deterministic, so
   every teammate gets the same users.
2. `scripts/hybrid_demo.py` (workstream A, unchanged) ranks one photo's 100 visual
   candidates for those users.
3. `scripts/demo_scenarios.py table` writes `.md`, `.csv` and `.json`: one column
   for the visual order and one per profile, each cell "product type, colour",
   `*` when the shopper bought that article in the fit window, and one line per
   profile (purchase count, top types and colours with shares).

## Run it (Windows)

Put the H&M files where the script finds them (`data\hm`, `data`, or the folder above the
repository) or set `HM_DATA`. Run `7_foto_aday.bat` once for the photos, then double-click
`11_senaryolar.bat`. To change the defaults, open `cmd` in the repository folder first:

    set HM_DATA=C:\path\to\h-and-m-personalized-fashion-recommendations
    set CAND=outputs\candidates\foto2_fashionclip.json
    set VECTORS=data\2627RS_hm_vectors
    11_senaryolar.bat

- `MODEL=vbpr` (default) matches the report: the cascade re-ranks by the VBPR score. It fits on the
  whole fit window with the selected settings in `configs/demo_tuned_params.json` (copied from the
  v1.0 supplementary `baseline_results.json`). With an NVIDIA GPU this takes minutes; on a CPU it
  can take hours. It needs the vector folder.
- `MODEL=repurchase` uses `--light`: only the chosen users' history and the last 30 days are read,
  no GPU and no vectors, a few minutes. Use it for a quick check.

The same steps by hand:

    python scripts/demo_scenarios.py select --data D:/irs_proje --out-dir outputs/scenarios
    python scripts/hybrid_demo.py --data D:/irs_proje --candidates outputs/candidates/foto2_fashionclip.json ^
        --demo-users outputs/scenarios/scenario_users.json --model vbpr --vectors data/hm_vectors ^
        --params-from configs/demo_tuned_params.json --out outputs/scenarios/foto2_cascade_vbpr.json
    python scripts/demo_scenarios.py table --candidates outputs/candidates/foto2_fashionclip.json ^
        --cascade outputs/scenarios/foto2_cascade_vbpr.json ^
        --profiles outputs/scenarios/scenario_profiles.json --articles D:/irs_proje/articles.csv ^
        --out outputs/scenarios/foto2_table_vbpr

## What may leave the laptop

| File | Holds | Report / GitHub |
| --- | --- | --- |
| `scenario_users.json`, `*_cascade_*.json` | customer ids | no; keep local (`outputs/` is ignored) |
| `scenario_profiles.json` | counts, shares, bought article ids | no |
| `*_table_*.md`, `*_table_*.csv` | product type, colour, profile lines | yes, as an illustration |

No H&M image goes into the table. Use only photos you may use (your own).

## Cold-shopper rule

The report says a shopper with no fit-window purchase switches to the visual
order. `table` follows that rule by default (`--cold-rule switch`), so the new
shopper shares the "Visual only" column. `hybrid_demo.py` and the demo UI's
cascade path give that shopper the model's popularity fallback instead; to show
that, pass `--cold-rule model`. The team should pick one rule and make the
report, `hybrid_demo.py` and the UI say the same thing.

## Tests

    python -m pytest -q tests/test_demo_scenarios.py

The tests use small synthetic tables only.
