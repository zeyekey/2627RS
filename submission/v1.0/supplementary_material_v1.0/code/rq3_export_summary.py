"""Export aggregate RQ3 numbers (no article text, no claims) from a run folder into reports/.

    python scripts/rq3_export_summary.py --run outputs/rq3/val_template --label calibration \
        --out reports/rq3_calibration.json

The run folder is the output of ``scripts/run_rq3.py`` (``rq3_run.json`` + ``claims.csv``).
For a template-generator run every claim copies a catalogue field, so every claim is true by
construction: an ``unsupported`` verdict is a verifier false rejection and ``not_checkable`` is a
coverage gap. That is what makes the template run a calibration of the verifier.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.loads((run / "rq3_run.json").read_text(encoding="utf-8"))
    reasons, fields = Counter(), Counter()
    with (run / "claims.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["verifier_verdict"] == "unsupported":
                reasons[row["reason"]] += 1
            if row["verifier_verdict"] == "not_checkable":
                fields[row["reason"]] += 1
    log = json.loads((run / "runs" / "rq3_run.json").read_text(encoding="utf-8"))
    cfg = log.get("config", {})
    prov = {"period": meta.get("period"), "seed": log.get("seed"), "date_utc": log.get("date_utc"),
            "git_commit": log.get("git_commit"),
            **{k: cfg[k] for k in ("generator", "n", "unit", "use_extra_fields", "drop_not_checkable",
                                   "model_config", "note") if k in cfg}}
    out = {
        "label": a.label,
        "provenance": prov,
        "counts": meta["counts"],
        "verifier_judged": meta["verifier_judged"],
        "unsupported_reasons": dict(reasons.most_common()),
        "not_checkable_reasons": dict(fields.most_common()),
    }
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("counts", "unsupported_reasons", "not_checkable_reasons")}, indent=1))


if __name__ == "__main__":
    main()
