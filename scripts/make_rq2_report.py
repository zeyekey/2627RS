"""Write a Markdown report from ``baseline_results.json`` (validation only).

No model is refit and no test-week number is read. Missing models are listed as
not run, never filled in.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["popularity", "repurchase", "als", "bpr", "vbpr"]


def _fmt(value: float | None, digits: int = 5) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _cell(metrics: dict, key: str) -> tuple[float | None, float | None]:
    mean = metrics.get(f"{key}_mean")
    std = metrics.get(f"{key}_std")
    return (None if mean is None else float(mean), None if std is None else float(std))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="outputs/rq2_validation/baseline_results.json")
    parser.add_argument("--out", default="outputs/rq2_validation/rq2_validation_report.md")
    args = parser.parse_args()

    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    models = data.get("models", {})
    if data.get("final"):
        raise SystemExit("results contain a --final run; refusing to report it from this script")

    lines: list[str] = []
    lines.append("# RQ2 validation results (H&M, validation week only)\n")
    split = data.get("split", {})
    lines.append(
        f"Train through {split.get('train_end')}; validation {split.get('val_start')} to "
        f"{split.get('val_end')}. The reserved test week was not scored.\n"
    )
    lines.append(
        f"Trial budget {data.get('trial_budget')} per model (seed {data.get('seeds', [None])[0]}); "
        f"the winning setting is refit on seeds {data.get('seeds')}. "
        f"Selection metric {data.get('selection_metric')}. "
        f"Catalogue size {data.get('catalogue_size')}.\n"
    )
    lines.append(
        "The data ends on 2020-09-22, so there is no later blind week. "
        "The test week is disclosed in the split report and is not called unseen.\n"
    )

    lines.append("## Accuracy (mean ± std over seeds)\n")
    lines.append("| Model | MAP@10 | MAP@12 | MAP@20 | Recall@10 | Recall@12 | Recall@20 |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in ORDER:
        record = models.get(name)
        if not record or "validation" not in record:
            lines.append(f"| {name} | not run | | | | | |")
            continue
        metrics = record["validation"]["metrics"]
        cells = []
        for key in ("map@10", "map@12", "map@20", "recall@10", "recall@12", "recall@20"):
            mean, std = _cell(metrics, key)
            cells.append("n/a" if mean is None else f"{mean:.5f} ± {std or 0:.5f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines.append("\n## Cold start and slices (MAP@12)\n")
    lines.append("| Model | Overall | Warm items | Cold items | Cold users |")
    lines.append("|---|---|---|---|---|")
    for name in ORDER:
        record = models.get(name)
        if not record or "validation" not in record:
            continue
        metrics = record["validation"]["metrics"]
        values = [_cell(metrics, key)[0] for key in ("map@12", "map@12_warm", "map@12_cold", "map@12_cold_user")]
        lines.append(f"| {name} | " + " | ".join(_fmt(value) for value in values) + " |")
    any_metrics = next(
        (record["validation"]["metrics"] for record in models.values() if "validation" in record),
        {},
    )
    lines.append(
        f"\nUsers scored: {_fmt(_cell(any_metrics, 'n_users')[0], 0)}; "
        f"users with a cold item in truth: {_fmt(_cell(any_metrics, 'n_users_cold_item')[0], 0)}; "
        f"cold users (no fit purchase): {_fmt(_cell(any_metrics, 'n_users_cold_user')[0], 0)}. "
        "Cold-item MAP is 0 for models that cannot emit an item with no fit-window purchase "
        "(popularity, repurchase, ALS, BPR). VBPR can score such items through the FashionCLIP "
        "vector, yet its cold-item MAP is also 0 in the selected setting: in this run the visual "
        "term did not lift any cold item into a top-12 list that matched a purchase. "
        "Cold users receive the popularity fallback in every model, so their column is not a "
        "model comparison.\n"
    )

    lines.append("## Beyond accuracy\n")
    lines.append("| Model | Coverage@10 | Coverage@20 | Gini@10 | Gini@20 |")
    lines.append("|---|---|---|---|---|")
    for name in ORDER:
        record = models.get(name)
        if not record or "validation" not in record:
            continue
        metrics = record["validation"]["metrics"]
        values = [_cell(metrics, key)[0] for key in ("coverage@10", "coverage@20", "gini@10", "gini@20")]
        lines.append(f"| {name} | " + " | ".join(_fmt(value) for value in values) + " |")
    lines.append(
        "\nCoverage is distinct articles in any top-K list divided by the catalogue. "
        "Gini includes zero-exposure articles; 0 is even exposure, 1 is one article only.\n"
    )

    lines.append("## Selected settings\n")
    for name in ORDER:
        record = models.get(name)
        if record and "validation" in record:
            lines.append(f"- {name}: `{json.dumps(record['best_params'], sort_keys=True)}`")

    reference = data.get("reference_model")
    if reference:
        lines.append(
            f"\n## Reference\n\nReference (best non-VBPR by validation MAP@12, fixed before VBPR): "
            f"**{reference}** at {_fmt(data.get('reference_map@12'))}."
        )
        if "vbpr_minus_reference_map@12" in data:
            lines.append(
                f"\nVBPR minus reference, MAP@12: {data['vbpr_minus_reference_map@12']:+.5f}."
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
