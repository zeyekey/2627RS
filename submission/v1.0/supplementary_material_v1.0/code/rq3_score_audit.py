"""Score a completed RQ3 human audit and emit aggregate-only tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.eval.rq3 import human_audit_metrics, verifier_judged_shares
from src.explain.audit import load_filled_audit


def _load_claim_rows(path: str | Path) -> list[dict[str, str]]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    required = {"explanation_id", "article_id", "claim_id", "verifier_verdict"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"claims CSV is missing required columns: {', '.join(missing)}")
    return frame.to_dict(orient="records")


def _validate_audit_against_claims(
    audit_rows: list[dict[str, str]],
    claim_rows: list[dict[str, str]],
) -> None:
    claims = {
        (row["explanation_id"], row["claim_id"]): row
        for row in claim_rows
    }
    for row in audit_rows:
        key = (row["explanation_id"], row["claim_id"])
        claim = claims.get(key)
        if claim is None:
            raise ValueError(f"audit row refers to claim missing from claims CSV: {key}")
        if row["verifier_verdict"] != claim["verifier_verdict"]:
            raise ValueError(f"verifier verdict mismatch between audit and claims CSV for {key}")
        if row["article_id"] != claim["article_id"]:
            raise ValueError(f"article_id mismatch between audit and claims CSV for {key}")


def _format_estimate(value: dict[str, Any]) -> str:
    estimate = value.get("value")
    interval = value.get("ci95")
    if estimate is None:
        return "NA"
    if interval is None:
        return f"{estimate:.3f} (CI unavailable)"
    return f"{estimate:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def _comparison_tables(metrics: dict[str, Any]) -> tuple[str, str, str, str]:
    human = metrics["human_labelled"]
    columns = ("including_not_checkable", "excluding_not_checkable")
    markdown_main = [
        "| Evaluation | Including not_checkable (95% CI) | Excluding not_checkable (95% CI) |",
        "|---|---:|---:|",
    ]
    latex_main = [
        r"\begin{tabular}{lcc}",
        r"\hline",
        r"Evaluation & Including not\_checkable (95\% CI) & Excluding not\_checkable (95\% CI) \\",
        r"\hline",
    ]
    for key, label in (("without_verification", "Without verification"), ("with_verification", "With verification")):
        values = [_format_estimate(human[key][column]) for column in columns]
        markdown_main.append(f"| {label} | {values[0]} | {values[1]} |")
        latex_main.append(f"{label} & {values[0]} & {values[1]} \\")
    latex_main.extend([r"\hline", r"\end{tabular}"])

    second_metrics = (
        ("verifier_precision_for_unsupported", "Verifier precision (unsupported)"),
        ("verifier_recall_for_unsupported", "Verifier recall (unsupported)"),
        ("human_supported_claims_wrongly_dropped", "Human-supported claims wrongly dropped"),
    )
    markdown_audit = [
        "| Audit measure | Including not_checkable (95% CI) | Excluding not_checkable (95% CI) |",
        "|---|---:|---:|",
    ]
    latex_audit = [r"\begin{tabular}{lcc}", r"\hline", r"Measure & Including not\_checkable (95\% CI) & Excluding not\_checkable (95\% CI) \\", r"\hline"]
    for key, label in second_metrics:
        values = [_format_estimate(human[key][column]) for column in columns]
        markdown_audit.append(f"| {label} | {values[0]} | {values[1]} |")
        latex_label = label.replace("_", r"\_")
        latex_audit.append(f"{latex_label} & {values[0]} & {values[1]} \\")
    latex_audit.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(markdown_main) + "\n", "\n".join(latex_main) + "\n", "\n".join(markdown_audit) + "\n", "\n".join(latex_audit) + "\n"


def score_audit(
    audit_path: str | Path,
    claims_path: str | Path,
    output_dir: str | Path,
    *,
    export_summary: str | Path | None = None,
) -> dict[str, Any]:
    audit_rows = load_filled_audit(audit_path)
    claim_rows = _load_claim_rows(claims_path)
    _validate_audit_against_claims(audit_rows, claim_rows)
    metrics = {
        **human_audit_metrics(audit_rows),
        "verifier_judged_circular": verifier_judged_shares(claim_rows),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "rq3_audit_results.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    main_md, main_tex, audit_md, audit_tex = _comparison_tables(metrics)
    (destination / "rq3_table.md").write_text(
        "## Human-labelled shares\n\n" + main_md + "\n## Verifier audit\n\n" + audit_md,
        encoding="utf-8",
    )
    (destination / "rq3_table.tex").write_text(main_tex + "\n" + audit_tex, encoding="utf-8")

    if export_summary is not None:
        summary_path = Path(export_summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        aggregate_only = {
            "human_labelled": metrics["human_labelled"],
            "verifier_judged_circular": metrics["verifier_judged_circular"],
            "n_audited_claims": metrics["n_audited_claims"],
            "n_audited_explanations": metrics["n_audited_explanations"],
            "bootstrap": metrics["bootstrap"],
        }
        summary_path.write_text(
            json.dumps(aggregate_only, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, help="filled audit CSV")
    parser.add_argument("--claims", required=True, help="claims.csv from the same RQ3 run")
    parser.add_argument("--out", required=True, help="local aggregate output directory")
    parser.add_argument("--export-summary", default=None, help="optional aggregate-only JSON path")
    args = parser.parse_args(argv)
    try:
        result = score_audit(args.audit, args.claims, args.out, export_summary=args.export_summary)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps({"n_audited_claims": result["n_audited_claims"], "n_audited_explanations": result["n_audited_explanations"]}, indent=2))
    print(f"aggregate tables written under {Path(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
