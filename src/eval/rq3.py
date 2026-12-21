"""Metrics and explanation-level uncertainty estimates for RQ3."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from src.explain.verifier import ClaimVerdict, Verdict

HUMAN_LABELS = frozenset({"supported", "unsupported", "not_checkable"})
DEFAULT_BOOTSTRAP_RESAMPLES = 1_000
DEFAULT_BOOTSTRAP_SEED = 42


def _verdict_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, ClaimVerdict):
        return value.verdict
    if isinstance(value, Mapping):
        verdict = value.get("verifier_verdict", value.get("verdict"))
        if isinstance(verdict, str):
            return verdict
    verdict = getattr(value, "verdict", None)
    if isinstance(verdict, str):
        return verdict
    raise ValueError(f"could not read a verdict from {value!r}")


def supported_claim_share(verdicts: Sequence[Any]) -> dict[str, float | None]:
    """Return supported share with and without not-checkable in the denominator."""
    values = [_verdict_value(value) for value in verdicts]
    invalid = sorted(set(values) - HUMAN_LABELS)
    if invalid:
        raise ValueError(f"unknown claim verdict(s): {', '.join(invalid)}")

    def share(include_not_checkable: bool) -> float | None:
        denominator = [
            value for value in values if include_not_checkable or value != "not_checkable"
        ]
        if not denominator:
            return None
        return sum(value == "supported" for value in denominator) / len(denominator)

    return {
        "including_not_checkable": share(True),
        "excluding_not_checkable": share(False),
    }


def validate_human_labels(rows: Sequence[Mapping[str, Any]]) -> None:
    """Reject missing or unrecognized human labels before audit scoring."""
    for index, row in enumerate(rows, start=1):
        label = row.get("human_label", "")
        if label not in HUMAN_LABELS:
            raise ValueError(
                f"invalid human_label on audit row {index}: {label!r}; "
                f"expected one of {sorted(HUMAN_LABELS)}"
            )


def _group_by_explanation(rows: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for index, row in enumerate(rows, start=1):
        explanation_id = row.get("explanation_id")
        if not isinstance(explanation_id, str) or not explanation_id:
            raise ValueError(f"missing explanation_id on row {index}")
        groups.setdefault(explanation_id, []).append(row)
    return list(groups.values())


def bootstrap_by_explanation(
    rows: Sequence[Mapping[str, Any]],
    metric: Callable[[Sequence[Mapping[str, Any]]], float | None],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Estimate a metric and percentile 95% interval by resampling explanations."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    groups = _group_by_explanation(rows)
    point = metric(rows)
    if not groups:
        return {"value": point, "ci95": None, "n_explanations": 0}

    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(n_resamples):
        sampled_indices = rng.integers(0, len(groups), size=len(groups))
        sampled_rows = [row for index in sampled_indices for row in groups[int(index)]]
        estimate = metric(sampled_rows)
        if estimate is not None and np.isfinite(estimate):
            estimates.append(float(estimate))
    interval = (
        [float(value) for value in np.percentile(estimates, [2.5, 97.5])]
        if estimates
        else None
    )
    return {"value": point, "ci95": interval, "n_explanations": len(groups)}


def _dual_share_estimates(
    rows: Sequence[Mapping[str, Any]],
    *,
    label_field: str,
    predicate: Callable[[Mapping[str, Any]], bool],
    eligible: Callable[[Mapping[str, Any], bool], bool] | None = None,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for include_not_checkable, key in (
        (True, "including_not_checkable"),
        (False, "excluding_not_checkable"),
    ):
        def metric(sample: Sequence[Mapping[str, Any]]) -> float | None:
            selected = [
                row
                for row in sample
                if (eligible(row, include_not_checkable) if eligible else True)
                and (include_not_checkable or row.get(label_field) != "not_checkable")
            ]
            if not selected:
                return None
            return sum(predicate(row) for row in selected) / len(selected)

        output[key] = bootstrap_by_explanation(
            rows,
            metric,
            seed=seed,
            n_resamples=n_resamples,
        )
    return output


def verifier_judged_shares(
    claim_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Report verifier-judged shares before/after filtering as circular estimates."""
    for index, row in enumerate(claim_rows, start=1):
        verdict = row.get("verifier_verdict", row.get("verdict"))
        if verdict not in HUMAN_LABELS:
            raise ValueError(f"invalid verifier verdict on claim row {index}: {verdict!r}")

    def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return _dual_share_estimates(
            rows,
            label_field="verifier_verdict",
            predicate=lambda row: row["verifier_verdict"] == "supported",
            seed=seed,
            n_resamples=n_resamples,
        )

    before = summarize(claim_rows)
    kept = [row for row in claim_rows if row["verifier_verdict"] != "unsupported"]
    after = summarize(kept)
    return {
        "label": "verifier-judged, circular",
        "without_verification": before,
        "with_verification": after,
    }


def human_audit_metrics(
    audit_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Compute human-labelled before/after shares and verifier error measures."""
    validate_human_labels(audit_rows)
    for index, row in enumerate(audit_rows, start=1):
        verdict = row.get("verifier_verdict", "")
        if verdict not in HUMAN_LABELS:
            raise ValueError(f"invalid verifier verdict on audit row {index}: {verdict!r}")

    without_verification = _dual_share_estimates(
        audit_rows,
        label_field="human_label",
        predicate=lambda row: row["human_label"] == "supported",
        seed=seed,
        n_resamples=n_resamples,
    )
    kept_rows = [row for row in audit_rows if row["verifier_verdict"] != "unsupported"]
    with_verification = _dual_share_estimates(
        kept_rows,
        label_field="human_label",
        predicate=lambda row: row["human_label"] == "supported",
        seed=seed,
        n_resamples=n_resamples,
    )

    def precision(include_not_checkable: bool) -> Callable[[Sequence[Mapping[str, Any]]], float | None]:
        def calculate(rows: Sequence[Mapping[str, Any]]) -> float | None:
            eligible = [
                row for row in rows
                if include_not_checkable or row["human_label"] != "not_checkable"
            ]
            predicted = [row for row in eligible if row["verifier_verdict"] == "unsupported"]
            if not predicted:
                return None
            return sum(row["human_label"] == "unsupported" for row in predicted) / len(predicted)
        return calculate

    def recall(include_not_checkable: bool) -> Callable[[Sequence[Mapping[str, Any]]], float | None]:
        def calculate(rows: Sequence[Mapping[str, Any]]) -> float | None:
            eligible = [
                row for row in rows
                if include_not_checkable or row["human_label"] != "not_checkable"
            ]
            actual = [row for row in eligible if row["human_label"] == "unsupported"]
            if not actual:
                return None
            found = sum(row["verifier_verdict"] == "unsupported" for row in actual)
            return found / len(actual)
        return calculate

    def wrongly_dropped(
        rows: Sequence[Mapping[str, Any]],
        include_not_checkable: bool,
    ) -> float | None:
        eligible = [
            row for row in rows
            if include_not_checkable or row["human_label"] != "not_checkable"
        ]
        human_supported = [row for row in eligible if row["human_label"] == "supported"]
        if not human_supported:
            return None
        dropped = sum(row["verifier_verdict"] == "unsupported" for row in human_supported)
        return dropped / len(human_supported)

    precision_output: dict[str, Any] = {}
    recall_output: dict[str, Any] = {}
    dropped_output: dict[str, Any] = {}
    for include_not_checkable, key in (
        (True, "including_not_checkable"),
        (False, "excluding_not_checkable"),
    ):
        precision_output[key] = bootstrap_by_explanation(
            audit_rows,
            precision(include_not_checkable),
            seed=seed,
            n_resamples=n_resamples,
        )
        recall_output[key] = bootstrap_by_explanation(
            audit_rows,
            recall(include_not_checkable),
            seed=seed,
            n_resamples=n_resamples,
        )
        dropped_output[key] = bootstrap_by_explanation(
            audit_rows,
            lambda rows, include=include_not_checkable: wrongly_dropped(rows, include),
            seed=seed,
            n_resamples=n_resamples,
        )

    return {
        "human_labelled": {
            "without_verification": without_verification,
            "with_verification": with_verification,
            "verifier_precision_for_unsupported": precision_output,
            "verifier_recall_for_unsupported": recall_output,
            "human_supported_claims_wrongly_dropped": dropped_output,
        },
        "n_audited_claims": len(audit_rows),
        "n_audited_explanations": len(_group_by_explanation(audit_rows)),
        "bootstrap": {"method": "percentile over explanations", "resamples": n_resamples, "seed": seed},
    }
