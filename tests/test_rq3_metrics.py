"""Hand-computed tests for RQ3 shares, audit scoring, and bootstrap intervals."""

from __future__ import annotations

import pytest

from src.eval.rq3 import (
    human_audit_metrics,
    supported_claim_share,
    verifier_judged_shares,
)


def test_supported_share_hand_computed_example() -> None:
    result = supported_claim_share(["supported", "supported", "supported", "unsupported"])

    assert result == {"including_not_checkable": 0.75, "excluding_not_checkable": 0.75}


def test_supported_share_reports_both_not_checkable_denominators() -> None:
    result = supported_claim_share(["supported", "unsupported", "not_checkable"])

    assert result["including_not_checkable"] == pytest.approx(1 / 3)
    assert result["excluding_not_checkable"] == pytest.approx(0.5)


def test_verifier_judged_outputs_are_labelled_circular_and_bootstrapped() -> None:
    rows = [
        {"explanation_id": "e1", "verifier_verdict": "supported"},
        {"explanation_id": "e1", "verifier_verdict": "unsupported"},
        {"explanation_id": "e2", "verifier_verdict": "not_checkable"},
    ]

    result = verifier_judged_shares(rows, n_resamples=50)

    assert result["label"] == "verifier-judged, circular"
    assert result["without_verification"]["including_not_checkable"]["value"] == pytest.approx(1 / 3)
    assert result["with_verification"]["including_not_checkable"]["value"] == pytest.approx(0.5)
    assert result["without_verification"]["including_not_checkable"]["ci95"] is not None


def test_human_metrics_use_kept_claims_and_report_verifier_errors() -> None:
    rows = [
        {"explanation_id": "e1", "human_label": "supported", "verifier_verdict": "supported"},
        {"explanation_id": "e2", "human_label": "unsupported", "verifier_verdict": "unsupported"},
        {"explanation_id": "e3", "human_label": "not_checkable", "verifier_verdict": "unsupported"},
        {"explanation_id": "e4", "human_label": "supported", "verifier_verdict": "unsupported"},
    ]

    result = human_audit_metrics(rows, n_resamples=100)
    human = result["human_labelled"]

    assert human["without_verification"]["including_not_checkable"]["value"] == 0.5
    assert human["without_verification"]["excluding_not_checkable"]["value"] == pytest.approx(2 / 3)
    assert human["with_verification"]["including_not_checkable"]["value"] == 1.0
    assert human["verifier_precision_for_unsupported"]["including_not_checkable"]["value"] == pytest.approx(1 / 3)
    assert human["verifier_precision_for_unsupported"]["excluding_not_checkable"]["value"] == 0.5
    assert human["verifier_recall_for_unsupported"]["excluding_not_checkable"]["value"] == 1.0
    assert human["human_supported_claims_wrongly_dropped"]["including_not_checkable"]["value"] == 0.5
    assert human["human_supported_claims_wrongly_dropped"]["including_not_checkable"]["ci95"] is not None


def test_invalid_human_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid human_label"):
        human_audit_metrics(
            [{"explanation_id": "e1", "human_label": "maybe", "verifier_verdict": "supported"}]
        )
