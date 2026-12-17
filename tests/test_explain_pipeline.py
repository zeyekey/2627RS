"""Synthetic tests for the end-to-end per-item explanation helper."""

from __future__ import annotations

from src.explain.evidence import ArticleEvidence
from src.explain.pipeline import explain_items
from src.explain.verifier import RuleBasedVerifier


def _evidence() -> ArticleEvidence:
    return ArticleEvidence(
        article_id=12,
        product_type_name="Dress",
        product_group_name="Full body",
        colour_group_name="Black",
        perceived_colour_value_name="Dark",
        graphical_appearance_name="Solid",
        department_name="Ladies",
        section_name="Dresses",
        garment_group_name="Dresses",
        detail_desc="A cotton dress.",
    )


class _RecordingGenerator:
    def __init__(self):
        self.received = []

    def generate(self, evidence):
        self.received.append(evidence)
        return "A black dress. It is comfortable."


def test_pipeline_limits_generator_evidence_and_labels_unverified_text() -> None:
    evidence = _evidence()
    generator = _RecordingGenerator()

    result = explain_items([12], {12: evidence}, generator, RuleBasedVerifier())[0]

    assert generator.received[0].product_group_name is None
    assert generator.received[0].perceived_colour_value_name is None
    assert generator.received[0].section_name is None
    assert generator.received[0].garment_group_name is None
    assert result["text_before"] == "A black dress. It is comfortable."
    assert result["text_before_label"] == "UNVERIFIED"
    assert [row["verdict"] for row in result["verdicts"]] == ["supported", "not_checkable"]
    assert result["text_after"] == "A black dress. It is comfortable."


def test_pipeline_errors_when_catalogue_item_is_missing() -> None:
    generator = _RecordingGenerator()

    try:
        explain_items([99], {}, generator, RuleBasedVerifier())
    except ValueError as exc:
        assert "no catalogue evidence for article_id 99" in str(exc)
    else:
        raise AssertionError("missing catalogue evidence should fail clearly")
