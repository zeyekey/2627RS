"""Synthetic tests for deterministic atomic-claim splitting."""

from __future__ import annotations

from src.explain.claims import RuleBasedClaimSplitter, split_claims


def test_splitter_splits_sentences_and_attribute_connectors() -> None:
    claims = split_claims(
        "A black dress with a floral pattern and cotton fabric. It has long sleeves.",
        "item-7",
    )

    assert [claim.text for claim in claims] == [
        "A black dress",
        "a floral pattern",
        "cotton fabric",
        "It has long sleeves",
    ]
    assert [claim.claim_id for claim in claims] == [
        "item-7:claim-001",
        "item-7:claim-002",
        "item-7:claim-003",
        "item-7:claim-004",
    ]
    assert all(claim.explanation_id == "item-7" for claim in claims)


def test_splitter_keeps_non_attribute_with_phrase_together() -> None:
    claims = split_claims("A dress with a lovely look.", "item-8")

    assert len(claims) == 1
    assert claims[0].text == "A dress with a lovely look"


def test_splitter_is_replaceable_through_interface() -> None:
    splitter = RuleBasedClaimSplitter()

    assert splitter.split("Black.", "item-9")[0].text == "Black"
