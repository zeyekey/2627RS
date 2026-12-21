"""Hand-checked synthetic cases for the RQ3 rule-based verifier."""

from __future__ import annotations

from src.explain.claims import Claim
from src.explain.evidence import ArticleEvidence
from src.explain.verifier import RuleBasedVerifier, verify_and_filter


def _evidence(**overrides: str | None) -> ArticleEvidence:
    values: dict[str, str | None] = {
        "article_id": 101,
        "product_type_name": "Dress",
        "product_group_name": "Garment Full body",
        "colour_group_name": "Black",
        "perceived_colour_value_name": "Dark",
        "graphical_appearance_name": "Solid",
        "department_name": "Ladies Dresses",
        "section_name": "Dresses",
        "garment_group_name": "Dresses",
        "detail_desc": None,
    }
    values.update(overrides)
    return ArticleEvidence(**values)  # type: ignore[arg-type]


def _claim(text: str) -> Claim:
    return Claim(explanation_id="exp-1", claim_id="exp-1:claim-001", text=text)


def test_black_item_and_red_cotton_dress_rejects_conflicting_colour() -> None:
    result = RuleBasedVerifier().verify(_claim("A red cotton dress"), _evidence())

    assert result.verdict == "unsupported"
    assert "colour" in result.reason


def test_black_dress_is_supported_by_catalogue_fields() -> None:
    result = RuleBasedVerifier().verify(_claim("A black dress"), _evidence())

    assert result.verdict == "supported"
    assert "colour_group_name" in result.checked_fields
    assert "product_type_name" in result.checked_fields


def test_negated_evidenced_colour_is_unsupported() -> None:
    result = RuleBasedVerifier().verify(_claim("It is not black"), _evidence())

    assert result.verdict == "unsupported"


def test_subjective_claim_is_not_checkable() -> None:
    result = RuleBasedVerifier().verify(_claim("Comfortable"), _evidence())

    assert result.verdict == "not_checkable"


def test_missing_detail_description_makes_material_not_checkable() -> None:
    result = RuleBasedVerifier().verify(_claim("Cotton"), _evidence(detail_desc=None))

    assert result.verdict == "not_checkable"
    assert "detail_desc" in result.checked_fields


def test_configured_synonym_matches_catalogue_value(tmp_path) -> None:
    synonyms_path = tmp_path / "synonyms.yaml"
    synonyms_path.write_text(
        "synonyms:\n  product_type:\n    dress: [dress, gown]\n",
        encoding="utf-8",
    )

    result = RuleBasedVerifier(synonyms_path=synonyms_path).verify(_claim("A gown"), _evidence())

    assert result.verdict == "supported"


def test_extra_catalogue_fields_are_off_by_default_and_configurable() -> None:
    evidence = _evidence(product_type_name=None, garment_group_name="Dress")

    assert RuleBasedVerifier().verify(_claim("A dress"), evidence).verdict == "not_checkable"
    assert (
        RuleBasedVerifier(use_extra_fields=True).verify(_claim("A dress"), evidence).verdict
        == "supported"
    )


def test_filter_drops_only_unsupported_and_returns_all_verdicts() -> None:
    claims = [
        Claim("exp-1", "c1", "A black dress"),
        Claim("exp-1", "c2", "A red dress"),
        Claim("exp-1", "c3", "Comfortable"),
    ]

    kept, verdicts = verify_and_filter(claims, _evidence())

    assert [claim.claim_id for claim in kept] == ["c1", "c3"]
    assert [verdict.verdict for verdict in verdicts] == [
        "supported",
        "unsupported",
        "not_checkable",
    ]


def test_not_checkable_claims_are_kept_by_default_and_optionally_dropped() -> None:
    claims = [
        Claim("exp-1", "c1", "A black dress"),
        Claim("exp-1", "c2", "Comfortable"),
    ]

    kept_default, default_verdicts = verify_and_filter(claims, _evidence())
    kept_dropped, dropped_verdicts = verify_and_filter(
        claims, _evidence(), drop_not_checkable=True
    )

    assert [claim.claim_id for claim in kept_default] == ["c1", "c2"]
    assert [claim.claim_id for claim in kept_dropped] == ["c1"]
    assert [result.verdict for result in default_verdicts] == ["supported", "not_checkable"]
    assert [result.verdict for result in dropped_verdicts] == ["supported", "not_checkable"]


def test_fit_neutral_construction_fact_can_match_detail_description() -> None:
    evidence = _evidence(detail_desc="Long sleeve dress with two pockets.")

    result = RuleBasedVerifier().verify(_claim("It has two pockets"), evidence)

    assert result.verdict == "supported"


def test_cue_stated_in_own_description_is_supported() -> None:
    evidence = _evidence(detail_desc="Fitted dress. Straight cut at the top and a zip at the back.")
    verdict = RuleBasedVerifier().verify(_claim("Straight cut at the top"), evidence)
    assert verdict.verdict == "supported"


def test_product_type_absent_from_type_and_description_stays_unsupported() -> None:
    evidence = _evidence(detail_desc="Fitted dress with a zip at the back.")
    verdict = RuleBasedVerifier().verify(_claim("A cotton jacket"), evidence)
    assert verdict.verdict == "unsupported"
