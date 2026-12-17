"""Run item-level RQ3 explanation, claim splitting, and catalogue verification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from src.explain.claims import split_claims
from src.explain.evidence import ArticleEvidence
from src.explain.generator import PROMPT_FIELDS
from src.explain.verifier import ClaimVerifier, RuleBasedVerifier, verify_and_filter


def _prompt_only_evidence(evidence: ArticleEvidence) -> ArticleEvidence:
    """Copy only the five allowed evidence fields for the text generator."""
    fields = {field: getattr(evidence, field) for field in PROMPT_FIELDS}
    return ArticleEvidence(
        article_id=evidence.article_id,
        product_group_name=None,
        perceived_colour_value_name=None,
        section_name=None,
        garment_group_name=None,
        **fields,
    )


def _join_claims(claim_texts: Sequence[str]) -> str:
    text = ". ".join(value.strip().rstrip(".!? ") for value in claim_texts if value.strip())
    return text + ("." if text else "")


def explain_items(
    article_ids: Sequence[int],
    evidence_table: Mapping[int, ArticleEvidence],
    generator: Any,
    verifier: ClaimVerifier | RuleBasedVerifier,
) -> list[dict[str, Any]]:
    """Generate explanations with five fields, then return claims and verdicts.

    ``text_before`` is explicitly labelled unverified. ``text_after`` contains
    only claims retained by the verifier; not-checkable claims may be retained
    according to the verifier's configured default.
    """
    results: list[dict[str, Any]] = []
    for article_id in article_ids:
        if article_id not in evidence_table:
            raise ValueError(f"no catalogue evidence for article_id {article_id}")
        evidence = evidence_table[article_id]
        explanation_id = f"article-{article_id}"
        text_before = generator.generate(_prompt_only_evidence(evidence))
        if not isinstance(text_before, str):
            raise TypeError("generator.generate must return str")
        claims = split_claims(text_before, explanation_id)
        kept_claims, verdicts = verify_and_filter(claims, evidence, verifier=verifier)
        results.append(
            {
                "article_id": int(article_id),
                "text_before": text_before,
                "text_before_label": "UNVERIFIED",
                "claims": [
                    {"explanation_id": claim.explanation_id, "claim_id": claim.claim_id, "text": claim.text}
                    for claim in claims
                ],
                "verdicts": [
                    {
                        "claim_id": verdict.claim_id,
                        "verdict": verdict.verdict,
                        "checked_fields": list(verdict.checked_fields),
                        "reason": verdict.reason,
                    }
                    for verdict in verdicts
                ],
                "text_after": _join_claims([claim.text for claim in kept_claims]),
            }
        )
    return results
