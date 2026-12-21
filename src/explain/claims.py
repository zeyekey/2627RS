"""Split generated explanations into deterministic, auditable claim units."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    """One claim linked to its explanation and stable within-explanation index."""

    explanation_id: str
    claim_id: str
    text: str


class ClaimSplitter(ABC):
    """Interface for interchangeable rule-based or model-based claim splitters."""

    @abstractmethod
    def split(self, explanation: str, explanation_id: str) -> list[Claim]:
        """Return ordered claims for one explanation."""


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_ATTRIBUTE_CUE = re.compile(
    r"\b(?:black|white|red|blue|green|yellow|pink|purple|orange|brown|beige|"
    r"grey|gray|navy|cream|dress|gown|blouse|shirt|skirt|trousers|pants|"
    r"jeans|jacket|coat|sweater|cardigan|top|shorts|leggings|vest|hoodie|"
    r"floral|striped|stripe|checked|plaid|solid|printed|print|cotton|wool|"
    r"silk|linen|polyester|viscose|leather|sleeve|sleeves|sleeveless|"
    r"neckline|collar|zipper|zip|button|closure|pocket|lining|hem|cuff|waistband|"
    r"department|colour|color|"
    r"pattern|material|fabric|product type)\b",
    flags=re.IGNORECASE,
)
_CONNECTORS: Sequence[re.Pattern[str]] = (
    re.compile(r"\s+and\s+", flags=re.IGNORECASE),
    re.compile(r",\s*"),
    re.compile(r"\s+with\s+", flags=re.IGNORECASE),
)


def _has_attribute_statement(text: str) -> bool:
    return bool(_ATTRIBUTE_CUE.search(text))


def _split_if_attribute_join(text: str, connector: re.Pattern[str]) -> list[str]:
    """Split at a connector only when both neighboring pieces contain attribute cues."""
    matches = list(connector.finditer(text))
    split_positions: list[tuple[int, int]] = []
    segment_start = 0

    for match in matches:
        left = text[segment_start : match.start()].strip()
        right = text[match.end() :].strip()
        if left and right and _has_attribute_statement(left) and _has_attribute_statement(right):
            split_positions.append((match.start(), match.end()))
            segment_start = match.end()

    if not split_positions:
        return [text]

    parts: list[str] = []
    segment_start = 0
    for start, end in split_positions:
        part = text[segment_start:start].strip(" \t,;:")
        if part:
            parts.append(part)
        segment_start = end
    final_part = text[segment_start:].strip(" \t,;:")
    if final_part:
        parts.append(final_part)
    return parts


def split_explanation(explanation: str) -> list[str]:
    """Sentence-split, then split coordinated attribute statements conservatively."""
    if not isinstance(explanation, str):
        raise TypeError("explanation must be a string")

    claims: list[str] = []
    for sentence in _SENTENCE_BOUNDARY.split(explanation.strip()):
        current = [sentence.strip(" \t\r\n.!?;")]
        for connector in _CONNECTORS:
            next_parts: list[str] = []
            for part in current:
                next_parts.extend(_split_if_attribute_join(part, connector))
            current = next_parts
        claims.extend(part for part in current if part)
    return claims


class RuleBasedClaimSplitter(ClaimSplitter):
    """Deterministic sentence and attribute-connector splitter."""

    def split(self, explanation: str, explanation_id: str) -> list[Claim]:
        if not explanation_id:
            raise ValueError("explanation_id must not be empty")
        return [
            Claim(
                explanation_id=explanation_id,
                claim_id=f"{explanation_id}:claim-{index:03d}",
                text=text,
            )
            for index, text in enumerate(split_explanation(explanation), start=1)
        ]


def split_claims(explanation: str, explanation_id: str) -> list[Claim]:
    """Convenience function using the default rule-based splitter."""
    return RuleBasedClaimSplitter().split(explanation, explanation_id)
