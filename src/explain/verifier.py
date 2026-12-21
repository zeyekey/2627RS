"""Rule-based verification of catalogue claims with explicit uncertainty."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.explain.claims import Claim
from src.explain.evidence import ArticleEvidence

try:
    import yaml
except ImportError:  # pragma: no cover - exercised only in minimal installations
    yaml = None

Verdict = Literal["supported", "unsupported", "not_checkable"]
SynonymTable = dict[str, dict[str, tuple[str, ...]]]

DEFAULT_SYNONYMS_PATH = Path(__file__).resolve().parents[2] / "configs" / "rq3_synonyms.yaml"

_CATEGORY_FIELDS: Mapping[str, tuple[str, ...]] = {
    "colour": ("colour_group_name",),
    "product_type": ("product_type_name",),
    "pattern": ("graphical_appearance_name",),
    "department": ("department_name",),
    "detail": ("detail_desc",),
}
_EXTRA_CATEGORY_FIELDS: Mapping[str, tuple[str, ...]] = {
    "colour": ("perceived_colour_value_name",),
    "product_type": ("product_group_name", "garment_group_name"),
    "department": ("section_name",),
}
_SYNONYM_CATEGORY = {"detail": "material"}

_BASE_TERMS: Mapping[str, tuple[str, ...]] = {
    "colour": (
        "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
        "orange", "brown", "beige", "grey", "gray", "navy", "cream", "silver",
        "gold", "ivory", "khaki", "turquoise", "multicolour", "multi colour",
    ),
    "product_type": (
        "dress", "gown", "blouse", "shirt", "t-shirt", "tee", "skirt", "trousers",
        "pants", "jeans", "jacket", "coat", "sweater", "cardigan", "top", "shorts",
        "leggings", "vest", "hoodie", "socks", "shoes", "bra", "bag", "scarf", "hat",
    ),
    "pattern": (
        "solid", "floral", "flowered", "striped", "stripe", "checked", "check", "plaid",
        "polka dot", "printed", "print", "graphic", "animal print", "lace", "embroidered",
    ),
    "department": (
        "ladies", "lady", "women", "womens", "men", "mens", "kids", "children", "baby",
        "sport", "sports", "divided", "lingerie",
    ),
    "detail": (
        "cotton", "polyester", "wool", "silk", "linen", "viscose", "denim", "leather",
        "nylon", "elastane", "acrylic", "neckline", "crew neck", "v-neck", "round neck",
        "turtleneck", "collar", "sleeve", "sleeves", "sleeveless", "long-sleeved",
        "short-sleeved", "zip", "zipper", "button", "buttons", "buttoned", "tie", "closure",
        "hook-and-eye", "pocket", "pockets", "lining", "hem", "cuff", "cuffs", "waistband",
        "regular fit", "slim fit", "relaxed fit",
    ),
}
_SUBJECTIVE = re.compile(
    r"\b(?:comfortable|comfort|perfect for|ideal for|suitable for|flattering|"
    r"stylish|trendy|quality|high[- ]quality|fits? well|fits? poorly|perfect fit|"
    r"price|occasion|"
    r"season|summer|winter|spring|autumn|fall)\b|[$€£]\s*\d",
    flags=re.IGNORECASE,
)
_NEGATION = re.compile(r"\b(?:not|never|without|isn['’]t|isn t|is not|no)\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ClaimVerdict:
    """A claim's rule-based verdict and the catalogue fields considered."""

    explanation_id: str
    claim_id: str
    text: str
    verdict: Verdict
    checked_fields: tuple[str, ...]
    reason: str


class ClaimVerifier(ABC):
    """Interface for rule-based or future model-assisted claim verifiers."""

    @abstractmethod
    def verify(self, claim: Claim, evidence: ArticleEvidence) -> ClaimVerdict:
        """Return an auditable verdict for one claim."""


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w]+", " ", folded, flags=re.UNICODE).strip()


def _contains(text: str, term: str) -> bool:
    normalized_text = f" {_normalize(text)} "
    normalized_term = _normalize(term)
    return bool(normalized_term) and f" {normalized_term} " in normalized_text


def load_synonyms(path: str | Path = DEFAULT_SYNONYMS_PATH) -> SynonymTable:
    """Load a small category-to-canonical-to-alias mapping from UTF-8 YAML."""
    text = Path(path).read_text(encoding="utf-8")
    if yaml is None:
        document = _parse_small_yaml_subset(text)
    else:
        document = yaml.safe_load(text) or {}
    if not isinstance(document, dict) or not isinstance(document.get("synonyms", {}), dict):
        raise ValueError("synonym YAML must contain a 'synonyms' mapping")

    table: SynonymTable = {}
    for category, entries in document.get("synonyms", {}).items():
        if not isinstance(category, str) or not isinstance(entries, dict):
            raise ValueError("each synonym category must map canonical terms to aliases")
        normalized_entries: dict[str, tuple[str, ...]] = {}
        for canonical, aliases in entries.items():
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError("synonym canonical terms must be non-empty strings")
            if isinstance(aliases, str):
                alias_values = [aliases]
            elif isinstance(aliases, list) and all(isinstance(value, str) for value in aliases):
                alias_values = aliases
            else:
                raise ValueError(f"aliases for {canonical!r} must be a string or list of strings")
            terms = tuple(dict.fromkeys([canonical.strip(), *(value.strip() for value in alias_values if value.strip())]))
            normalized_entries[_normalize(canonical)] = terms
        table[category] = normalized_entries
    return table


def _parse_small_yaml_subset(text: str) -> dict[str, object]:
    """Parse the project's simple synonym YAML when PyYAML is not installed.

    Supports the documented ``synonyms -> category -> canonical -> [aliases]``
    layout, including block-list aliases. Full YAML remains handled by PyYAML
    when that declared project dependency is available.
    """
    document: dict[str, object] = {"synonyms": {}}
    categories = document["synonyms"]
    assert isinstance(categories, dict)
    current_category: str | None = None
    current_canonical: str | None = None
    saw_root = False

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            if stripped != "synonyms:":
                raise ValueError(f"unsupported synonym YAML at line {line_number}")
            saw_root = True
            current_category = None
            current_canonical = None
            continue
        if not saw_root:
            raise ValueError("synonym YAML must start with a 'synonyms:' mapping")
        if indent == 2 and ":" in stripped:
            current_category, raw_category_value = stripped.split(":", maxsplit=1)
            current_category = current_category.strip()
            if not current_category:
                raise ValueError(f"empty synonym category at line {line_number}")
            if raw_category_value.strip() not in {"", "{}"}:
                raise ValueError(f"expected an empty category mapping at line {line_number}")
            categories[current_category] = {}
            current_canonical = None
            continue
        if indent == 4 and ":" in stripped and current_category:
            canonical, raw_aliases = stripped.split(":", maxsplit=1)
            current_canonical = canonical.strip().strip("\"'")
            if not current_canonical:
                raise ValueError(f"empty canonical synonym at line {line_number}")
            category_entries = categories[current_category]
            assert isinstance(category_entries, dict)
            if raw_aliases.strip():
                alias_text = raw_aliases.strip()
                if not (alias_text.startswith("[") and alias_text.endswith("]")):
                    raise ValueError(f"expected an inline alias list at line {line_number}")
                aliases = [
                    value.strip().strip("\"'")
                    for value in alias_text[1:-1].split(",")
                    if value.strip().strip("\"'")
                ]
                category_entries[current_canonical] = aliases
            else:
                category_entries[current_canonical] = []
            continue
        if indent == 6 and stripped.startswith("- ") and current_category and current_canonical:
            category_entries = categories[current_category]
            assert isinstance(category_entries, dict)
            aliases = category_entries[current_canonical]
            assert isinstance(aliases, list)
            alias = stripped[2:].strip().strip("\"'")
            if alias:
                aliases.append(alias)
            continue
        raise ValueError(f"unsupported synonym YAML at line {line_number}")

    if not saw_root:
        raise ValueError("synonym YAML must contain a 'synonyms:' mapping")
    return document


def _synonym_entries(category: str, synonyms: SynonymTable) -> dict[str, tuple[str, ...]]:
    synonym_category = _SYNONYM_CATEGORY.get(category, category)
    return synonyms.get(synonym_category, {})


def _terms_in_text(text: str, category: str, synonyms: SynonymTable) -> set[str]:
    terms = set(_BASE_TERMS[category])
    entries = _synonym_entries(category, synonyms)
    terms.update(alias for aliases in entries.values() for alias in aliases)
    normalized_text = _normalize(text)
    found: set[str] = set()

    for term in terms:
        if _contains(normalized_text, term):
            canonical = next(
                (
                    key
                    for key, aliases in entries.items()
                    if _normalize(term) == key or any(_normalize(term) == _normalize(alias) for alias in aliases)
                ),
                _normalize(term),
            )
            found.add(canonical)
    return found


def _evidence_terms(values: Iterable[str], category: str, synonyms: SynonymTable) -> set[str]:
    entries = _synonym_entries(category, synonyms)
    result: set[str] = set()
    for value in values:
        result.update(_terms_in_text(value, category, synonyms))
        normalized_value = _normalize(value)
        for canonical, aliases in entries.items():
            if any(_contains(value, alias) for alias in aliases):
                result.add(canonical)
        if normalized_value:
            result.add(normalized_value)
    return result


def _fields_for_category(category: str, use_extra_fields: bool) -> tuple[str, ...]:
    fields = _CATEGORY_FIELDS[category]
    if use_extra_fields:
        fields += _EXTRA_CATEGORY_FIELDS.get(category, ())
    return fields


def _nonempty_evidence(evidence: ArticleEvidence, fields: tuple[str, ...]) -> tuple[list[str], tuple[str, ...]]:
    values: list[str] = []
    present_fields: list[str] = []
    for field in fields:
        value = getattr(evidence, field)
        if value:
            values.append(value)
            present_fields.append(field)
    return values, tuple(present_fields)


def _is_negated(text: str, category: str, synonyms: SynonymTable) -> bool:
    normalized = f" {_normalize(text)} "
    terms = set(_BASE_TERMS[category])
    entries = _synonym_entries(category, synonyms)
    terms.update(alias for aliases in entries.values() for alias in aliases)
    for term in terms:
        phrase = _normalize(term)
        if not phrase:
            continue
        match = re.search(rf"\b(?:not|never|without|isn t|is not|no)\s+(?:an?\s+)?{re.escape(phrase)}\b", normalized)
        if match:
            return True
    return False


def _category_status(
    claim_text: str,
    evidence: ArticleEvidence,
    category: str,
    synonyms: SynonymTable,
    use_extra_fields: bool,
) -> tuple[Verdict | None, tuple[str, ...], str]:
    candidates = _terms_in_text(claim_text, category, synonyms)
    fields = _fields_for_category(category, use_extra_fields)
    evidence_values, present_fields = _nonempty_evidence(evidence, fields)

    if not candidates:
        # Preserve support for an exact catalogue phrase outside the small cue vocabularies.
        matching_phrases = [value for value in evidence_values if _contains(claim_text, value)]
        if matching_phrases:
            return "supported", present_fields, f"catalogue phrase matched in {', '.join(present_fields)}"
        return None, (), ""
    if not evidence_values:
        return "not_checkable", fields, f"{category} evidence is missing"
    if _is_negated(claim_text, category, synonyms):
        return "unsupported", present_fields, f"negated {category} claim conflicts with positive catalogue evidence"

    known_in_evidence = _evidence_terms(evidence_values, category, synonyms)
    if category != "detail" and evidence.detail_desc:
        # A cue the article's own description states (“straight cut at the top” on a dress) restates
        # catalogue text; it does not contradict the structured field (fix after the v1.0 calibration run).
        known_in_evidence |= _terms_in_text(evidence.detail_desc, category, synonyms)
    contradicted = sorted(term for term in candidates if term not in known_in_evidence)
    if contradicted:
        return "unsupported", present_fields, f"{category} value not supported by {', '.join(present_fields)}"
    return "supported", present_fields, f"{category} value matched catalogue evidence"


class RuleBasedVerifier(ClaimVerifier):
    """Verify attribute phrases, with optional use of four extra catalogue fields."""

    def __init__(
        self,
        *,
        synonyms_path: str | Path = DEFAULT_SYNONYMS_PATH,
        use_extra_fields: bool = False,
    ) -> None:
        self.synonyms = load_synonyms(synonyms_path)
        self.use_extra_fields = use_extra_fields

    def verify(self, claim: Claim, evidence: ArticleEvidence) -> ClaimVerdict:
        text = claim.text.strip()
        if not text:
            return ClaimVerdict(
                claim.explanation_id, claim.claim_id, claim.text, "not_checkable", (), "empty claim"
            )
        if _SUBJECTIVE.search(text):
            return ClaimVerdict(
                claim.explanation_id,
                claim.claim_id,
                claim.text,
                "not_checkable",
                (),
                "subjective or prohibited attribute claim",
            )

        category_results = [
            _category_status(text, evidence, category, self.synonyms, self.use_extra_fields)
            for category in _CATEGORY_FIELDS
        ]
        checked_fields = tuple(
            dict.fromkeys(field for _, fields, _ in category_results for field in fields)
        )
        active_results = [(verdict, reason) for verdict, _, reason in category_results if verdict]

        if not active_results:
            verdict: Verdict = "not_checkable"
            reason = "no catalogue-verifiable attribute cue found"
        elif any(result == "unsupported" for result, _ in active_results):
            verdict = "unsupported"
            reason = next(reason for result, reason in active_results if result == "unsupported")
        elif any(result == "not_checkable" for result, _ in active_results):
            verdict = "not_checkable"
            reason = next(reason for result, reason in active_results if result == "not_checkable")
        else:
            verdict = "supported"
            reason = "; ".join(reason for _, reason in active_results)

        return ClaimVerdict(
            explanation_id=claim.explanation_id,
            claim_id=claim.claim_id,
            text=claim.text,
            verdict=verdict,
            checked_fields=checked_fields,
            reason=reason,
        )


def verify_and_filter(
    claims: Iterable[Claim],
    evidence: ArticleEvidence,
    *,
    verifier: ClaimVerifier | None = None,
    drop_not_checkable: bool = False,
) -> tuple[list[Claim], list[ClaimVerdict]]:
    """Filter claims while preserving every verdict.

    Unsupported claims are always dropped. Not-checkable claims stay by default;
    callers may opt into dropping them with ``drop_not_checkable=True``.
    """
    active_verifier = verifier or RuleBasedVerifier()
    kept: list[Claim] = []
    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        result = active_verifier.verify(claim, evidence)
        verdicts.append(result)
        if result.verdict != "unsupported" and not (
            drop_not_checkable and result.verdict == "not_checkable"
        ):
            kept.append(claim)
    return kept, verdicts
