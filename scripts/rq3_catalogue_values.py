"""Export aggregate RQ3 catalogue values and optionally build a synonym starter."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

VALUE_COLUMNS = (
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "department_name",
)
SYNONYM_CATEGORIES = {
    "product_type_name": "product_type",
    "colour_group_name": "colour",
    "graphical_appearance_name": "pattern",
    "department_name": "department",
}
_CONDITIONAL_EQUIVALENTS = {
    "colour_group_name": (("gray", "grey"),),
    "product_type_name": (
        ("tee", "t-shirt"),
        ("pants", "trousers"),
        ("jumper", "sweater"),
        ("sweatshirt", "hoodie"),
    ),
}


def _clean_value(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE).strip()


def count_values(frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Return deterministic value/count rows for the four requested columns."""
    missing = [column for column in VALUE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"articles table is missing required columns: {', '.join(missing)}")

    output: dict[str, list[dict[str, Any]]] = {}
    for column in VALUE_COLUMNS:
        cleaned = frame[column].map(_clean_value).dropna()
        counts = cleaned.value_counts(dropna=True)
        rows = [{"value": str(value), "count": int(count)} for value, count in counts.items()]
        output[column] = sorted(
            rows,
            key=lambda row: (-row["count"], row["value"].casefold(), row["value"]),
        )
    return output


def build_synonyms(
    value_counts: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, list[str]]]:
    """Build exact-value aliases and merge only equivalences present in the catalogue."""
    result: dict[str, dict[str, list[str]]] = {}
    for column in VALUE_COLUMNS:
        category = SYNONYM_CATEGORIES[column]
        rows = value_counts[column]
        values = [str(row["value"]) for row in rows]
        values_by_normalized: dict[str, list[str]] = {}
        for value in values:
            values_by_normalized.setdefault(_normalize(value), []).append(value)

        entries: dict[str, list[str]] = {}
        consumed: set[str] = set()
        for pair in _CONDITIONAL_EQUIVALENTS.get(column, ()):
            normalized_pair = tuple(_normalize(term) for term in pair)
            if all(term in values_by_normalized for term in normalized_pair):
                variants = sorted(
                    {
                        value
                        for normalized in normalized_pair
                        for value in values_by_normalized[normalized]
                    },
                    key=lambda value: (value.casefold(), value),
                )
                canonical_values = values_by_normalized[normalized_pair[0]]
                canonical = sorted(canonical_values, key=lambda value: (value.casefold(), value))[0]
                entries[canonical] = variants
                consumed.update(normalized_pair)

        for value in sorted(values, key=lambda item: (item.casefold(), item)):
            normalized = _normalize(value)
            if normalized not in consumed:
                entries.setdefault(value, [value])
        result[category] = entries
    return result


def _write_synonyms(path: Path, synonyms: dict[str, dict[str, list[str]]]) -> None:
    lines = [
        "# STARTER TABLE, generated; to be reviewed by the team.",
        "# Catalogue values are exact article attribute values; aliases are merged only when both exist.",
        "synonyms:",
    ]
    for category, entries in synonyms.items():
        if not entries:
            lines.append(f"  {category}: {{}}")
            continue
        lines.append(f"  {category}:")
        for canonical, aliases in entries.items():
            canonical_yaml = json.dumps(canonical, ensure_ascii=False)
            aliases_yaml = json.dumps(aliases, ensure_ascii=False)
            lines.append(f"    {canonical_yaml}: {aliases_yaml}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_catalogue_values(
    articles_csv: str | Path,
    output_dir: str | Path,
    *,
    synonyms_out: str | Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Write aggregate value counts, optionally generating a reviewable YAML table."""
    path = Path(articles_csv)
    if not path.is_file():
        raise FileNotFoundError(f"articles.csv not found: {path}")
    frame = pd.read_csv(path, usecols=list(VALUE_COLUMNS), encoding="utf-8")
    counts = count_values(frame)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for column, rows in counts.items():
        pd.DataFrame(rows, columns=["value", "count"]).to_csv(
            destination / f"catalogue_values_{column}.csv",
            index=False,
            encoding="utf-8",
        )

    if synonyms_out is not None:
        _write_synonyms(Path(synonyms_out), build_synonyms(counts))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", default="data/articles.csv", help="path to H&M articles.csv")
    parser.add_argument("--out", default="outputs/rq3", help="local output directory (gitignored)")
    parser.add_argument(
        "--write-synonyms",
        action="store_true",
        help="also generate configs/rq3_synonyms.yaml from catalogue values for team review",
    )
    args = parser.parse_args()
    synonyms_out = _ROOT / "configs" / "rq3_synonyms.yaml" if args.write_synonyms else None
    counts = export_catalogue_values(args.articles, args.out, synonyms_out=synonyms_out)
    for column, rows in counts.items():
        print(f"{column}: {len(rows)} distinct non-empty values")
    print(f"value-count CSVs written under {Path(args.out)}")
    if synonyms_out is not None:
        print(f"reviewable synonym starter written to {synonyms_out}")


if __name__ == "__main__":
    main()
