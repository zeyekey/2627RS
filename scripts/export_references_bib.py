"""Write submission/v1.1/references.bib from the reference list of the report, in the same order.

The report's list is the only source: every entry repeats its fields and adds nothing. "et al." becomes
"and others". Keys are ref01..ref33, the numbers used in the text.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from report_v10_text import REFERENCES  # noqa: E402


def split_authors(text: str) -> str:
    text = re.sub(r"\s+et al\.?$", ", others", text.strip().rstrip(","))
    return " and ".join(p for p in re.split(r",\s*and\s+|,\s+|\s+and\s+", text) if p)


def entry(number: int, text: str) -> str:
    authors, rest = text.split(", “", 1)
    title, tail = rest.split("”", 1)
    fields = {"author": split_authors(authors), "title": "{" + title.rstrip(",") + "}"}
    tail = tail.strip()
    if m := re.search(r"doi: (\S+?)\.?$", tail):
        fields["doi"] = m.group(1)
    if m := re.search(r"Available: (\S+)$", tail):
        fields["url"] = m.group(1)
    if m := re.search(r"arXiv:([\d.]+\d)", tail):
        fields["eprint"], fields["archiveprefix"] = m.group(1), "arXiv"
    body = re.split(r",? doi: |\. \[Online\]", tail)[0].rstrip(".")
    if years := re.findall(r"\b(20[0-2]\d)\b", body.replace(fields.get("eprint", "-"), "")):
        fields["year"] = years[-1]
    if m := re.search(r"pp\. ([\d–]+)", body):
        fields["pages"] = m.group(1).replace("–", "--")
    if m := re.search(r"vol\. (\d+)", body):
        fields["volume"] = m.group(1)
    if m := re.search(r"(?<!Art\. )no\. (\d+)", body):
        fields["number"] = m.group(1)
    venue = re.split(r", (?:vol\.|no\.|pp\.|Art\.|LNCS|20\d\d|software)", body)[0].strip(" ,")
    if tail.startswith("in "):
        kind, fields["booktitle"] = "inproceedings", venue[3:]
    elif "eprint" in fields:
        kind = "misc"
    elif "volume" in fields:
        kind, fields["journal"] = "article", venue
    else:
        kind, fields["howpublished"] = "misc", re.sub(r",? 20\d\d$", "", body)
    if "preprint" in tail:
        fields["note"] = "preprint"
    if m := re.search(r"Art\. no\. (\d+)", body):
        fields["note"] = f"Art. no. {m.group(1)}"
    lines = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items())
    return f"@{kind}{{ref{number:02d},\n{lines}\n}}\n".replace("&", r"\&")


def main() -> None:
    out = ROOT / "submission" / "v1.1" / "references.bib"
    out.write_text("\n".join(entry(i, t) for i, t in enumerate(REFERENCES, 1)), encoding="utf-8", newline="\n")
    print(f"written: {out} ({len(REFERENCES)} entries)")


if __name__ == "__main__":
    main()
