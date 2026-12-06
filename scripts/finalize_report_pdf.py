"""Rebuild the upload PDF from the marked draft without decision tags."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
MARKED = ROOT / "outputs/I2RS_2627F_TermProject_b_v0.2_draft_marked.pdf"
OUT = ROOT / "submission/I2RS_2627_TermProject_b/report/I2RS_2627F_TermProject_b_v0.2.pdf"


def wipe(page: pymupdf.Page, needle: str) -> int:
    hits = page.search_for(needle)
    for rect in hits:
        page.add_redact_annot(rect, fill=(1, 1, 1))
    return len(hits)


def replace(page: pymupdf.Page, needle: str, text: str, fontsize: float = 7.0) -> int:
    hits = page.search_for(needle)
    if not hits and "\n" in needle:
        hits = page.search_for(" ".join(needle.split()))
    for rect in hits:
        page.add_redact_annot(
            rect,
            text=text,
            fontsize=fontsize,
            fill=(1, 1, 1),
            text_color=(0, 0, 0),
            align=pymupdf.TEXT_ALIGN_LEFT,
        )
    return len(hits)


def main() -> None:
    if not MARKED.exists():
        raise SystemExit(f"missing marked draft: {MARKED}")

    doc = pymupdf.open(MARKED)

    # 1) Strip decision tags only.
    for page in doc:
        for i in range(1, 13):
            wipe(page, f"[P{i}]")

    # 2) Drop citation-check placeholders.
    for page in doc:
        for needle in (
            "[TEAM: okundu mu?]",
            "[TEAM:\nokundu mu?]",
            "[TEAM: okundu\nmu?]",
        ):
            wipe(page, needle)

    # 3) Replace substantive TEAM notes with short final wording.
    replacements: list[tuple[str, str, float]] = [
        (
            "[TEAM: Add 1–2 sentences interpreting what these EDA patterns imply\n"
            "for expected visual gains on cold vs. warm items in RQ2.]",
            "Cold and long-tail purchases are poorly covered by ID-only models, so a visual term is expected to help mainly on the cold slice.",
            7.0,
        ),
        (
            "[TEAM: finalize prompts and multi-garment\nrule]",
            "dress/jacket-type prompts; multi-box crops are searched and merged by max score",
            6.5,
        ),
        (
            "[TEAM: finalize prompts and multi-garment rule]",
            "dress/jacket-type prompts; multi-box crops are searched and merged by max score",
            6.5,
        ),
        (
            "[TEAM: confirm exact visual term and primary baseline]",
            "ALS/BPR are the ID-only references; the visual term follows (4)",
            7.0,
        ),
        (
            "[TEAM: 20-trial budget; specify kc, kv, λ, lr]",
            "kc,kv in {32,64}; lambda in {0.01,0.1}; lr in {0.01,0.05}; 20 trials, seed 42",
            6.5,
        ),
        (
            "[TEAM: specify LLM and prompt]",
            "model and prompt fixed before RQ3 runs and logged",
            7.0,
        ),
        (
            "[TEAM: specify verifier type and manual audit sample size]",
            "attribute match first; audit at least 50 explanations",
            6.5,
        ),
        (
            "[TEAM: Verify v0.2 CRediT roles and finalize Workstream B/C\nowners.]",
            "A: Zeynep Kurt (RQ2). B: Zeynep Alara Tas (RQ1). C: Pariya Jahanbakhsh (RQ3).",
            7.0,
        ),
    ]
    for page in doc:
        for needle, text, fs in replacements:
            n = replace(page, needle, text, fontsize=fs)
            if n == 0:
                replace(page, " ".join(needle.split()), text, fontsize=fs)

    for page in doc:
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)

    # 4) Catch any leftover bracket tags.
    for page in doc:
        text = page.get_text()
        for tag in sorted(set(re.findall(r"\[P\d+\]", text))):
            wipe(page, tag)
        for tag in sorted(set(re.findall(r"\[TEAM:[^\]]*\]", text, flags=re.S))):
            wipe(page, tag)
    for page in doc:
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)

    # 5) Final page: alternatives + tool declaration only (CRediT already on p.6).
    page = doc.new_page(width=doc[0].rect.width, height=doc[0].rect.height)
    rect = pymupdf.Rect(54, 54, page.rect.width - 54, page.rect.height - 54)
    body = (
        "H. Alternatives considered and not used\n\n"
        "We keep k = 1 (no k-core) so that cold-start mass remains visible for RQ2. "
        "Metrics are computed over the full catalogue rather than sampled negatives, "
        "following Krichene and Rendle and the H&M MAP@12 definition. Exact Street2Shop "
        "is not used as an RQ1 gallery because the official image host is unavailable; it "
        "remains related work only. Complementary outfit suggestion is out of scope. "
        "Encoders are frozen and no new collaborative backbone is trained, so components "
        "can be compared under equal tuning budgets. The cascade and mixed presentation "
        "layer is shown in a demonstration only: no public dataset links street photographs "
        "to H&M customers. Approximate FAISS indexes are unnecessary at about 105,000 "
        "vectors; IndexFlatIP keeps search exact. Articles without images are omitted from "
        "the visual index instead of receiving fabricated embeddings.\n\n"
        "Declaration on assistance tools\n\n"
        "Drafting and programming tools were used under author supervision. Methodological "
        "choices, citations, and claims were checked by the authors, who remain responsible "
        "for the submitted text. Session notes appear in the supplementary material."
    )
    page.insert_textbox(rect, body, fontsize=9.5, fontname="times-roman", align=pymupdf.TEXT_ALIGN_JUSTIFY)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT, garbage=4, deflate=True)
    doc.close()

    doc2 = pymupdf.open(OUT)
    left_p = []
    left_team = []
    for i, page in enumerate(doc2):
        left_p.extend((i + 1, m) for m in re.findall(r"\[P\d+\]", page.get_text()))
        left_team.extend((i + 1, m) for m in re.findall(r"\[TEAM", page.get_text()))
    print("pages", doc2.page_count)
    print("left_P", left_p)
    print("left_TEAM_bracket", left_team)
    # sanity: VBPR row should mention kc or trials
    p6 = doc2[5].get_text()
    print("vbpr_ok", "kc,kv" in p6 or "32,64" in p6)
    print("credit_streams", "Workstream" in p6 or "RQ2" in p6 and "RQ1" in p6)
    doc2.close()


if __name__ == "__main__":
    main()
