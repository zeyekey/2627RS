"""Assemble the v1.0 submission folder and zip (course naming pattern).

    python scripts/package_v10.py

Copies the RQ2 tuning and ablation outputs, the significance file, the RQ1
result files and the scripts that produced the report numbers into
``submission/v1.0/supplementary_material_v1.0/`` and writes
``submission/I2RS_2627F_TermProject_b_v1.0.zip``. No raw data, images or
customer identifiers are copied (per-user arrays are aligned with
``users.json``, which holds only the cold-user mask and window statistics).
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "v1.0"
SUPP = SUB / "supplementary_material_v1.0"
ZIP = ROOT / "submission" / "I2RS_2627F_TermProject_b_v1.0.zip"

TOP = [
    "I2RS_2627F_TermProject_b_v1.0.docx",
    "I2RS_2627F_TermProject_b_v1.0.pdf",
    "I2RS_2627F_TermProject_b_v1.0_revision-log.md",
    "I2RS_2627F_TermProject_b_v1.0_ai-log.md",
]

COPY = {
    "rq2_ablation": [ROOT / "outputs" / "rq2_ablation" / "significance.json",
                     ROOT / "outputs" / "rq2_ablation" / "users.json",
                     ROOT / "outputs" / "rq2_ablation" / "vbpr_visual_diagnostic.json"],
    "rq2_ablation/per_user": sorted((ROOT / "outputs" / "rq2_ablation" / "per_user").glob("*.json"))
    + sorted((ROOT / "outputs" / "rq2_ablation" / "per_user").glob("*.npz")),
    "rq2_validation": [ROOT / "outputs" / "rq2_validation" / "baseline_results.json"],
    "rq1_results": sorted((ROOT / "reports").glob("rq1_*.json"))
    + sorted((ROOT / "reports").glob("detector_*_summary.json")),
    "rq3_results": sorted((ROOT / "reports").glob("rq3_*.json"))
    + [ROOT / "outputs" / "rq3" / "val_llm" / "audit_filled.csv",
       ROOT / "outputs" / "rq3" / "claude_gen" / "claude_explanations.tsv",
       ROOT / "outputs" / "rq3" / "claude_gen" / "items.tsv"],
    "figures_svg": sorted((SUB / "assets").glob("*.svg")),
    "configs": [ROOT / "configs" / "split_config.json", ROOT / "configs" / "rq3_prompt.txt", ROOT / "configs" / "vbpr_grid.json",
                ROOT / "configs" / "rq1_detector.json"],
    "code": [ROOT / "scripts" / n for n in (
        "run_rq2_ablation.py", "rq_significance.py", "build_report_v10.py", "report_v10_text.py",
        "report_v10_results.py", "report_docx.py", "report_svg.py", "run_rq3.py", "rq3_export_summary.py",
        "rq3_score_audit.py", "vbpr_visual_diagnostic.py", "docx_to_pdf.ps1", "package_v10.py")]
    + [ROOT / "src" / "models" / "vbpr.py", ROOT / "src" / "explain" / "verifier.py"],
}


def main() -> None:
    if SUPP.exists():
        shutil.rmtree(SUPP)
    for sub, files in COPY.items():
        target = SUPP / sub
        target.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.exists():
                shutil.copy2(f, target / f.name)
            else:
                print(f"missing, skipped: {f.relative_to(ROOT)}")
    readme = ROOT / "submission" / "v1.0" / "README_supplementary.md"
    if readme.exists():
        shutil.copy2(readme, SUPP / "README.md")
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in TOP:
            path = SUB / name
            if path.exists():
                zf.write(path, name)
            else:
                print(f"missing, skipped: {name}")
        for path in sorted(SUPP.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(SUB).as_posix())
    print(f"written: {ZIP} ({ZIP.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
