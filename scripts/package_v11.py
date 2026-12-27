"""Assemble the v1.1 submission folder and zip in the course layout.

    python scripts/package_v11.py            # needs the final PDF and the presentation
    python scripts/package_v11.py --draft    # lists what is missing and packs the rest

Collects the files in the temporary folder ``package_v11`` and writes ``submission/I2RS_2627F_TermProject_b_v1.1.zip`` (not
committed). No raw data, image, street photo or customer id is packed: files are chosen one by one, and the
result is searched for H&M customer hashes and picture files before the zip is written.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission" / "v1.1"
NAME = "I2RS_2627F_TermProject_b"
OUT = Path(tempfile.gettempdir()) / "package_v11"
SUPP = OUT / "supplementary_material_v1.1"
ZIP = ROOT / "submission" / f"{NAME}_v1.1.zip"
R, O = ROOT / "reports", ROOT / "outputs"
CACHE = O / "rq2_v11" / "cache"
CUSTOMER_ID = re.compile(rb"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")

# folder name -> (files to copy, note). The date is the one written in the run record.
RUNS = {
    "2612061356-rq1-gt": ([R / f"rq1_{x}_gt.json" for x in ("runlog", "results", "analysis")] + [R / "rq1_diagnostics.json"],
        "RQ1 with ground-truth boxes: CLIP and FashionCLIP on the DeepFashion test split. The diagnostics file covers all three crop conditions."),
    "2612141320-rq1-det": ([R / f"rq1_{x}_det.json" for x in ("runlog", "results", "analysis")]
                           + [R / "detector_queries_summary.json", ROOT / "configs" / "rq1_detector.json"],
        "RQ1 with the consumer photo cropped by Grounding DINO; detector settings fixed before the run."),
    "2612141322-rq1-det-both": ([R / f"rq1_{x}_det_both.json" for x in ("runlog", "results", "analysis")]
                                + [R / "detector_gallery_summary.json", ROOT / "configs" / "rq1_detector.json"],
        "RQ1 with both sides cropped by the detector."),
    "2612181946-rq2-v1.0-tuning": ([O / "rq2_validation" / n for n in (
        "baseline_results.json", "als_trials.json", "bpr_trials.json", "vbpr_trials.json", "runs/baselines.json")]
                                   + [ROOT / "configs" / "vbpr_grid.json"],
        "v1.0 tuning (20 trials per model) and five seeds on the full window. The VBPR rows are superseded: its image term "
        "was switched off by an optimiser fault (see cards/decision_log.md)."),
    "2612202136-rq2-v1.0-ablation": ([O / "rq2_ablation" / n for n in ("significance.json", "vbpr_visual_diagnostic.json")]
                                     + sorted((O / "rq2_ablation" / "per_user").glob("*.json")),
        "v1.0 ablations and tests. Kept as the record of v1.0; the VBPR rows are superseded by the two v1.1 runs."),
    "2612211418-rq3-llm": ([R / "rq3_llm.json", R / "rq3_audit.json", ROOT / "configs" / "rq3_prompt.txt",
                            O / "rq3" / "val_llm" / "audit_filled.csv", O / "rq3" / "val_llm" / "claims.csv",
                            O / "rq3" / "val_llm" / "rq3_run.json"]
                           + [O / "rq3" / "claude_gen" / n for n in ("claude_explanations.tsv", "items.tsv")],
        "RQ3 on 200 articles bought in the validation week. Texts and proposed labels come from Claude. The notes "
        "column of audit_filled.csv says 'pending author review' on every row: that mark dates from the proposal, "
        "the authors reviewed the labels afterwards."),
    "2612211400-rq3-calibration": (sorted(R.glob("rq3_calibration*.json")),
        "Verifier calibration on template texts (seeds 42 and 43), before and after the description-cue fix."),
}
for window, words in (("84d", "the last 84 days of train"), ("full", "the full train window")):
    folder = O / ("rq2_v11_84d" if window == "84d" else "rq2_v11")
    RUNS[f"2612271613-rq2-v11-{window}"] = (
        [folder / "significance.json", folder / "users.npz", ROOT / "configs" / "vbpr_v11_grid.json"]
        + sorted(folder.glob("vbpr_trials*.json")) + sorted(folder.glob("*run*.log"))
        + sorted((folder / "per_user").glob("*.json")) + [f for f in sorted((folder / "per_user").glob("*.npz"))
                                                         if "_top20" not in f.name],
        f"v1.1 RQ2 run: models fitted on {words}, repaired VBPR (20 trials, then five seeds with and without the image "
        "term), scored on all purchases and on articles new to the customer. Values per customer are in a fixed order "
        "without ids; users.npz marks customers without train purchases and those with a new article.")

HISTORY = {"v0.1": "I2RS_2627_TermProject_b.zip", "v0.2": "I2RS_2627_TermProject_b_v0.2.zip",
           "v0.3": "I2RS_2627F_TermProject_b_v0.3.zip", "v1.0": "I2RS_2627F_TermProject_b_v1.0.zip"}
missing: list[str] = []


def copy(source: Path, target: Path) -> None:
    if not source.is_file():
        missing.append(str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def code() -> None:
    """Every tracked or new source file, as in the repository."""
    names = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "src", "scripts", "configs", "tests", "ui",
                            "docs", "notebooks", "requirements*.txt", "pytest.ini", "pyproject.toml", "run_demo_ui.bat"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    for name in filter(None, names):
        if (ROOT / name).is_file():
            copy(ROOT / name, SUPP / "code" / name)
    copy(ROOT / "submission" / "v1.1" / "supplement" / "code_README.md", SUPP / "code" / "README.md")
    copy(O / "test_output.txt", SUPP / "code" / "tests" / "test_output.txt")
    # Inputs that the scripts read from earlier runs
    copy(O / "rq2_validation" / "baseline_results.json", SUPP / "code" / "outputs" / "rq2_validation" / "baseline_results.json")
    for name in ("claude_explanations.tsv", "items.tsv"):
        copy(O / "rq3" / "claude_gen" / name, SUPP / "code" / "outputs" / "rq3" / "claude_gen" / name)


RUNS["2612272058-rq2-v11-comparison"] = ([R / "rq2_v11.json", R / "rq2_purchase_shares.json"],
    "The RQ2 numbers of the v1.1 report: both fit windows, the model, ablation and window comparisons, and one Holm "
    "correction over all 176 tests. Written by scripts/rq2_report_v11.py from the two runs above. The significance.json "
    "of each run is an earlier, separate family of tests for that window (MAP@12 and Recall@20). "
    "rq2_purchase_shares.json holds the share of repeat purchases quoted in Section V-A.")


def runs() -> None:
    for name, (files, note) in RUNS.items():
        for f in files:
            copy(f, SUPP / "runs" / name / ("per_user/" + f.name if f.parent.name == "per_user" else f.name))
        (SUPP / "runs" / name).mkdir(parents=True, exist_ok=True)
        (SUPP / "runs" / name / "note.md").write_text(f"# {name}\n\n{note}\n", encoding="utf-8")


def history(folders: list[Path]) -> None:
    for version, name in HISTORY.items():
        found = next((d / name for d in folders if (d / name).is_file()), None)
        if found is None:
            missing.append(f"history {version}: {name}")
            continue
        with zipfile.ZipFile(found) as z:
            z.extractall(SUPP / "history" / version)


def check() -> list[str]:
    """Files that must not be handed in: pictures of the data sets, archives of data, customer ids."""
    bad = []
    customers: set[str] = set()  # without the frame cache, every 64-digit value is reported
    for name in ("train", "validation"):
        ids = CACHE / f"{name}_customers.txt"
        if ids.is_file():
            customers |= set(ids.read_text(encoding="utf-8").split("\n"))
    for path in SUPP.rglob("*"):
        if not path.is_file():
            continue
        name = path.relative_to(SUPP).as_posix()
        if re.search(r"(^|/)(0\d{9}|\d{8}_\d{6}[^/]*)\.(jpe?g|png|webp)$", name) or path.name == "demo_users.json":
            bad.append(name)
        elif path.suffix in {".json", ".csv", ".tsv", ".txt", ".md", ".log", ".jsonl"}:
            found = {h.decode() for h in CUSTOMER_ID.findall(path.read_bytes())}
            if found & customers if customers else found:
                bad.append(name + " (customer id)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--history", type=Path, nargs="+", default=[ROOT / "submission", Path.home() / "Downloads"])
    args = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    for ending in (".pdf", "_ai-log.md", "_revision-log.md"):
        copy(SUB / f"{NAME}_v1.1{ending}", OUT / f"{NAME}_v1.1{ending}")
    talk = sorted(SUB.glob(f"{NAME}_presentation.*"))
    for f in talk or [SUB / f"{NAME}_presentation.pptx"]:
        copy(f, OUT / f.name)
    copy(SUB / f"{NAME}_v1.1.docx", SUPP / "paper_source" / f"{NAME}_v1.1.docx")
    copy(SUB / "references.bib", SUPP / "paper_source" / "references.bib")
    for f in sorted((SUB / "figures").glob("*")) or [SUB / "figures" / "(figures)"]:
        copy(f, SUPP / "paper_source" / "figures" / f.name)
    code()
    runs()
    history(args.history)
    for f in ("dataset_card.md", "metric_card.md", "decision_log.md"):
        copy(ROOT / "cards" / f, SUPP / "cards" / f)
    extra = SUB / "supplement"
    copy(extra / "README.md", SUPP / "README.md")
    copy(extra / "data_README.md", SUPP / "data" / "README.md")
    copy(ROOT / "scripts" / "get_data.py", SUPP / "data" / "get_data.py")
    copy(extra / "demo_README.md", SUPP / "demo" / "README.md")
    copy(ROOT / "configs" / "demo_scenarios.json", SUPP / "demo" / "demo_scenarios.json")
    for f in sorted((extra / "demo_scenarios").glob("*")):
        copy(f, SUPP / "demo" / "example_output" / f.name)
    for f in sorted((extra / "AI").glob("*.md")):
        copy(f, SUPP / "AI" / f.name)
    bad = check()
    if bad:
        raise SystemExit("not packed, remove first: " + ", ".join(bad))
    for item in missing:
        print("missing:", item)
    if missing and not args.draft:
        raise SystemExit("incomplete; use --draft to pack anyway")
    target = O / (ZIP.stem + "_draft.zip") if args.draft else ZIP
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(OUT).as_posix())
    print(f"written: {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
