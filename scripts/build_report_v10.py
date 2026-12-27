"""Build the v1.0 report (Word) from the run outputs.

Every RQ2 number is read from ``outputs/rq2_ablation`` (per-user files and
``significance.json``) or ``outputs/rq2_validation/baseline_results.json``;
every RQ1 number from ``reports/rq1_*.json``. Only the dataset statistics
carried over unchanged from v0.3 are fixed text (``report_v10_text.py``).

    python scripts/build_report_v10.py --out submission/v1.0/I2RS_2627F_TermProject_b_v1.0.docx
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

import report_v10_text as T  # noqa: E402
from report_docx import (  # noqa: E402
    WD_ALIGN_PARAGRAPH,
    Mm,
    Pt,
    add_runs,
    bullet,
    caption_table,
    equation,
    figure_one_column_span,
    heading1,
    heading2,
    new_document,
    para,
    run_in,
    save,
    start_one_column,
    start_two_columns,
    table,
)

ABL = _ROOT / "outputs" / "rq2_ablation"
VAL = _ROOT / "outputs" / "rq2_validation"
REP = _ROOT / "reports"
FIG1 = _ROOT / "submission" / "v1.0" / "assets" / "fig1_architecture.png"
RQ3_AUDIT = (_ROOT / "outputs" / "rq3" / "val_llm" / "audit_filled.csv",
             _ROOT / "submission" / "v1.0" / "supplementary_material_v1.0" / "rq3_results" / "audit_filled.csv")
PENDING = "pending author review"  # marker in the notes column of an audit row no author has checked

NAMES = {
    "popularity": "Popularity",
    "repurchase": "Repurchase+Pop",
    "als": "ALS",
    "bpr": "BPR",
    "vbpr": "VBPR (FashionCLIP)",
}


def load(sig_path: Path) -> dict:
    sig = json.loads(sig_path.read_text(encoding="utf-8"))
    base = json.loads((VAL / "baseline_results.json").read_text(encoding="utf-8"))
    rq1 = {c: json.loads((REP / f"rq1_analysis_{c}.json").read_text(encoding="utf-8"))
           for c in ("gt", "det", "det_both")}
    diag = json.loads((REP / "rq1_diagnostics.json").read_text(encoding="utf-8"))
    users = json.loads((ABL / "users.json").read_text(encoding="utf-8"))
    detq = json.loads((REP / "detector_queries_summary.json").read_text(encoding="utf-8"))
    detg = json.loads((REP / "detector_gallery_summary.json").read_text(encoding="utf-8"))
    return {"sig": sig, "base": base, "rq1": rq1, "diag": diag, "users": users, "detq": detq, "detg": detg}


def load_rq3() -> tuple[dict | None, bool]:
    """RQ3 counts and shares, and whether any audit label still waits for an author's review."""
    names = {"v1": "rq3_calibration", "v2": "rq3_calibration_heldout", "llm": "rq3_llm", "audit": "rq3_audit"}
    paths = {k: REP / f"{n}.json" for k, n in names.items()}
    sheet = next((p for p in RQ3_AUDIT if p.exists()), None)
    if sheet is None or not all(p.exists() for p in paths.values()):
        return None, True
    raw = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
    out = {}
    for k in ("v1", "v2", "llm"):
        c, judged = raw[k]["counts"], raw[k]["verifier_judged"]
        out[k] = {"items": c["items"], "claims": c["claims"], "sup": c["verdicts"]["supported"],
                  "uns": c["verdicts"]["unsupported"], "nc": c["verdicts"]["not_checkable"],
                  "before": judged["without_verification"]["including_not_checkable"],
                  "after": judged["with_verification"]["including_not_checkable"],
                  "type_errors": raw[k]["unsupported_reasons"].get(
                      "product_type value not supported by product_type_name", 0)}
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != raw["audit"]["n_audited_claims"]:
        raise ValueError(f"{sheet.name} and rq3_audit.json disagree; re-run scripts/rq3_score_audit.py")
    kept_true = [r for r in rows if r["human_label"] == "supported"]
    out["audit"] = {"items": raw["audit"]["n_audited_explanations"], "claims": len(rows), "sup": len(kept_true),
                    "dropped": sum(r["verifier_verdict"] == "unsupported" for r in kept_true),
                    "dropped_share": raw["audit"]["human_labelled"]["human_supported_claims_wrongly_dropped"][
                        "including_not_checkable"]}
    return out, any(PENDING in r["notes"] for r in rows)


def pfmt(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p < 0.001:
        return "<.001"
    return f"{p:.3f}".lstrip("0") if p < 1 else "1"


class Report:
    def __init__(self, data: dict, draft: bool, scenario: dict | None = None,
                 scenario_caption: str | None = None, scenario_at: str = "discussion") -> None:
        self.d = data
        self.draft = draft
        self.scenario = scenario
        self.scenario_caption = scenario_caption
        self.scenario_at = scenario_at
        rq2 = data["sig"].get("rq2", {})
        self.S = rq2.get("summary", {})
        self.T = rq2.get("tests", [])
        self.holm_n = rq2.get("holm_family_size", 0)
        self.ident = rq2.get("list_identity_vbpr_vs_no_visual", {})
        diag_path = ABL / "vbpr_visual_diagnostic.json"
        self.vdiag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else None
        self.R1 = data["sig"]["rq1"]["tests"]
        self.rq3, self.audit_pending = load_rq3()
        self.users = data["users"]
        self.n_users = int(self.users["n_users"])
        self.n_cold = int(sum(self.users["cold_user_mask"]))

    # ----------------------------------------------------------- accessors
    def has(self, variant: str) -> bool:
        return variant in self.S

    def need(self, variant: str) -> None:
        if not self.has(variant) and not self.draft:
            raise KeyError(f"missing RQ2 variant {variant!r}; run the ablation first")

    def m(self, variant: str, metric: str = "MAP@10", stat: str = "mean") -> float:
        self.need(variant)
        if not self.has(variant) or metric not in self.S[variant]:
            if self.draft:
                return float("nan")
            raise KeyError((variant, metric))
        return float(self.S[variant][metric][stat])

    def test(self, a: str, b: str, metric: str) -> dict:
        for t in self.T:
            if t["a"] == a and t["b"] == b and t["metric"] == metric:
                return t
        if self.draft:
            nan = float("nan")
            return {"diff": nan, "ci95": [nan, nan], "relative_change": nan, "cohens_dz": nan,
                    "p_holm": nan, "p_seed_ttest": None, "significant_0.05": False, "mean_a": nan, "mean_b": nan}
        raise KeyError((a, b, metric))

    def trials(self, model: str) -> tuple[float, float]:
        vals = [t["metrics"]["map@12"] for t in self.d["base"]["models"][model]["trials"]]
        return min(vals), max(vals)

    def r1(self, crop: str, k: int) -> dict:
        data = self.d["rq1"][crop]
        return {"C": data["recall_at_k"]["clip"][str(k)], "F": data["recall_at_k"]["fashionclip"][str(k)],
                "ciC": data["bootstrap_over_queries"]["clip"][str(k)],
                "ciF": data["bootstrap_over_queries"]["fashionclip"][str(k)],
                "ciD": data["bootstrap_over_queries"]["fashionclip_minus_clip"][str(k)]}

    def mcn(self, crop: str, k: int) -> dict:
        for t in self.R1:
            if t["crop"] == crop and t["k"] == k:
                return t
        raise KeyError((crop, k))

    # ---------------------------------------------------------- formatting
    @staticmethod
    def num(v: float, nd: int = 3, scale: float = 100.0) -> str:
        if v is None or math.isnan(v):
            return "—"
        return f"{scale * v:.{nd}f}"

    def ms(self, variant: str, metric: str, nd: int = 3, scale: float = 100.0) -> str:
        mean, std = self.m(variant, metric), self.m(variant, metric, "std")
        if math.isnan(mean):
            return "—"
        return f"{scale * mean:.{nd}f} ± {scale * std:.{nd}f}"

    def delta(self, t: dict, nd: int = 3, scale: float = 100.0) -> str:
        if math.isnan(t["diff"]):
            return "—"
        lo, hi = t["ci95"]
        return f"{scale * t['diff']:+.{nd}f} [{scale * lo:+.{nd}f}, {scale * hi:+.{nd}f}]"

    @staticmethod
    def dz(t: dict) -> str:
        return "—" if math.isnan(t["cohens_dz"]) else f"{t['cohens_dz']:+.2f}"

    @staticmethod
    def rel(t: dict) -> str:
        r = t["relative_change"]
        return "—" if r is None or math.isnan(r) else f"{100 * r:+.0f}%"

    # --------------------------------------------------------------- front
    def front(self, doc) -> None:
        t = doc.add_paragraph()
        t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        t.paragraph_format.line_spacing = Pt(26)
        t.paragraph_format.space_after = Pt(10)
        add_runs(t, T.TITLE, size=24)
        tbl = doc.add_table(rows=1, cols=3)
        for i, (name, mail) in enumerate(T.AUTHORS):
            cell = tbl.cell(0, i)
            cell.width = Mm(60)
            lines = [(name, 11, False), ("Dept. of Computer Engineering", 10, True),
                     ("Eskişehir Osmangazi University", 10, True), ("Eskişehir, Türkiye", 10, False), (mail, 10, False)]
            for j, (text, size, ital) in enumerate(lines):
                p = cell.paragraphs[0] if j == 0 else cell.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = Pt(12)
                p.paragraph_format.first_line_indent = Pt(0)
                add_runs(p, text, size=size, italic=ital)
        doc.add_paragraph().paragraph_format.line_spacing = Pt(8)
        start_two_columns(doc)
        p = para(doc, "", indent=True, size=9, line=10.5)
        add_runs(p, "*Abstract*—", size=9, bold=True)
        add_runs(p, self.abstract(), size=9, bold=True)
        p = para(doc, "", indent=True, size=9, line=10.5, space_after=2)
        add_runs(p, "*Index Terms*—", size=9, bold=True)
        add_runs(p, T.INDEX_TERMS, size=9, bold=True)

    def abstract(self) -> str:
        g10, d10 = self.r1("gt", 10), self.r1("det", 10)
        return T.abstract(self, g10, d10)

    # ------------------------------------------------------------ sections
    def section_intro(self, doc) -> None:
        heading1(doc, "I", "Introduction")
        for text in T.INTRO:
            para(doc, text)
        for text in T.RQS:
            bullet(doc, text)
        para(doc, T.ROADMAP)

    def section_related(self, doc) -> None:
        heading1(doc, "II", "Related Work")
        for title, text in T.RELATED:
            run_in(doc, title, text)

    def section_method(self, doc) -> None:
        heading1(doc, "III", "Data and Methodology")
        heading2(doc, "A", "Problem Formulation")
        para(doc, T.PROBLEM)
        heading2(doc, "B", "Datasets")
        for text in T.DATASETS:
            para(doc, text)
        heading2(doc, "C", "Exploratory Data Analysis")
        para(doc, T.EDA)
        caption_table(doc, "I", "Key H&M exploratory statistics informing design choices")
        table(doc, T.EDA_ROWS, [58, 30.9], note=T.EDA_NOTE)
        heading2(doc, "D", "Preprocessing, Split, and Evaluation Protocol")
        for title, text in T.PROTOCOL:
            run_in(doc, title, text)
        for i, eq in enumerate(T.EQUATIONS_RANK, start=1):
            equation(doc, eq, i)
        para(doc, T.PROTOCOL_AFTER, indent=False)
        run_in(doc, "Missing-data assumption (item 11)", T.MISSING_DATA)
        run_in(doc, "Uncertainty and significance (items 7, 10)", T.uncertainty(self))
        heading2(doc, "E", "System Architecture and Proposed Model")
        para(doc, T.ARCH_INTRO)
        figure_one_column_span(doc, FIG1, 150, T.FIG1_CAPTION)
        for title, text in T.ARCH:
            run_in(doc, title, text)
        equation(doc, T.VBPR_EQ, 4)
        para(doc, T.VBPR_AFTER, indent=False)
        equation(doc, T.BPR_OBJ, 5)
        para(doc, T.BPR_AFTER, indent=False)
        cascade = T.CASCADE
        if self.scenario is not None:
            model = str(self.scenario.get("model", "")).upper()
            cascade = cascade.replace("and shows 12;", "and shows 12 (Table X: one street photo re-ranked by "
                                      f"{model} for one shopper per profile template, chosen from fit-window "
                                      "purchases; not an evaluated result);", 1)
        run_in(doc, "Cascade and switching hybrid (demonstration only)", cascade)
        run_in(doc, "Explanation and verification (C, RQ3)", T.EXPLAIN)
        heading2(doc, "F", "Baselines and Fair Tuning (Protocol Items 2, 6)")
        para(doc, T.BASELINES)
        caption_table(doc, "II", "Search space, number of combinations, and selected configuration")
        table(doc, T.SEARCH_ROWS, [12, 52, 7, 17.9], align=["l", "l", "c", "c"], size=7,
              note=T.SEARCH_NOTE)
        heading2(doc, "G", "Reproducibility (Protocol Items 8, 13)")
        para(doc, T.repro(self))

    def section_results(self, doc) -> None:
        heading1(doc, "IV", "Experimental Setup and Results")
        heading2(doc, "A", "Experimental Setup")
        para(doc, T.SETUP_INTRO)
        caption_table(doc, "III", "Experimental setup (H&M validation week; DeepFashion test split)")
        table(doc, T.setup_rows(self), [15, 73.9], align=["l", "l"], size=7)
        heading2(doc, "B", "Metrics")
        para(doc, T.metrics_text(self))
        equation(doc, T.GINI_EQ, 6)
        equation(doc, T.NOV_EQ, 7)
        para(doc, T.METRICS_AFTER, indent=False)
        start_one_column(doc)
        caption_table(doc, "IV", f"RQ2 results, validation week, N = {self.n_users:,} users, full ranking "
                                 "(×10^{−2}, mean ± std over 5 seeds)")
        rows = [["Model", "MAP@10", "MAP@20", "Recall@10", "Recall@20"]]
        for v in ("popularity", "repurchase", "als", "bpr", "vbpr"):
            rows.append([NAMES[v]] + [self.ms(v, k) for k in ("MAP@10", "MAP@20", "Recall@10", "Recall@20")])
        table(doc, rows, [34, 28, 28, 28, 28], size=7)
        caption_table(doc, "V", "Cold start and beyond-accuracy (mean ± std over 5 seeds)")
        rows = [["Model", "MAP@10 warm", "MAP@10 cold user", "R@10 cold item", "Cov@10 %", "Cov@20 %",
                 "Gini@20", "Nov@20"]]
        for v in ("popularity", "repurchase", "als", "bpr", "vbpr"):
            rows.append([
                NAMES[v],
                self.ms(v, "MAP@10 warm users"),
                self.ms(v, "MAP@10 cold users"),
                self.ms(v, "recall@10_cold"),
                self.ms(v, "coverage@10", nd=2),
                self.ms(v, "coverage@20", nd=2),
                self.ms(v, "gini@20", nd=4, scale=1.0),
                self.ms(v, "novelty@20", nd=2, scale=1.0),
            ])
        table(doc, rows, [27, 22, 22, 22, 20, 20, 25, 20], size=7, note=T.table5_note(self))
        start_two_columns(doc)
        heading2(doc, "C", "Results")
        para(doc, T.results_intro(self))
        for text in T.rq2_results(self):
            bullet(doc, text)
        para(doc, T.RQ1_SETUP)
        caption_table(doc, "VI", "RQ1: Recall@K [95% bootstrap interval] and exact McNemar test "
                                 "(Holm over 6 tests); K = 1, 5, 50 in the supplementary material")
        rows = [["Crops", "K", "CLIP", "FashionCLIP", "Only F / only C", "OR", "p_{Holm}"]]
        for crop, label in (("gt", "gt"), ("det", "det"), ("det_both", "det-both")):
            for k in (10, 20):
                r = self.r1(crop, k)
                t = self.mcn(label, k)
                rows.append([
                    label if k == 10 else "",
                    str(k),
                    f"{r['C']:.3f} [{r['ciC'][0]:.3f}, {r['ciC'][1]:.3f}]".replace("0.", "."),
                    f"{r['F']:.3f} [{r['ciF'][0]:.3f}, {r['ciF'][1]:.3f}]".replace("0.", "."),
                    f"{t['only_fashionclip']:,} / {t['only_clip']:,}",
                    f"{t['odds_ratio']:.1f}",
                    pfmt(t["p_holm"]),
                ])
        table(doc, rows, [10, 4, 18.5, 18.5, 18, 7, 11.9], size=6.5)
        caption_table(doc, "VII", "RQ1 Recall@10 by detector outcome, same queries in each row "
                                  "(C = CLIP, F = FashionCLIP)")
        table(doc, T.table7_rows(self), [27, 10.9, 8.5, 8.5, 8.5, 8.5, 8.5, 8.5],
              size=6.5, note=T.TABLE7_NOTE)
        for text in T.rq1_results(self):
            bullet(doc, text)
        run_in(doc, "RQ3", T.rq3_results(self))
        heading2(doc, "D", "Ablation (Protocol Item 8)")
        para(doc, T.ablation_intro(self))
        caption_table(doc, "VIII", "RQ2 ablation, one component removed at a time (×10^{−2}; Δ vs. the full "
                                   "model, 95% bootstrap CI; Holm over all RQ2 tests)")
        table(doc, T.ablation_rows(self), [25.5, 11.5, 8.5, 24.5, 8, 10.9], size=6.5, note=T.ABLATION_NOTE)
        para(doc, T.ablation_text(self))
        heading2(doc, "E", "Significance Tests and Effect Sizes (Protocol Item 10)")
        para(doc, T.significance_intro(self))
        caption_table(doc, "IX", "RQ2 model comparisons (×10^{−2}; difference a − b with 95% bootstrap CI, "
                                 "relative change, Cohen's d_{z}, Holm-adjusted p)")
        table(doc, T.significance_rows(self), [14.5, 23, 6.7, 6.5, 7.7, 22.8, 7.7], size=6,
              note=T.SIGNIFICANCE_NOTE)
        para(doc, T.significance_text(self))
        if self.scenario is not None and self.scenario_at == "results":
            self.section_example(doc)

    def section_example(self, doc) -> None:
        """Optional Table X: one example output of the demonstration cascade.

        Input: the JSON that ``scripts/demo_scenarios.py table`` writes (product type and colour per
        rank, no customer or article id). Without ``--scenario-table`` the report has no Table X.
        """
        s = self.scenario
        if s.get("schema") != "demo_scenarios_table/v1":
            raise ValueError("--scenario-table must be a demo_scenarios_table/v1 file")
        model = NAMES.get(str(s.get("model")), str(s.get("model")))
        caption_table(doc, "X", self.scenario_caption or "Example output of the demonstration cascade")
        headers = ["#"] + list(s["headers"][1:])
        if headers[1].startswith("Visual only = "):  # the new shopper sees the visual order (III-E)
            headers[1] = "Visual only"
        short = {"Leggings/Tights": "Leggings"}   # H&M type name shortened so that no cell wraps
        def cell(text: str) -> str:
            for long, brief in short.items():
                text = text.replace(long + ",", brief + ",")
            return text
        rows = [headers] + [[str(r["rank"])] + [cell(c) for c in r["cells"]] for r in s["rows"]]
        used = [f"{brief} = {long}" for long, brief in short.items()
                if any(long + "," in c for r in s["rows"] for c in r["cells"])]
        n = len(headers) - 1
        widths = [4.0] + [round((88.9 - 4.0) / n, 2)] * n
        widths[-1] = round(88.9 - sum(widths[:-1]), 2)
        profiles = s.get("profiles_brief", s.get("profiles", []))
        marker = [s["marker"]] if any(c.endswith("*") for r in s["rows"] for c in r["cells"]) else []
        note = "; ".join([*marker, *used, *profiles])
        table(doc, rows, widths, size=6, note=note + ".")
        for row in doc.tables[-1].rows[:-1]:          # keep Table X in one column
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True

    def section_discussion(self, doc) -> None:
        heading1(doc, "V", "Discussion")
        heading2(doc, "A", "Interpretation")
        for text in T.interpretation(self):
            para(doc, text)
        heading2(doc, "B", "Did the Preliminary Reading Hold?")
        para(doc, T.preliminary_vs_final(self))
        heading2(doc, "C", "Beyond Accuracy and the Missing-Data Assumption")
        for text in T.beyond_and_mnar(self):
            para(doc, text)
        heading2(doc, "D", "Limitations and Threats to Validity")
        for title, text in T.limitations(self):
            run_in(doc, title, text)
        if self.scenario is not None and self.scenario_at == "discussion":
            self.section_example(doc)

    def section_conclusion(self, doc) -> None:
        heading1(doc, "VI", "Conclusion")
        for text in T.conclusion(self):
            para(doc, text)

    def statements(self, doc) -> None:
        heading1(doc, "", "CRediT Author Contribution Statement")
        para(doc, T.CREDIT, indent=True)
        heading1(doc, "", "AI Usage Statement")
        para(doc, T.ai_statement(self), indent=True)
        heading1(doc, "", "References")
        for i, ref in enumerate(T.REFERENCES, start=1):
            p = para(doc, f"[{i}]\t{ref}", indent=False, size=8, line=9.2, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.left_indent = Pt(16)
            p.paragraph_format.first_line_indent = Pt(-16)
            p.paragraph_format.tab_stops.add_tab_stop(Pt(16))

    def build(self, out: Path) -> None:
        doc = new_document()
        self.front(doc)
        self.section_intro(doc)
        self.section_related(doc)
        self.section_method(doc)
        self.section_results(doc)
        self.section_discussion(doc)
        self.section_conclusion(doc)
        self.statements(doc)
        save(doc, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="submission/v1.0/I2RS_2627F_TermProject_b_v1.0.docx")
    ap.add_argument("--significance", default=str(ABL / "significance.json"))
    ap.add_argument("--draft", action="store_true", help="allow missing RQ2 variants (shown as —)")
    ap.add_argument("--scenario-table", help="optional Table X: JSON from scripts/demo_scenarios.py table")
    ap.add_argument("--scenario-caption", help="caption for Table X (default names the personal-score model)")
    ap.add_argument("--scenario-at", choices=["results", "discussion"], default="discussion",
                    help="where Table X goes: end of Section V (default) or end of Section IV")
    args = ap.parse_args()
    scenario = json.loads(Path(args.scenario_table).read_text(encoding="utf-8")) if args.scenario_table else None
    report = Report(load(Path(args.significance)), draft=args.draft, scenario=scenario,
                    scenario_caption=args.scenario_caption, scenario_at=args.scenario_at)
    report.build(Path(args.out))
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
