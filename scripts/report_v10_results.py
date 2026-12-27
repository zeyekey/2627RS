"""Run-dependent text of the v1.0 report (Sections IV-VI and the abstract).

Every function takes the ``Report`` object of ``build_report_v10.py``; numbers
come from ``significance.json``, ``baseline_results.json``, the per-user
ablation files and ``reports/rq1_*.json`` through its accessors. Sentences
whose direction depends on a result are chosen from the result, never typed.
"""

from __future__ import annotations

import math

import report_v11_rq2 as V

LEARNED = ("als", "bpr", "vbpr")
LABEL = {"popularity": "Popularity", "repurchase": "Repurchase", "als": "ALS", "bpr": "BPR", "vbpr": "VBPR",
         "vbpr_no_visual": "VBPR without the visual term", "vbpr_no_repeat": "VBPR without repeated items",
         "vbpr_no_fallback": "VBPR without the cold-user fallback", "vbpr_84d": "VBPR (84 days)",
         "als_84d": "ALS (84 days)", "bpr_84d": "BPR (84 days)"}


def _x(v: float, nd: int = 3) -> str:
    return "—" if v is None or math.isnan(v) else f"{100 * v:.{nd}f}"


def _r(v: float) -> str:
    """Recall share without the leading zero (.262), the style of Tables VI-VII."""
    return "—" if v is None or math.isnan(v) else f"{v:.3f}".replace("0.", ".", 1)


def _f(v: float, nd: int = 4) -> str:
    return "—" if v is None or math.isnan(v) else f"{v:.{nd}f}"


def _p(p: float) -> str:
    if p is None or math.isnan(p):
        return "p = —"
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".")


def _sig(t: dict) -> bool:
    return bool(t.get("significant_0.05")) and not math.isnan(t["diff"])


def _ratio(a: float, b: float) -> str:
    return "—" if b == 0 or math.isnan(a) or math.isnan(b) else f"{a / b:.1f}"


def _pct(v: float, nd: int = 0) -> str:
    return "—" if v is None or math.isnan(v) else f"{100 * abs(v):.{nd}f}%"


# --------------------------------------------------------------------- abstract
def abstract(r, g10: dict, d10: dict) -> str:
    ors = [t["odds_ratio"] for t in r.R1]
    return (
        "Shoppers often see a garment in a photograph and cannot find it, or anything like it, in a shop "
        "they use. We build a reproducible photo-to-shop recommender on public data that detects the garments in a photo, "
        "retrieves catalogue products with a vision–language encoder, and re-ranks them with the shopper's "
        "purchase history and item images. No public dataset links street photographs to retail customers, "
        "so each step is evaluated on its own public data under a leakage-free protocol: consumer-to-shop "
        "retrieval on DeepFashion (47,434 test queries) and personalization on the H&M validation week "
        f"({r.n_users:,} users, full ranking over 105,542 articles, five seeds), with one-at-a-time "
        "ablations, Holm-corrected tests, and effect sizes. FashionCLIP retrieves the exact item more often "
        f"than CLIP (Recall@10 {_r(g10['F'])} vs. {_r(g10['C'])} with ground-truth boxes, {_r(d10['F'])} vs. "
        f"{_r(d10['C'])} with detector crops; McNemar odds ratios {min(ors):.1f}–{max(ors):.1f}, "
        f"p < .001). {V.abstract(r.q)} "
        f"{abstract_rq3(r)}"
    )


def abstract_rq3(r) -> str:
    if r.rq3 is None:
        return "The explanation verifier (RQ3) is implemented but not yet evaluated."
    q = r.rq3["llm"]
    text = (f"For {q['items']} LLM-written item explanations (RQ3), a rule-based verifier finds "
            f"{_pct(q['sup'] / q['claims'])} of the claims supported by the catalogue and "
            f"{_pct(q['uns'] / q['claims'])} unsupported")
    if r.audit_pending:
        return text + "; human validation of these verdicts is pending."
    a = r.rq3["audit"]
    return text + f"; the audit supports {a['sup']} of {a['claims']} claims."


# --------------------------------------------------------------------- setup
SETUP_INTRO = "Table III lists the setup of both experiments."


def _seconds(r, model: str) -> str:
    def one(window: str) -> str:
        v = r.q.windows.get(window, {}).get("models", {}).get(model, {}).get("seconds")
        return "—" if v is None else f"{v['mean'] / 60:.0f} min" if v["mean"] >= 90 else f"{v['mean']:.0f} s"
    return f"{one('84d')} / {one('full')}"


def setup_rows(r) -> list[list[str]]:
    u = r.users
    return [
        ["Item", "Setting"],
        ["RQ2 fit window",
         f"84 days: 2020-06-17..09-08 ({u['window_rows']:,} rows, {u['window_users']:,} users); full: "
         f"2018-09-20..2020-09-08 ({u['train_rows']:,} rows)."],
        ["VBPR input",
         "Frozen FashionCLIP vectors of 105,100 catalogue images (whole image, 224 px, L2-normalized; "
         "computed once on a Kaggle T4 GPU); 442 items without images get v_{i} = 0."],
        ["Software, hardware (item 8)",
         "Python 3.15.0, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, implicit 0.7.3 (CPU), PyTorch 2.14.1 "
         "(CUDA 12.6); Windows 11, Intel i7-12700H, 16 GB RAM, RTX 3050 Laptop GPU (4 GB). Fit and score "
         f"per seed (84 days / full): VBPR {_seconds(r, 'vbpr')}, ALS {_seconds(r, 'als')}, BPR {_seconds(r, 'bpr')}."],
        ["RQ1 detector",
         "Grounding DINO [15] (tiny); 12-word garment prompt; box threshold 0.35 (authors' demo); NMS at "
         "IoU 0.5; ≤ 3 boxes; whole image if no box; pair score = max cosine over (query crop, shop crop)."],
        ["RQ1 conditions",
         "gt: ground-truth boxes; det: detector boxes on queries, gallery as in gt; det-both: detector "
         "boxes on both sides. Exact search (FAISS `IndexFlatIP` for gt, NumPy otherwise)."],
        ["RQ1 environment",
         "RTX 4050 Laptop GPU (6 GB), half precision; Python 3.13.14, PyTorch 2.14.1, Transformers 5.26.0, "
         "FAISS 1.16.1; 1,000 paired bootstrap resamples of queries (seed 42)."],
    ]


def metrics_text(r) -> str:
    warm = r.n_users - r.n_cold
    return (
        f"MAP@K and Recall@K follow (1)–(3) at K = 10 and 20, averaged over N = {r.n_users:,} users (warm "
        f"slice {warm:,}, cold-user slice {r.n_cold:,}); the cold-item slice keeps, for the 8,418 users who "
        "bought an item with no train purchase, only those items as truth. Beyond-accuracy measures (item 9) "
        "use the same lists: coverage@K is the share of the 105,542 articles in at least one list; exposure "
        "Gini@K uses the top-K counts c of all n articles, zero-exposure ones included (sorted ascending; "
        "1 = all exposure on one article); novelty@K is the mean self-information under smoothed train "
        "purchase counts:"
    )


GINI_EQ = "Gini@K = Σ_{j=1}^{n} (2j − n − 1) c_{(j)} / (n Σ_{j} c_{(j)}),"
NOV_EQ = "Nov@K = (1 / (|U_{eval}| K)) Σ_{u} Σ_{i∈L̂(u,K)} −log_{2} p_{i},"
METRICS_AFTER = (
    "with p_{i} = (c_{i} + 1) / (Σ_{j} c_{j} + n), the smoothed share of train purchases, and "
    "n = 105,542. Values are the mean ± sample std over seeds 42–46 (deterministic models: std = 0)."
)


# --------------------------------------------------------------------- results
def results_intro(r) -> str:
    return "RQ2. All models share the users, split, candidate set, and seeds (Tables IV–V)."


RQ1_SETUP = (
    "RQ1. Each crop condition was scored once on the test split; nothing in it is random. Two gt runs gave "
    "bit-identical first-hit ranks, and a rebuild on a second machine left Recall@K unchanged at four decimals."
)

TABLE7_NOTE = (
    "IoU: best detector box of the query vs. its ground-truth box; lower block: shop images of the query's "
    "item; 95% bootstrap half-widths ≤ 0.010."
)


def table7_rows(r) -> list[list[str]]:
    diag = r.d["diag"]
    rows = [["Query group", "n", "gt C", "gt F", "det C", "det F", "d-b C", "d-b F"]]
    blocks = (
        ("closest_box_iou", (("IoU ≥ 0.7", "IoU >= 0.7"), ("0.5 ≤ IoU < 0.7", "0.5 <= IoU < 0.7"),
                             ("IoU < 0.5", "IoU < 0.5"), ("No query box", "no box (whole image)"))),
        ("gallery_box_status_of_query_item", (("All shop images boxed", "all shop images boxed"),
                                              ("Not all boxed", "at least one shop image not boxed"))),
    )
    for key, groups in blocks:
        for label, name in groups:
            row = [label, f"{diag[key]['gt'][name]['n_queries']:,}"]
            for crop in ("gt", "det", "det_both"):
                g = diag[key][crop][name]
                row += [g["clip"]["recall_at_10_3dp"].lstrip("0"), g["fashionclip"]["recall_at_10_3dp"].lstrip("0")]
            rows.append(row)
    return rows


def rq1_results(r) -> list[str]:
    q = {c: r.d["rq1"][c]["query_agreement"]["10"] for c in ("gt",)}
    ors = [t["odds_ratio"] for t in r.R1]
    dq = r.d.get("detq", {})
    dg = r.d.get("detg", {})
    miss = r.d["diag"]["gt_misses_top1_category"]
    ba = r.d["rq1"]["gt"]["beyond_accuracy"]
    hubs = r.d["diag"]["gt_hubs_top1pct_n10"]
    out = [
        "FashionCLIP has the higher Recall@K at every K in all three conditions; no interval of the "
        "difference contains zero, and all six McNemar tests stay significant after Holm correction "
        f"(discordant odds ratio {min(ors):.1f}–{max(ors):.1f}; Table VI). With gt crops at K = 10, both "
        f"retrieve the item for {q['gt']['both']:,} queries and neither for {q['gt']['neither']:,}.",
    ]
    if dq and dg:
        out.append(
            f"The detector boxed {100 * dq['share_with_box']:.1f}% of the {dq['n_images']:,} query and "
            f"{100 * dg['share_with_box']:.1f}% of the {dg['n_images']:,} shop images (the rest are used "
            f"whole); the median IoU of the best box with the ground-truth box is "
            f"{dq['best_box_iou_with_gt']['median']:.2f} (queries) and {dg['best_box_iou_with_gt']['median']:.2f} "
            f"(shop), and some box reaches IoU ≥ 0.5 in {100 * dq['any_box_iou_with_gt_ge_0.5']:.1f}% and "
            f"{100 * dg['any_box_iou_with_gt_ge_0.5']:.1f}% (Table VII)."
        )
    out.append(
        f"Among queries missed at K = 10 with gt crops ({miss['clip']['n_misses_at_10']:,} CLIP, "
        f"{miss['fashionclip']['n_misses_at_10']:,} FashionCLIP), the top-1 shop image shares the "
        f"sub-category in {100 * miss['clip']['top1_same_sub_category']:.1f}% / "
        f"{100 * miss['fashionclip']['top1_same_sub_category']:.1f}% and the top category in "
        f"{100 * miss['clip']['top1_same_top_category']:.1f}% / {100 * miss['fashionclip']['top1_same_top_category']:.1f}%."
    )
    c10 = ba["clip"]["item_coverage_at_k"]["10"]
    f10 = ba["fashionclip"]["item_coverage_at_k"]["10"]
    cn = ba["clip"]["shop_image_concentration_at_10"]
    fn = ba["fashionclip"]["shop_image_concentration_at_10"]
    out.append(
        f"Beyond accuracy (gt crops, K = 10): FashionCLIP covers more gallery items ({100 * f10:.1f}% vs. "
        f"{100 * c10:.1f}%) and leaves fewer shop images in no top-10 list ({100 * fn['never_retrieved_share']:.1f}% "
        f"vs. {100 * cn['never_retrieved_share']:.1f}%), but the 1% most-retrieved images hold as many slots "
        f"({100 * fn['top1pct_images_share_of_slots']:.1f}% vs. {100 * cn['top1pct_images_share_of_slots']:.1f}%); "
        f"trousers are over-represented among these hub images "
        f"({100 * hubs['clip']['hub_top_category_share']['TROUSERS']:.1f}% / "
        f"{100 * hubs['fashionclip']['hub_top_category_share']['TROUSERS']:.1f}% vs. "
        f"{100 * hubs['gallery_top_category_share']['TROUSERS']:.1f}% of the gallery)."
    )
    return out


RQ3_STATUS = (
    "The generator, atomic-claim splitter, and rule-based verifier (Section III-E) are implemented and pass "
    "unit tests on synthetic items, but no explanation of an H&M item has yet been generated or audited, so "
    "RQ3 is not answered in this report."
)


def _share(d: dict) -> str:
    """Share in % with its 95% interval (percentile bootstrap over explanations)."""
    return f"{100 * d['value']:.1f}% [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"


def rq3_results(r) -> str:
    """RQ3 paragraph. The provisional wording goes away once no audit row is marked as pending review."""
    if r.rq3 is None:
        return RQ3_STATUS
    v1, v2, q, a = (r.rq3[k] for k in ("v1", "v2", "llm", "audit"))
    text = (
        f"On the template texts, verifier v1 rejects {100 * v1['uns'] / (v1['sup'] + v1['uns']):.1f}% of the "
        f"checkable claims ({v1['type_errors']} of {v1['uns']} because a garment word inside a detail is read as "
        "the product type). Letting a cue match the article's own description (v2) lowers this to "
        f"{100 * v2['uns'] / (v2['sup'] + v2['uns']):.1f}% on a fresh sample (seed 43). Of the {q['claims']} claims "
        f"in the {q['items']} LLM explanations, v2 finds {q['sup']} supported, {q['uns']} unsupported, and "
        f"{q['nc']} not checkable; dropping the unsupported ones raises the supported share from "
        f"{_share(q['before'])} to {_share(q['after'])} (circular: the verifier judges itself). "
        f"In the {a['items']} labelled explanations, "
        + ("all" if a["sup"] == a["claims"] else f"{a['sup']} of") + f" {a['claims']} claims are supported"
    )
    if a["sup"] == a["claims"]:
        text += f", including the {a['dropped']} that v2 drops ({_share(a['dropped_share'])}). "
    else:
        text += f"; v2 drops {a['dropped']} supported claims ({_share(a['dropped_share'])}). "
    if r.audit_pending:
        text += ("These labels are provisional: Claude, which wrote the explanations, also proposed them, and no "
                 "author has reviewed them yet.")
    else:
        text += "Claude, which wrote the explanations, proposed these labels and the authors reviewed them."
    return text


# --------------------------------------------------------------------- discussion
def interpretation(r) -> list[str]:
    rq2 = V.interpretation(r.q)
    # RQ1 interpretation: Alara Tas's own text from the submitted v0.3 report (V-A); at her request two
    # numbers were aligned with the result files (2.4-2.5x, 70.5%). Course rule: interpretation is written
    # by the team, not generated. The RQ2 and RQ3 paragraphs are an exception: Claude drafted them, Zeynep Kurt
    # reviewed and shares them; the AI usage statement and the AI log say so.
    p3 = (
        "RQ1. Fine-tuned on fashion catalogues, FashionCLIP focuses on garment attributes rather than the "
        "scene, so it leads by about 2.4–2.5× with or without a detector box and, when wrong, more often reaches "
        "the right top category (75.7% vs 70.5%). Recall stays low (.262) because of the zero-shot "
        "consumer–studio domain gap and ViT-B/32's loss of fine detail at 224×224: the models capture the "
        "garment type (71–76%) but struggle to tell similar items apart. Of the drop with detector crops "
        "(.262 to .198), 43% comes from poor boxes (IoU < 0.5), only 15% of the queries, and from partly boxed "
        "dresses; the small drop with good boxes (.315 to .276) may reflect framing mismatch and max-pooling. "
        "In det-both, both encoders gain on the 80% of queries whose item is fully boxed; the loss on the other "
        "20% cancels FashionCLIP's gain (.198 to .197) but leaves CLIP a net +.007."
    )
    # Second RQ1 paragraph: Alara Tas's v1.0 interpretation notes; numbers checked against
    # reports/rq1_analysis_*.json and reports/rq1_diagnostics.json.
    p4 = (
        "The lead is not carried by a few items: resampling items instead of queries widens the "
        "gt Recall@10 interval of the difference only from [.152, .160] to [.150, .162]. At K = 10 FashionCLIP finds "
        "85.8% of the queries CLIP finds and 8,105 more (711 only CLIP), yet both miss 72.3% of the queries "
        "with gt crops (79.1% in det-both), so the consumer–studio gap remains the main bottleneck. "
        "FashionCLIP is strongest on CLOTHING (.373) and weakest on TROUSERS (.162); on full-body items CLIP "
        "stays at .075 (FashionCLIP .263), perhaps because of more background and pose. Recall@10 rises with "
        "the shop images per item (.234 with one, .341 with three), but 76.0% of the test items have only one, "
        "which may limit matching another view. A badly placed box hurts more than none: best-box IoU < 0.5 queries fall "
        "from .225 to .046, no-box queries, searched whole, only from .223 to .194."
    )
    out = [*rq2, p3, p4]
    if r.rq3 is not None:
        q = r.rq3["llm"]
        out.append(
            "RQ3. The LLM nearly repeats the five catalogue fields, so it has little room for error. "
            "The weak link appears to be the verifier: it compares words, not meaning, can reject a true "
            f"sentence (\u201cstriped\u201d vs. *Stripe*), and has no rule for {_pct(q['nc'] / q['claims'])} of the claims. "
            "Rejecting text known to be true is the verifier's error, so the measuring tool must be tested first."
        )
    return out


def beyond_and_mnar(r) -> list[str]:
    p1 = (
        V.beyond(r.q) + " "
        # RQ1 hub sentence: Alara Tas's own text from the submitted v0.3 report (V-C), kept verbatim
        "For RQ1, look-alike “average” items, especially trousers, become hubs through each encoder's space "
        "(only 22 of 113 hubs shared), so the same items are shown often while part of the gallery is never "
        "shown (12.6% for CLIP, 6.1% for FashionCLIP). "
        # Alara Tas's v1.0 note (rq1_analysis_gt/det_both.json, top1pct_images_share_of_slots)
        "Cropping both sides lowers this concentration: the top 1% of images hold 17.7% of top-10 slots in "
        "det-both for FashionCLIP (gt 25.1%) and 20.1% for CLIP (24.9%)."
    )
    p2 = (
        "Missing data revisited (item 11). We assumed that an unobserved pair is unknown, not negative, and "
        "drew foils at random. Two points qualify this. First, the observed truth is itself "
        "missing not at random: a recommended item the shopper never saw cannot count as a hit, so offline "
        "MAP favours items the shopper was already exposed to (own past purchases, top sellers) and understates "
        "discovery; "
        + "the view of new articles removes the advantage of own purchases, not that of top sellers. "
        + "Second, uniform foils treat a heavily exposed but unbought item like any other, which ignores the "
        "exposure signal; exposure-aware sampling would test this. "
        "The 442 items without images are only 0.29% of validation rows."
    )
    return [p1, p2]


def limitations(r) -> list[tuple[str, str]]:
    return [
        ("Data", "One retailer and one validation week for RQ2; studio catalogue images on "
         "the item side; DeepFashion consumer photos, not unconstrained street photos, for RQ1. "
         "The RQ1 gallery (11,312 test-split images) is smaller than usual, so scores are not "
         "directly comparable with published ones."),
        ("Protocol", V.limits(r.q)),
        ("Implementation", "VBPR omits the bias terms of [5], draws foils uniformly, and leaves never-sold items "
         "with random factors. RQ1 uses frozen ViT-B/32 "
         "encoders at 224 px and a detector threshold taken "
         "from its authors' demo."),
        ("Where the offline conclusions stop", "Nothing here measures the integrated photo-plus-history "
         "recommender: the cascade re-ranks 100 visual candidates, a task with no public ground truth, so "
         "RQ2's results do not transfer to it. No claim is made about satisfaction or sales"
         + (", or explanation faithfulness (RQ3 not run)." if r.rq3 is None else
            ". RQ3 covers one generator, run once in an assistant session without a fixed seed, "
            + ("and its audit labels still lack human review." if r.audit_pending else
               "and that generator also proposed the audit labels, so the support share may be optimistic."))),
    ]


def rq3_conclusion(r) -> str:
    if r.rq3 is None:
        return "RQ3 is not answered: the verifier exists, but its evaluation has not been run."
    q, a = r.rq3["llm"], r.rq3["audit"]
    text = (f"RQ3: {'provisional until the audit labels are reviewed. ' if r.audit_pending else ''}The verifier finds "
            f"{100 * q['before']['value']:.1f}% of the claims supported, and {100 * q['after']['value']:.1f}% after "
            "dropping those it rejects")
    if a["sup"] == a["claims"]:
        text += ("; the labelled sample suggests that this gain comes from verifier errors, not from better "
                 "explanations")
    return text + "."


def conclusion(r) -> list[str]:
    g10, d10 = r.r1("gt", 10), r.r1("det", 10)
    return [
        f"RQ1: yes. A fashion-specific encoder retrieves the exact product from a consumer photo more often "
        f"than a general one under the same detector and index (Recall@10 {_r(g10['F'])} vs. {_r(g10['C'])} "
        f"with ground-truth boxes, {_r(d10['F'])} vs. {_r(d10['C'])} with detector crops; Holm-corrected "
        "McNemar p < .001), though absolute recall stays low.",
        "RQ2: " + V.conclusion(r.q),
        rq3_conclusion(r),
        "Future work follows from these gaps: repeat RQ3 with independent human annotators and a smaller local "
        "model; tune VBPR with and without images separately on each window; feed repurchase and "
        "recency candidates into a visual re-ranker, as in the winning H&M solution [6]; give unseen items visual factors through a learned image-to-factor "
        "mapping; fine-tune the encoder on consumer–shop pairs; and evaluate the cascade on an untouched "
        "period or in a user study.",
    ]
