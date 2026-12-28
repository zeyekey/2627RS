"""RQ2 text and tables of the v1.1 report.

Numbers come from ``reports/rq2_v11.json`` (``scripts/rq2_report_v11.py``) through ``Rq2``. Tables and
result sentences follow the numbers; the discussion is written for the final ones, and
``tests/test_report_v11_rq2.py`` checks the directions it states. A missing value prints as "—".
"""

from __future__ import annotations

import json
import math
from pathlib import Path

WINDOWS = ("84d", "full")
WINDOW_NAME = {"84d": "84-day window", "full": "full window"}
MODELS = ("popularity", "repurchase", "als", "bpr", "vbpr", "vbpr_no_visual")
LEARNED = ("als", "bpr", "vbpr")
NAMES = {"popularity": "Popularity", "repurchase": "Repurchase+Pop", "als": "ALS", "bpr": "BPR",
         "vbpr": "VBPR (FashionCLIP)", "vbpr_no_visual": "VBPR, no visual term"}
SHORT = {"popularity": "Pop.", "repurchase": "Rep.", "als": "ALS", "bpr": "BPR", "vbpr": "VBPR"}
VIEW_NAME = {"all": "All purchases", "new": "Articles new to the user"}
NAN = float("nan")
DASH = "—"
MINUS = "\u2212"  # does not break across lines, unlike a hyphen


class Rq2:
    def __init__(self, path: Path) -> None:
        self.d = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.windows = self.d.get("windows", {})
        self.tests = {(t["window"], t["view"], t["a"], t["b"], t["metric"]): t for t in self.d.get("tests", [])}
        self.complete = all(w in self.windows for w in WINDOWS)
        self.holm_n = self.d.get("holm_family_size", 0)

    def m(self, window: str, model: str, metric: str = "MAP@10", view: str = "all", stat: str = "mean") -> float:
        row = self.windows.get(window, {}).get("models", {}).get(model, {}).get(view, {}).get(metric)
        return NAN if row is None else float(row[stat])

    def t(self, window: str, a: str, b: str, view: str = "all", metric: str = "MAP@10") -> dict | None:
        return self.tests.get((window, view, a, b, metric))

    def fallback_users(self, window: str) -> str:
        n = self.windows.get(window, {}).get("n_users_with_fallback")
        return DASH if n is None else f"{n:,}"

    def new_users(self) -> str:
        n = self.d.get("n_users_with_new_article")
        return DASH if n is None else f"{n:,}"


def num(v: float, nd: int = 3, scale: float = 100.0) -> str:
    return DASH if v is None or math.isnan(v) else f"{scale * v:.{nd}f}"


def _ms(q: Rq2, window: str, model: str, metric: str, view: str) -> str:
    mean, std = q.m(window, model, metric, view), q.m(window, model, metric, view, "std")
    return DASH if math.isnan(mean) else f"{100 * mean:.3f} ± {100 * std:.3f}"


def _p(t: dict | None) -> str:
    if t is None:
        return DASH
    p = t["p_holm"]
    return "<.001" if p < 0.001 else (f"{p:.3f}".lstrip("0") if p < 1 else "1")


def _delta(t: dict | None) -> str:
    if t is None:
        return DASH
    return f"{100 * t['diff']:+.3f} [{100 * t['ci95'][0]:+.3f}, {100 * t['ci95'][1]:+.3f}]".replace("-", MINUS)


def _dz(t: dict | None) -> str:
    return DASH if t is None else f"{t['cohens_dz']:+.2f}".replace("-", MINUS)


# ------------------------------------------------------------------ method
VIEWS_TEXT = (
    "Scoring is done in two views. *All purchases* is the v1.0 protocol: repeated articles count. *New articles* "
    "answers the aim of the project, recommending products the shopper does not own: the user's earlier train "
    "purchases are removed from the lists and from Y_{{u}}, and the {n} users who bought an article new to them remain."
)


def views_text(q: Rq2) -> str:
    return VIEWS_TEXT.format(n=q.new_users())


def cold_start_text(q: Rq2) -> str:
    return (
        "A cold item or user has zero purchases in train. In the validation week 5,395 of 72,019 active users "
        "(7.49%) are cold, and 8,418 users bought at least one cold item. In RQ2, users without a purchase in a "
        f"model's fit window ({q.fallback_users('84d')} with 84 days, {q.fallback_users('full')} with the full window) "
        "get 7-day popularity from ALS, BPR, and VBPR; in the demonstration, the plain visual order."
    )


FOILS = (
    "BPR and VBPR use unobserved items only as ranking foils: `implicit` draws them in proportion to their "
    "purchases, our VBPR uniformly from the articles sold in the fit window."
)

BPR_AFTER = (
    "where i is a purchased item and j an unobserved item drawn uniformly from the articles sold in the fit window, "
    "in mini-batches of 4,096 positives on a GPU. Each factor row moves by the mean of its contributions in the "
    "batch; E, which every purchase shares, has its own Adam step. Items without images have v_{i} = 0; never-sold items keep "
    "their random initial γ_{i}, so only the visual term can rank them by taste."
)

BASELINES = (
    "Following [30], all models share one interface: Popularity (top-K of the last W days), Repurchase (the user's "
    "distinct past purchases by recency over the full history, padded with W-day popularity), implicit ALS [17] "
    "(c_{u,i} = 1 + αr_{u,i}), BPR [18] (learning rate 0.01, library `implicit` [33]), and VBPR. ALS, BPR, and VBPR "
    "are fitted twice, on the last 84 days (from 2020-06-17) and on the full train window. Both are reported; "
    "we chose this after seeing validation scores of each. "
    "Every search has 20 trials with seed 42, selected by validation MAP@12 on all purchases (Table II), and the "
    "winner is refit with seeds 42–46. Two exceptions: on 84 days BPR keeps the full window's setting, which scored higher "
    "there than the winner of its own 20 trials (v0.3); and a pilot of 11 settings on 84 days, most scored at three "
    "epoch counts, set the VBPR ranges, which gives VBPR more looks at the validation week."
)

def search_note(q: Rq2) -> str:
    text = ("Selected values follow the order of the search space. Each VBPR trial is a setting scored at one of two "
            "epoch counts (84 days: 40, 80; full: 10, 20); k_{v} = 64.")
    lost = {w: 20 - q.windows[w]["vbpr_trials"]["n_trials"] for w in WINDOWS if w in q.windows}
    lost = {w: n for w, n in lost.items() if n > 0}
    if lost:
        text += " Diverged VBPR trials, not scored: " + ", ".join(
            f"{n} of 20 ({WINDOW_NAME[w]})" for w, n in lost.items()) + "."
    return text


def search_rows(q: Rq2) -> list[list[str]]:
    def vbpr(window: str) -> str:
        p = q.windows.get(window, {}).get("models", {}).get("vbpr", {}).get("params")
        if not p:
            return DASH
        return ", ".join(f"{p[k]:g}" for k in ("factors", "regularization", "lr", "projection_lr", "iterations"))
    return [
        ["Model", "Search space", "84 days", "Full"],
        ["Pop. / Rep.", "W ∈ {1–10, 12, 14, 15, 18, 21, 28, 30, 45, 60, 90} days", "W = 14 / 3", "W = 14 / 3"],
        ["ALS", "k_{c} {32, 64, 128}, λ {0.01, 0.1, 1}, iter {10, 15, 20}, α {20, 40}", "128, 1, 10, 40",
         "128, 1, 10, 20"],
        ["BPR", "k_{c} {32, 64, 128}, λ {0.001, 0.01, 0.1}, iter {50, 100, 150}", "128, 0.001, 150", "128, 0.001, 150"],
        ["VBPR", "k_{c} {64, 128}, λ {0.0001–0.01}, lr {0.05–0.5}, lr of E {10^{−5}–10^{−3}}, epochs", vbpr("84d"), vbpr("full")],
    ]


def uncertainty(q: Rq2) -> str:
    return (
        "Every configuration runs with seeds 42–46 and is reported as mean ± sample std (deterministic models give "
        "std = 0). For each RQ2 comparison, per-user AP@K and Recall@K (K = 10, 20) are first averaged over the "
        "seeds; the 95% interval of the mean paired difference comes from 1,000 paired bootstrap resamples of the "
        f"users (seed 42), the p-value from a paired t-test over users, and all {q.holm_n or DASH} RQ2 tests (both windows and "
        "views, four metrics) are Holm-corrected together. Effect sizes are the relative change and Cohen's d_{z} "
        "(mean over standard deviation of the per-user differences). For RQ1, the exact McNemar test on discordant "
        "queries is Holm-corrected over its six tests, with their odds ratio as effect size."
    )


# ------------------------------------------------------------------ tables
def table4_rows(q: Rq2) -> list[list[str]]:
    metrics = ("MAP@10", "MAP@20", "Recall@10", "Recall@20")
    rows = [["Model"] + [f"{m}, {w}" for w in ("84 d", "full") for m in ("MAP@10", "MAP@20", "R@10", "R@20")]]
    for view in ("all", "new"):
        rows.append([f"*{VIEW_NAME[view]}*"] + [""] * 8)
        for model in MODELS:
            rows.append([NAMES[model]] + [_ms(q, w, model, m, view) for w in WINDOWS for m in metrics])
    return rows


TABLE4_NOTE = "Popularity and Repurchase have their own windows (14 and 3 days), so their two blocks are equal."


def table5_rows(q: Rq2) -> list[list[str]]:
    rows = [["Model"] + [f"{h} {w}" for w in ("84d", "full")
                         for h in ("Warm", "C. user", "C. item", "Cov.", "Gini", "Nov.")]]
    for model in MODELS:
        row = [NAMES[model]]
        for w in WINDOWS:
            row += [num(q.m(w, model, "MAP@10 warm users")), num(q.m(w, model, "MAP@10 cold users")),
                    num(q.m(w, model, "Recall@20 cold items")), num(q.m(w, model, "coverage@20"), 1),
                    num(q.m(w, model, "gini@20"), 3, 1.0), num(q.m(w, model, "novelty@20"), 2, 1.0)]
        rows.append(row)
    return rows


TABLE5_NOTE = (
    "All purchases, mean over seeds. Warm and cold (C.) users (N = 66,624 / 5,395): MAP@10 ×10^{−2}; C. item: "
    "Recall@20 ×10^{−2} over the 8,418 users with a cold item; Cov.: coverage@20 in % of 105,542 articles; Gini@20; "
    "Nov.: novelty@20 in bits, purchase counts of the full train window."
)

ABLATIONS = {
    "all": (("(i) − visual term", "vbpr_no_visual"), ("(ii) − history", "popularity"),
            ("(iii) − fallback", "vbpr_no_fallback"), ("(iv) − repeats", "vbpr_no_repeat")),
    "new": (("(i) − visual term", "vbpr_no_visual"), ("(ii) − history", "popularity"),
            ("(iii) − fallback", "vbpr_no_fallback")),
}
COMPARED = (("popularity", "repurchase"), ("als", "repurchase"), ("vbpr", "repurchase"), ("vbpr", "als"),
            ("vbpr", "bpr"))
HEAD = ["84 d: Δ [95% CI]", "d_{z}", "p_{Holm}", "Full: Δ [95% CI]", "d_{z}", "p_{Holm}"]


def _test_row(q: Rq2, label: str, a: str, b: str, view: str) -> list[str]:
    row = [label]
    for w in WINDOWS:
        t = q.t(w, a, b, view)
        row += [_delta(t), _dz(t), _p(t)]
    return row


def ablation_rows(q: Rq2) -> list[list[str]]:
    rows = [["Variant"] + HEAD]
    for view, variants in ABLATIONS.items():
        rows.append([f"*{'All' if view == 'all' else 'New'}*"] + [""] * 6)
        rows += [_test_row(q, label, a, "vbpr", view) for label, a in variants]
    return rows


ABLATION_NOTE = (
    "ΔMAP@10 ×10^{−2}, five seeds. (i) same code with all v_{i} = 0; (ii) tuned popularity ranking; (iii) users without a "
    "purchase in the fit window get no list; (iv) the user's train purchases removed from the lists."
)


def comparison_rows(q: Rq2) -> list[list[str]]:
    rows = [["a − b"] + HEAD]
    for view in ("all", "new"):
        rows.append([f"*{'All' if view == 'all' else 'New'}*"] + [""] * 6)
        rows += [_test_row(q, f"{SHORT[a]} − {SHORT[b]}", a, b, view) for a, b in COMPARED]
    return rows


COMPARISON_NOTE = (
    "ΔMAP@10 ×10^{−2}; per-user values averaged over seeds; method in Section III-D. All metrics are in the "
    "supplementary material."
)


# ------------------------------------------------------------------ results
def pct(t: dict | None, nd: int = 0) -> str:
    return DASH if t is None else f"{100 * t['relative_change']:+.{nd}f}%".replace("-", MINUS)


def sig(t: dict | None) -> bool:
    return t is not None and bool(t["significant_0.05"])


def _verdict(t: dict | None) -> str:
    if t is None:
        return DASH
    return f"{pct(t, 1 if abs(t['relative_change']) < 0.1 else 0)}" + ("" if sig(t) else " (n.s.)")


def best(q: Rq2, window: str, view: str, among=MODELS[:5]) -> str:
    values = {m: q.m(window, m, "MAP@10", view) for m in among}
    values = {m: v for m, v in values.items() if not math.isnan(v)}
    return max(values, key=values.get) if values else ""


def _best_sentence(q: Rq2, view: str) -> str:
    """Best model and best learned model per window; one clause if the same model leads in both."""
    tops = {w: best(q, w, view) for w in WINDOWS}
    learned = {w: best(q, w, view, LEARNED) for w in WINDOWS}
    def value(w: str, model: str) -> str:
        return f"{num(q.m(w, model, view=view))}×10^{{−2}}"
    def share(w: str) -> str:
        return f"{q.m(w, learned[w], view=view) / q.m(w, tops[w], view=view):.0%}"
    a, b = WINDOWS
    if tops[a] == tops[b] and learned[a] == learned[b] != tops[a]:
        return (f"{NAMES[tops[a]]} leads on both windows with MAP@10 {value(a, tops[a])}; the best learned model, "
                f"{SHORT[learned[a]]}, reaches {share(a)} of it with 84 days and {share(b)} with the full window")
    parts = []
    for w in WINDOWS:
        text = f"{NAMES[tops[w]]} leads on the {WINDOW_NAME[w]} with MAP@10 {value(w, tops[w])}"
        if tops[w] != learned[w]:
            text += f"; the best learned model there, {SHORT[learned[w]]}, reaches {share(w)} of it"
        parts.append(text)
    return "; ".join(parts)


def results(q: Rq2) -> list[str]:
    if not q.complete:
        return [f"RQ2 results: {DASH}"]
    out = [f"{VIEW_NAME[view]}: {_best_sentence(q, view)} (Table IV)." for view in ("all", "new")]
    out.append(
        "VBPR against BPR in MAP@10: " + "; ".join(
            f"{_verdict(q.t('84d', 'vbpr', 'bpr', v))} / {_verdict(q.t('full', 'vbpr', 'bpr', v))} on {name}"
            for v, name in (("all", "all purchases"), ("new", "new articles"))) + " (84 days / full, Table IX)."
    )
    others = [q.m(w, m, "Recall@20 cold items") for w in WINDOWS for m in (*MODELS[:4], "vbpr_no_visual")]
    out.append(
        ("Cold items: only VBPR with images hits any. Its Recall@20 is " if max(others) == 0
         else "Cold items: Recall@20 of VBPR is ")
        + " / ".join(num(q.m(w, "vbpr", "Recall@20 cold items")) for w in WINDOWS) + "×10^{−2}, so close to none"
        + " (Table V)."
    )
    return out


def ablation_intro() -> str:
    return (
        "Each component of VBPR is removed once in each window, with the selected hyperparameters (no re-tuning) and the "
        "same users and seeds (Table VIII); the fit window is compared for all three learned models."
    )


def ablation_text(q: Rq2) -> str:
    window = ", ".join(f"{_verdict(q.t('84d - full', m, m))} for {SHORT[m]}" for m in LEARNED)
    return (
        "Without repeated items, MAP@10 over all purchases changes by "
        f"{_verdict(q.t('84d', 'vbpr_no_repeat', 'vbpr'))} / {_verdict(q.t('full', 'vbpr_no_repeat', 'vbpr'))} (84 days / full); without "
        f"the visual term by {_verdict(q.t('84d', 'vbpr_no_visual', 'vbpr'))} / {_verdict(q.t('full', 'vbpr_no_visual', 'vbpr'))}. Fitting on 84 days instead of the full window changes MAP@10 by {window}."
    )


SIGNIFICANCE_INTRO = "Table IX compares the models of RQ2."


def significance_text(q: Rq2) -> str:
    tests = list(q.tests.values())
    if not tests:
        return "Significance results are pending."
    hits = [t for t in tests if t["significant_0.05"]]
    small = sum(abs(t["cohens_dz"]) < 0.2 for t in hits)
    # without the fallback only fixed lists change, so the seed differences are constant and their t-test is empty
    seeds = [t for t in tests if t["p_seed_ttest"] is not None and t["a"] != "vbpr_no_fallback"]
    agree = sum((t["p_seed_ttest"] < 0.05) == bool(t["significant_0.05"]) for t in seeds)
    return (
        f"{len(hits)} of the {len(tests)} RQ2 tests are significant after Holm correction, {'all' if small == len(hits) else small} with "
        "|d_{z}| < 0.2: most users have no hit under any model, so the relative change shows the practical size. "
        f"A t-test over the five seed means agrees in {agree} of {len(seeds)} cases."
    )


# ------------------------------------------------------------------ abstract, discussion, conclusion
def _visual(q: Rq2, window: str, view: str) -> str:
    """Effect of the visual term, as the change that VBPR gains over the same model without it."""
    t = q.t(window, "vbpr_no_visual", "vbpr", view)
    if t is None:
        return DASH
    gain = -t["diff"] / t["mean_a"] if t["mean_a"] else NAN
    return f"{100 * gain:+.{1 if abs(gain) < 0.1 else 0}f}%".replace("-", MINUS) + ("" if sig(t) else " (n.s.)")


def visual_effect(q: Rq2) -> str:
    def pair(view: str) -> str:
        return " / ".join(_visual(q, w, view) for w in WINDOWS)
    return f"{pair('all')} on all purchases and {pair('new')} on new articles (84 days / full window)"


def abstract(q: Rq2) -> str:
    def row(m: str) -> str:
        return f"{SHORT[m]} {num(q.m('84d', m), 4, 1.0)} / {num(q.m('full', m), 4, 1.0)}"
    return (
        f"On H&M, MAP@10 over all purchases is highest for repeating past purchases ({num(q.m('84d', 'repurchase'), 4, 1.0)}); "
        f"models fitted on 84 days / the full window reach {row('als')} and {row('vbpr')}. The FashionCLIP term changes "
        f"VBPR's MAP@10 by {visual_effect(q).replace(' (84 days / full window)', '')}."
    )


def visual_spread(q: Rq2) -> str:
    """Standard deviation of the visual scores over that of the collaborative ones, per window."""
    rows = [q.windows.get(w, {}).get("models", {}).get("vbpr", {}).get("visual_to_collaborative_std") for w in WINDOWS]
    return " / ".join(DASH if r is None else f"{r['mean']:.1f}" for r in rows) + " (84 days / full)"


def version_change(q: Rq2) -> str:
    """V-B: what changed since v1.0, and why."""
    return (
        "v1.0 concluded that the visual term adds no measurable gain. That reading is withdrawn: it came from our "
        "optimiser, not from the images. The shared projection E moved by the batch mean while the factor rows took "
        "full steps, so weight decay shrank it (norm 0.0018) and 99.3% of users got the same top-20 list without it. "
        "With E trained by Adam, foils drawn from sold articles, and a new search, the term is active: its scores "
        f"spread {visual_spread(q)} times as much as the collaborative ones. On the same full window it now raises MAP@10 by "
        f"{_visual(q, 'full', 'all').lstrip('+')}, and on 84 days it lowers it slightly (Section V-A)."
    )


def limits(q: Rq2) -> str:
    return (
        "Settings, the VBPR ranges, and the choice of two fit windows all used the validation week that is "
        "also scored, so every RQ2 number is optimistic, for VBPR most of all. Ablations reuse the full model's hyperparameters, which can favour the full model. "
        "The selected VBPR lies at the edge of its search space "
        "(84 days: most factors and epochs; full: most epochs, smallest λ), so a longer fit may score higher. The "
        "per-user t-test treats users as independent, and Holm over all RQ2 tests is conservative."
    )


# Discussion of RQ2. The wording follows the final numbers; tests/test_report_v11_rq2.py checks the directions it states.


# ALS against Popularity on new articles, 84 days: from outputs/rq2_v11_84d/significance.json (own Holm family of 28
# tests, MAP@12 and Recall@20; not part of reports/rq2_v11.json). MAP@12: +0.221e-2, p = 1.2e-16.
ALS_POP_NEW_RECALL20_P = ".07"

def repeat_share() -> str:
    """Validation purchases that repeat a train purchase (scripts/rq2_purchase_shares.py)."""
    path = Path(__file__).resolve().parents[1] / "reports" / "rq2_purchase_shares.json"
    return f"{100 * json.loads(path.read_text(encoding='utf-8'))['validation_pairs_repeating_a_train_pair']:.0f}%"


def interpretation(q: Rq2) -> list[str]:
    """V-A, RQ2."""
    def two(fn) -> str:
        return " / ".join(fn(w) for w in WINDOWS)
    return [
        "RQ2. All learned models score higher when fitted on the last 84 days than on two years "
        # Alara Taş's v1.0 interpretation note (recency, seasonal turnover), kept in her words.
        f"({pct(q.t('84d - full', 'als', 'als'))} to {pct(q.t('84d - full', 'vbpr', 'vbpr'))} MAP@10), so recency matters more than "
        "history length; this fits the fast seasonal turnover of a fashion catalogue, where two-year-old purchases may add noise. "
        f"Over all purchases, repeating the user's latest articles beats every learned model: only "
        f"{repeat_share()} of the validation purchases are repeats, but easy hits without discovery. VBPR "
        f"loses {two(lambda w: pct(q.t(w, 'vbpr_no_repeat', 'vbpr')).lstrip(MINUS))} of its MAP@10 (84 days / full) without repeats. "
        "For new articles, our aim, this advantage is gone, and ALS on 84 days leads, probably via the "
        f"purchases of similar users ({num(q.m('84d', 'als', view='new'))} against {num(q.m('84d', 'popularity', view='new'))}×10^{{−2}} for "
        f"Popularity; significant at MAP@12, p < .001, not at Recall@20, p = {ALS_POP_NEW_RECALL20_P}, in a separate family); "
        "VBPR is level with Popularity in MAP@10 on 84 days, far below on the full window.",
        f"The image term helps VBPR on the full window ({_visual(q, 'full', 'all')} MAP@10, {_visual(q, 'full', 'new')} on new articles) "
        f"but not on 84 days ({_visual(q, '84d', 'all')} over all purchases, no measurable change on new articles). Images may fill a gap "
        "where the part learned from purchases is weak (full window) and add noise where it is stronger (84 days). "
        "This is not confirmed: the settings of the windows differ too, and VBPR without images was not tuned on its "
        f"own. {_popularity_note(q)}",
    ]


ACCURACY = ("MAP@10", "MAP@20", "Recall@10", "Recall@20")


def _popularity_note(q: Rq2) -> str:
    """Alara Taş's v1.0 note on Popularity against VBPR, in her words, scoped to the full window.

    Used only while all four full-window tests still support it; otherwise the v1.1 sentence.
    """
    tests = [q.t("full", "popularity", "vbpr", metric=m) for m in ACCURACY]
    days = q.windows.get("full", {}).get("models", {}).get("popularity", {}).get("params", {}).get("window_days")
    if days is not None and all(t is not None and sig(t) and t["diff"] > 0 and t["p_holm"] < 0.001 for t in tests):
        return f"Even {days}-day Popularity beats full-window VBPR on all four accuracy metrics (Holm p < .001)."
    return (f"Even with images, full-window VBPR stays below Popularity ({num(q.m('full', 'vbpr'))} against "
            f"{num(q.m('full', 'popularity'))}×10^{{−2}}).")


def beyond(q: Rq2) -> str:
    """V-C, coverage, Gini and novelty of the RQ2 models."""
    def two(metric: str, model: str, nd: int, scale: float) -> str:
        return " / ".join(num(q.m(w, model, metric), nd, scale) for w in WINDOWS)
    return (
        f"Repurchase covers the most articles ({num(q.m('84d', 'repurchase', 'coverage@20'), 1)}%) because it shows users their own "
        "histories; Popularity shows everyone the same 20. The image term makes more of the catalogue visible "
        f"(from {two('coverage@20', 'vbpr_no_visual', 1, 100.0)}% to {two('coverage@20', 'vbpr', 1, 100.0)}%, 84 days / full), but this "
        "says nothing about the diversity of each user's list, which is not measured. VBPR's exposure stays more concentrated than "
        f"BPR's (Gini {two('gini@20', 'vbpr', 3, 1.0)} against {two('gini@20', 'bpr', 3, 1.0)}), probably because best sellers are "
        "positives more often in training."
    )


def conclusion(q: Rq2) -> str:
    """VI, after "RQ2: "."""
    return (
        "only on the full window. There the FashionCLIP term raises the MAP@10 of VBPR by "
        f"{_visual(q, 'full', 'all').lstrip('+')}; on 84 days, where every learned model is better, it lowers it by "
        f"{_visual(q, '84d', 'all').lstrip(MINUS)}. VBPR stays below ALS in both windows. Repeating past purchases is best over all "
        "purchases, and ALS fitted on 84 days has the highest MAP@10 for new articles."
    )
