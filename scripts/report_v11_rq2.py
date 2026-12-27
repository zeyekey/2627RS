"""RQ2 text and tables of the v1.1 report.

Numbers come from ``reports/rq2_v11.json`` (``scripts/rq2_report_v11.py``) through ``Rq2``. Sentences whose
direction depends on a result are chosen from the result. A value that is not there yet prints as "—".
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
    "batch; E, which every purchase shares, has its own Adam step. In v1.0, E followed the batch mean and weight "
    "decay shrank it to almost zero, which switched the visual term off. Items without images have v_{i} = 0; never-sold items keep "
    "their random initial γ_{i}, so only the visual term can rank them by taste."
)

BASELINES = (
    "Following [30], all models share one interface: Popularity (top-K of the last W days), Repurchase (the user's "
    "distinct past purchases by recency over the full history, padded with W-day popularity), implicit ALS [17] "
    "(c_{u,i} = 1 + αr_{u,i}), BPR [18] (learning rate 0.01, library `implicit` [33]), and VBPR. ALS, BPR, and VBPR "
    "are fitted twice, on the last 84 days (from 2020-06-17) and on the full train window. We chose to report "
    "both after seeing validation scores of each, so neither was fixed in advance. "
    "Every search has 20 trials with seed 42, selected by validation MAP@12 on all purchases (Table II), and the "
    "winner is refit with seeds 42–46. Two exceptions: on 84 days BPR keeps the full window's setting, which scored higher "
    "there than the winner of its own 20 trials (v0.3); and a pilot of 11 settings on 84 days, most scored at three "
    "epoch counts, set the VBPR ranges, so VBPR had more looks at the validation week than the others."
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


def results(q: Rq2) -> list[str]:
    out = []
    for view in ("all", "new"):
        parts = []
        for w in WINDOWS:
            top, learned = best(q, w, view), best(q, w, view, LEARNED)
            if not top:
                parts.append(f"{WINDOW_NAME[w]}: {DASH}")
                continue
            parts.append(f"{NAMES[top]} leads on the {WINDOW_NAME[w]} with MAP@10 {num(q.m(w, top, view=view))}×10^{{−2}}"
                         + ("" if top == learned else
                            f"; the best learned model, {NAMES[learned].split(' ')[0]}, reaches "
                            f"{q.m(w, learned, view=view) / q.m(w, top, view=view):.0%} of it"))
        out.append(f"{VIEW_NAME[view]}: " + "; ".join(parts) + " (Table IV).")
    out.append(
        "VBPR against BPR in MAP@10: " + "; ".join(
            f"{_verdict(q.t(w, 'vbpr', 'bpr', 'all'))} on all purchases and {_verdict(q.t(w, 'vbpr', 'bpr', 'new'))} on new "
            f"articles ({WINDOW_NAME[w]})" for w in WINDOWS) + " (Table IX)."
    )
    done = [w for w in WINDOWS if not math.isnan(q.m(w, "vbpr", "Recall@20 cold items"))]
    others = [q.m(w, m, "Recall@20 cold items") for w in done for m in MODELS[:4]]
    if done:
        out.append(
            "Cold items: Recall@20 of VBPR is " + " and ".join(
                f"{num(q.m(w, 'vbpr', 'Recall@20 cold items'))}×10^{{−2}} with and "
                f"{num(q.m(w, 'vbpr_no_visual', 'Recall@20 cold items'))}×10^{{−2}} without the visual term ({WINDOW_NAME[w]})"
                for w in done)
            + ("; it is zero for every other model" if max(others) == 0 else "") + " (Table V)."
        )
    return out


def ablation_intro() -> str:
    return (
        "Each component of VBPR is removed once in each window, with the selected hyperparameters (no re-tuning) and the same users "
        "and seeds: (i) the visual term, (ii) the personal history, (iii) the popularity fallback, and (iv) repeated "
        "items (Table VIII). (v) The fit window is compared for all three learned models."
    )


def ablation_text(q: Rq2) -> str:
    window = ", ".join(f"{_verdict(q.t('84d - full', m, m))} for {SHORT[m]}" for m in LEARNED)
    return (
        "Without repeated items, MAP@10 over all purchases changes by "
        f"{_verdict(q.t('84d', 'vbpr_no_repeat', 'vbpr'))} / {_verdict(q.t('full', 'vbpr_no_repeat', 'vbpr'))} (84 days / full); without "
        f"the visual term by {_verdict(q.t('84d', 'vbpr_no_visual', 'vbpr'))} / {_verdict(q.t('full', 'vbpr_no_visual', 'vbpr'))}. Fitting on 84 days instead of the full window changes MAP@10 by {window}."
    )


SIGNIFICANCE_INTRO = "Table IX compares the models of RQ2 (method in Section III-D)."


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
        f"Where both models are stochastic, a t-test over the five seed means agrees in {agree} of {len(seeds)} cases."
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
    return "; ".join(f"{_visual(q, w, 'all')} on all purchases and {_visual(q, w, 'new')} on new articles ({WINDOW_NAME[w]})"
                     for w in WINDOWS)


def abstract(q: Rq2) -> str:
    def row(w: str) -> str:
        return ", ".join(f"{SHORT[m] if m != 'repurchase' else 'Repurchase'} {num(q.m(w, m), 4, 1.0)}"
                         for m in ("repurchase", "als", "vbpr"))
    return (
        f"On H&M, MAP@10 over all purchases is {row('84d')} for models fitted on 84 days, and {row('full')} on the "
        f"full window. The FashionCLIP term changes VBPR's MAP@10 by {visual_effect(q)}."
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
        f"spread {visual_spread(q)} times as much as the collaborative ones, and its effect can be read (Section V-A). "
        "v1.1 also gives the 84-day window, an ablation in v1.0, the same weight as the full one."
    )


def limits(q: Rq2) -> str:
    return (
        "Settings, the VBPR ranges, and the decision to report two fit windows all used the validation week that is "
        "also scored, so every RQ2 number is optimistic, for VBPR most of all; no test score is reported "
        "(Section III-D). Ablations reuse the full model's hyperparameters, which can favour the full model: VBPR "
        "without the visual term was not tuned on its own. The selected VBPR lies at the edge of its search space "
        "(84 days: most factors and epochs; full: most epochs, smallest λ), so a longer fit may score higher. The "
        "per-user t-test treats users as independent, and Holm over all RQ2 tests is conservative."
    )


# Discussion of the 84-day window. MARKER stands where the full window is still missing; while any text holds it,
# the report only builds with --draft.
MARKER = "[full window: added after its runs]"


def interpretation(q: Rq2) -> list[str]:
    """V-A, RQ2."""
    w = "84d"
    return [
        "RQ2. The two views give different winners. Over all purchases on 84 days, repeating the user's latest "
        f"articles is hard to beat ({num(q.m(w, 'repurchase'))} against {num(q.m(w, 'als'))}×10^{{−2}} for ALS), and VBPR loses "
        f"{pct(q.t(w, 'vbpr_no_repeat', 'vbpr')).lstrip(MINUS)} of its MAP@10 when it may not repeat articles. The lead is at the top of the "
        f"list: at Recall@20 ALS is level with Repurchase, {_verdict(q.t(w, 'als', 'repurchase', 'all', 'Recall@20'))}. For new "
        f"articles, Repurchase keeps only its popularity padding, ALS leads, and VBPR is level with Popularity in MAP@10 "
        f"and behind it in Recall@20 ({num(q.m(w, 'vbpr', 'Recall@20', 'new'))} against {num(q.m(w, 'popularity', 'Recall@20', 'new'))}×10^{{−2}}).",
        "On 84 days the visual term does not improve the ranking. Without it, MAP@10 is higher over all purchases "
        f"({_verdict(q.t(w, 'vbpr_no_visual', 'vbpr'))}); on new articles the difference is "
        f"{_verdict(q.t(w, 'vbpr_no_visual', 'vbpr', 'new'))} in MAP@10 and {_verdict(q.t(w, 'vbpr_no_visual', 'vbpr', 'new', 'Recall@20'))} "
        "in Recall@20. The settings were chosen with images, so this comparison favours the visual term. VBPR's gain "
        "over BPR therefore cannot come from the images. A likely reason is that articles "
        "with purchases are already described by their ID factors. Images help only where those are missing: VBPR is "
        f"the only model that hits cold items, and it does so rarely. {MARKER}",
    ]


def beyond(q: Rq2) -> str:
    """V-C, coverage, Gini and novelty of the RQ2 models."""
    w = "84d"
    def c(m: str) -> str:
        return num(q.m(w, m, "coverage@20"), 1) + "%"
    def g(m: str) -> str:
        return num(q.m(w, m, "gini@20"), 3, 1.0)
    return (
        f"On 84 days, Repurchase covers the most articles ({c('repurchase')}) because it copies each user's own history, "
        f"while Popularity shows everyone the same 20. VBPR covers more than BPR ({c('vbpr')} against {c('bpr')}) and ALS "
        f"({c('als')}), but its exposure is more concentrated than BPR's (Gini {g('vbpr')} against {g('bpr')}). "
        f"The visual term widens coverage from {c('vbpr_no_visual')} to {c('vbpr')}, at a small cost in accuracy. {MARKER}"
    )


def conclusion(q: Rq2) -> str:
    """VI, after "RQ2: "."""
    w = "84d"
    return (
        f"not on 84 days. VBPR beats BPR ({_verdict(q.t(w, 'vbpr', 'bpr'))} MAP@10) but not ALS "
        f"({_verdict(q.t(w, 'vbpr', 'als'))}), and the FashionCLIP term changes its MAP@10 by {_visual(q, w, 'all')} on all purchases and "
        f"{_visual(q, w, 'new')} on new articles. Repeating past purchases is best over all purchases, ALS for new articles. {MARKER}"
    )


def texts_ready(q: Rq2) -> bool:
    return not any(MARKER in text for text in (*interpretation(q), beyond(q), conclusion(q)))
