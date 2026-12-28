# Revision Log — v1.0 → v1.1

Compared with the v1.0 report uploaded on 22 December 2026 (`submission/v1.0/I2RS_2627F_TermProject_b_v1.0.pdf`).
v1.1 is built on the version edited on `alara/final`; the RQ3 results come from the uploaded v1.0.

## Answers to the feedback on v1.0 (22 December)

| # | Point raised | Answer | Where |
|---|---|---|---|
| F1 | "Snap and Match" is not needed in the title. | Removed. | Title |
| F2 | "Open" is unclear. | Removed from the title; "open photo-to-shop recommender" is now "reproducible photo-to-shop recommender", with "on public data" in the abstract. | Title, abstract, I |
| F3 | The table font differs from the text. | All tables use the body font (Times New Roman) and are Word tables; first columns widened so that row labels do not wrap. | All tables |
| F4 | Show an example output: the mixed hybrid's top-10 for a user with a given profile. | Table X added: one street photo, the visual order and its re-ranking for three shopper profiles, chosen from fit-window purchases only, with the full-window VBPR of the report. It was chosen from two photos, and its note says so. It illustrates the demonstration and is not an evaluated result. | V-D, III-E |

## Corrections of statements in v1.0

| # | Section | What changed | Why |
|---|---|---|---|
| C1 | Abstract, III-E, IV-C, V-D, VI, AI statement | v1.0 called the RQ3 labels a "hand audit". The report now says that Claude, which wrote the explanations, proposed the labels and that the authors reviewed them, and names this as a limit. | The reader must know that the labels did not start from independent annotators. The mark "pending author review" in the sheet dates from the proposal. |
| C2 | IV-C (RQ3) | The support shares are no longer described as averages over explanations. | They are shares of all claims (462 of 551 before, 462 of 532 after dropping). |
| C3 | V-C | Repurchase is no longer said to have the lowest Gini; BPR's Gini@20 (0.7528) is lower than Repurchase's (0.8712). | The v1.0 text contradicted Table V. |
| C4 | V-A | FashionCLIP's lead "about 2.4×" → "about 2.4–2.5×"; CLIP top-category share 70.6% → 70.5%. | Aligned with the result files. |
| C5 | III-G | 125 → 154 passing tests; the branch is now `v1.1-integration`. | The merged code has 154 tests that pass; `v1.0` does not hold the RQ3 code. |
| C6 | AI usage statement | Lists Claude's use in RQ1 code, the RQ3 fix, merges, report text and layout, and the final version, and OpenAI Codex for v0.3. | The v1.0 statement and log were incomplete. |

| C7 | Abstract, V-A, V-B, VI | The v1.0 statement that the visual term adds nothing to VBPR is withdrawn. On the full window, the one v1.0 used, the term now raises MAP@10 by 26% over all purchases and 11% on new articles. On 84 days it lowers it by 5.1% and changes it by −3.5% (not significant). | The v1.0 result came from our optimiser: the shared projection E moved by the batch mean, and weight decay shrank it to almost zero (norm 0.0018). E now has its own Adam step (III-E), and VBPR was tuned and run again. The report does not name the fit window as the cause of the difference, because the selected settings differ too. |
| C8 | III-D | BPR's foils are drawn in proportion to purchases, not uniformly; VBPR's uniformly, now only from articles sold in the fit window. | The v1.0 text described the sampler of the `implicit` library wrongly. Never-sold articles are no longer pushed down as foils. |

## Changes of the RQ2 design

| # | Section | What changed | Why |
|---|---|---|---|
| D1 | III-F, IV-C to IV-E, Tables II, IV, V, VIII, IX | ALS, BPR and VBPR are reported on two fit windows, the last 84 days and the full train window, with the same weight. | The v1.0 ablation showed a large gain from recent data. The choice was made after seeing validation scores and the report says so. |
| D2 | III-D, Tables IV, VIII, IX | Second view: only articles new to the user, next to all purchases. | The project recommends products the shopper does not own. |
| D3 | III-F, Table II, V-D | New VBPR search space with 20 trials per window. A pilot of 11 settings on the 84-day window, most scored at three epoch counts, set its ranges; this is stated as an advantage of VBPR over the other models. Trials that diverged are counted in the note of Table II; V-D says that the selected settings of both windows lie at the edge of the search space. BPR on 84 days uses the full window's setting, which scored higher there than the winner of its own search. | The repaired update needs other learning rates; the search effort must be reported openly. |
| D4 | IV-C, Table V | Cold items are reported with Recall@20 (v1.0: Recall@10); novelty uses the purchase counts of the full train window for both windows. | Cold-item hits are rare; one count table keeps the windows comparable. |
| D5 | III-D | All tests of `reports/rq2_v11.json`, both windows and views, form one Holm family. V-A also cites ALS against Popularity on new articles from the separate test file of the 84-day run and says so. | One family for all claims on RQ2. |
| D6 | V-B | "Did the preliminary reading hold?" now compares v1.1 with v1.0 instead of v1.0 with v0.3. | The reading that changed is the one of v1.0. |

## Other changes

| # | Section | What changed | Why |
|---|---|---|---|
| 1 | Abstract, VI | RQ3 sentence gives the verifier's verdicts next to the reviewed labels. | C1. |
| 2 | I | Contribution (4) names the calibration and the 200 LLM explanations; roadmap in one line; evaluation sentence shortened. | The introduction promises only what Section IV delivers; page limit. |
| 3 | III-C | Sentence that cites Table I; the sources of the statistics are stated once, in the table note. | Every table is cited; page limit. |
| 4 | III-B, III-D, III-F | Wording shortened, no fact removed. | Page limit. |
| 5 | Table II, Table III | Table II note shortened. Rows "RQ2 data and leakage" and "Tuning" removed from Table III. | Their content is in III-D, III-F and V-D; page limit. |
| 6 | IV-C (RQ1) | Determinism check shortened (rank changes of 1 and 4 queries on the second machine removed); the shared-hub count appears only in V-C. | Page limit; the rank changes did not affect Recall@K. |
| 7 | IV-D | The text gives relative changes; intervals, d_z and Holm p are in Table VIII. | Page limit. |
| 8 | V-A (RQ2) | Rewritten from the new runs. The interpretation was drafted by Claude and reviewed by Zeynep Kurt, who shares it; the AI usage statement says so. It cites one new share: 4% of the validation purchases repeat an earlier one. Two sentences are Alara Taş's v1.0 notes in her words, checked against the new runs: recency and the seasonal turnover of the catalogue (after the 84-day gain), and 14-day Popularity beating full-window VBPR on all four accuracy metrics (Holm p < .001; on 84 days VBPR leads, so the note is scoped to the full window). Her other two v1.0 notes are not kept: VBPR's edge over BPR is now also in MAP@10 on 84 days, and the visual weights are no longer near zero. Four phrases of the drafted text were shortened so the report stays at eight pages. | C7, D1, D2. |
| 9 | V-A (RQ1) | Second paragraph added by the authors: item resampling, query agreement, categories, shop images per item, badly placed boxes. | Same. |
| 10 | V-A (RQ3) | Paragraph shortened and reworded: the verifier compares words, not meaning, and must be tested before the text it judges. Drafted and reviewed as in row 8. | Page limit. |
| 11 | V-C | RQ1: sentence on lower hub concentration when both sides are cropped (authors' note). RQ2: rewritten from the new runs; says that wider catalogue coverage does not mean more diverse lists, which are not measured. Drafted and reviewed as in row 8. | C7, D1. |
| 12 | V-D | RQ3 limits: one generator, one assistant session, no fixed seed, labels proposed by the same model. Points already made in III-D and V-A shortened. | C1; page limit. |
| 13 | VI | Future work asks for independent annotators and a smaller local model for RQ3, and for separate tuning of VBPR with and without images on each window. | Follows from V-A and V-D. |
| 14 | CRediT | The closing list of workstreams removed; roles unchanged. | Repeats the roles above it. |
| 15 | III-E | The second, "visually closest" list is limited to shoppers with a purchase in the fit window. | A new shopper gets one list in the demonstration. |
| 16 | V-D | States that the RQ1 gallery (11,312 shop images, test split only) is smaller than in the usual protocol, so the scores are not directly comparable with published ones. | A limit that v1.0 did not name. |
