# Revision Log — v1.0 → final (DRAFT)

Compared with the v1.0 report uploaded on 22 December 2026 (`submission/v1.0/I2RS_2627F_TermProject_b_v1.0.pdf`).
The final report is built on the version edited on `alara/final`; the RQ3 results come from the uploaded v1.0.

## Corrections of statements in v1.0

| # | Section | What changed | Why |
|---|---|---|---|
| C1 | Abstract, III-E, IV-C, V-D, VI, AI statement | v1.0 called the RQ3 labels a "hand audit" and said that the authors had checked them. The report now says that Claude proposed the labels and that no author has reviewed them yet, and calls the RQ3 answer provisional. | All 147 rows of the audit sheet are marked "pending author review". The wording is generated from that sheet and changes when the marks are removed after a real review. |
| C2 | IV-C (RQ3) | The support shares are no longer described as averages over explanations. | They are shares of all claims (462 of 551 before, 462 of 532 after dropping). |
| C3 | V-C | Repurchase is no longer said to have the lowest Gini; BPR's Gini@20 (0.7528) is lower than Repurchase's (0.8712). | The v1.0 text contradicted Table V. |
| C4 | V-A | FashionCLIP's lead "about 2.4×" → "about 2.4–2.5×"; CLIP top-category share 70.6% → 70.5%. | Aligned with the result files. |
| C5 | III-G | 125 → 140 passing tests; the branch is now `v1.1-integration`. | The merged code has 140 tests; `v1.0` does not hold the RQ3 code. |
| C6 | AI usage statement | Lists Claude's use in RQ1 code, the RQ3 fix, merges, report text and layout, and the final version, and OpenAI Codex for v0.3. | The v1.0 statement and log were incomplete. |

## Other changes

| # | Section | What changed | Why |
|---|---|---|---|
| 1 | Title | "Snap and Match:" and "Open" removed. | Instructor feedback (22 Dec): the first is not needed, the second was unclear. |
| 2 | Abstract, I | "open photo-to-shop recommender" → "reproducible photo-to-shop recommender" (abstract: "on public data"). | Same feedback on "open". |
| 3 | Abstract, VI | RQ3 sentence rewritten with the verifier's verdicts instead of the unreviewed labels. | C1. |
| 4 | I | Contribution (4) names the calibration and the 200 LLM explanations; roadmap in one line; evaluation sentence shortened. | The introduction promises only what Section IV delivers; page limit. |
| 5 | III-C | Sentence that cites Table I; the sources of the statistics are stated once, in the table note. | Every table is cited; page limit. |
| 6 | III-B, III-D, III-F | Wording shortened, no fact removed. | Page limit. |
| 7 | III-E, V-D, Table X | New Table X: example output of the demonstration cascade for one street photo and three returning shoppers, next to the visual order. Not an evaluated result. | Instructor feedback (22 Dec): show an example output. |
| 8 | Table II, Table III | Table II note shortened. Rows "RQ2 data and leakage" and "Tuning" removed from Table III. | Their content is in III-D, III-F and V-D; page limit. |
| 9 | All tables | Word tables in the body font (Times New Roman). | Instructor feedback (22 Dec) on the font difference. |
| 10 | IV-C (RQ1) | Determinism check shortened (rank changes of 1 and 4 queries on the second machine removed); the shared-hub count appears only in V-C. | Page limit; the rank changes did not affect Recall@K. |
| 11 | IV-D | Holm p and d_z are given only in Table VIII, not repeated in the text. | Page limit. |
| 12 | V-A (RQ2) | Authors' notes added: seasonal turnover, Popularity vs. VBPR, VBPR's recall advantage over BPR. Size of the learned visual weights added. | Deeper reading of the final results. |
| 13 | V-A (RQ1) | Second paragraph added by the authors: item resampling, query agreement, categories, shop images per item, badly placed boxes. | Same. |
| 14 | V-A (RQ3) | Paragraph shortened; statements that depend on the unreviewed labels removed. | C1. |
| 15 | V-B | ALS grid remark shortened (selected values are in Table II). | Page limit. |
| 16 | V-C | Sentence on lower hub concentration when both sides are cropped. | Authors' note. |
| 17 | V-D | RQ3 limits: one generator, one assistant session, no fixed seed, labels not reviewed. Points already made in III-D and V-A shortened. | C1; page limit. |
| 18 | VI | Future work asks for independent annotators and a smaller local model for RQ3. | Follows from V-D. |
| 19 | CRediT | The closing list of workstreams removed; roles unchanged. | Repeats the roles above it. |

## Still open

| Item | Where it enters the report |
|---|---|
| Author review of the 147 RQ3 labels in `audit_filled.csv` | Abstract, IV-C, V-D, VI, AI statement (automatic after the score script and a rebuild) |
| Results of any further experiments | IV-C to IV-E and Tables IV–IX, then V-A, V-B and VI |
| PDF and zip | Built last, on a computer with Word |
