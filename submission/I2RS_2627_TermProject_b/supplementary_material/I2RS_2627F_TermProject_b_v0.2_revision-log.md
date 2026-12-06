# Revision Log — v0.1 → v0.2 (Sections I–II)

Report: *Snap, Match, Explain: A Photo-to-Shop Fashion Recommender with Visually-Aware Personalization and Verified Explanations* — Group b.
Baseline: v0.1 as submitted on 1 Dec 2026. v0.2 adds Section III (Data and Methodology); the changes below are those made to the front matter and Sections I–II.

| # | Section | What changed | Why |
|---|---|---|---|
| 1 | Abstract | "a planned … recommender" → "an … recommender"; system description moved to present tense for the design; evaluation verbs stay future. | The design is specified in Section III; experiments remain later work. |
| 2 | Abstract | Metrics stated as item-level Recall@K and MAP@12/Recall@12 under a frozen time-based split. | Matches the locked DeepFashion and H&M protocols in Section III. |
| 3 | Abstract | Integrated system described as a cascade hybrid with cold-user switching and a mixed presentation layer, demo only. | Aligns with the hybrid rule in Section III (visual candidates then personal re-ranking; second visual list). |
| 4 | Abstract | Version now also "specifies the datasets and methodology". | Section III added. |
| 5 | I, paragraph 2 | Citation for the H&M dataset added. | The dataset was named without a reference in v0.1. |
| 6 | I, paragraph 2 | Exact Street2Shop retained only as related work (official image host unavailable); wording "uses public data". | DeepFashion access was obtained; Street2Shop images are not available from the official host. |
| 7 | I, paragraph 2 | "tuned simple baselines". | Matches equal-budget tuning in Section III. |
| 8 | I, paragraph 3 | Cascade hybrid plus mixed presentation layer; not evaluated offline end-to-end. | No public link between street photos and H&M customers. |
| 9 | I, contribution 1 | Same hybrid wording as above. | Consistency with Section III. |
| 10 | I, contribution 3 | Baselines named as popularity, repurchase, ALS, and BPR; cold-start defined as zero purchases in the fit window. | Matches implemented baselines and the frozen split configuration. |
| 11 | I, RQ1 | "item-level Recall@K". | Multiple shop images per item on DeepFashion. |
| 12 | I, RQ2 | Cold-start items named explicitly; baseline list updated. | Same as row 10. |
| 13 | I, last paragraph | Roadmap points to Section III. | Section III added. |
| 14 | II, Table I | Compacted to one column; reference numbers updated. | Space; numbering shift after adding H&M. |
| 15 | II.A–II.D, II.F | Reference numbers from the H&M entry onward shifted by one. | New dataset citation. |
| 16 | II.E | Tuned popularity, repurchase, and matrix-factorization baselines; frozen time-based split, detailed in Section III. | Section III added; repurchase baseline added. |
| 17 | References | H&M dataset entry added; H&M write-up authors corrected; long author list shortened with "et al." where required. | Missing reference and author error in v0.1. |
| 18 | I–II (throughout) | Serial commas in lists. | Copy-editing. |
