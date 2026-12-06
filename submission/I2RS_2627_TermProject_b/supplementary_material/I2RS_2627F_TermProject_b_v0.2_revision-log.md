# Revision Log — v0.1 → v0.2 (Sections I–II)

Report: *Snap, Match, Explain: A Photo-to-Shop Fashion Recommender with Visually-Aware Personalization and Verified Explanations* — Group b.
Baseline: v0.1 as submitted on 1 Dec 2026. v0.2 adds Section III (Data and Methodology); the changes below are those made to the front matter and Sections I–II.

Team decisions **P1–P12** (including P2, P3, P8) were approved on 6 Dec 2026 and are locked in `configs/split_config.json` and the repository README.

| # | Section | What changed | Why |
|---|---|---|---|
| 1 | Abstract | "a planned … recommender" → "an … recommender"; "is intended to detect … explain" → "detects … explains" (system description); "verified … before it is shown" → "verified … before display"; "is to be evaluated" → "will be evaluated". | The design is now fixed and specified in Section III; evaluation statements stay in future tense. |
| 2 | Abstract | Metrics stated precisely: "Recall@K" → "item-level Recall@K"; "MAP@12 under a time-based split" → "MAP@12 and Recall@12 under a frozen time-based split". | Section III fixes the protocol (item-level hits on DeepFashion; frozen split in `configs/split_config.json`). |
| 3 | Abstract | "The integrated pipeline will be shown only as a demonstration" → "The integrated cascade hybrid (with cold-user switching and a mixed presentation layer) is shown only in a demonstration". | Hybrid design decided: two-stage cascade with switching for cold users, plus a mixed layer joining two lists (P3, P8). |
| 4 | Abstract | Last sentence: the version now also "specifies the datasets and methodology"; "methodology" removed from the list of later additions. | Section III added in this version. |
| 5 | I, paragraph 2 | Citation [9] added for the H&M dataset. | The dataset was named without a reference in v0.1. |
| 6 | I, paragraph 2 | "or an Exact Street2Shop subset [2] if its images can be obtained" → "Exact Street2Shop [2] is retained only as related work because its official image host is unavailable"; "is planned on public data" → "uses public data". | The official Street2Shop image host returns 404; DeepFashion access was granted (non-commercial agreement) and the data were downloaded on 5 Dec 2026. |
| 7 | I, paragraph 2 | "Each component will be compared with simple baselines" → "Each component is compared with tuned simple baselines". | Consistent with Section II.E and the equal-budget tuning in Section III.F. |
| 8 | I, paragraph 3 | "the mixed-hybrid layer that joins them" → "the cascade hybrid (with cold-user switching) plus its mixed presentation layer". | Hybrid named by the course taxonomy (candidate generation + re-ranking, switching when no history), with the mixed layer kept as the rule that joins the lists shown to the user (P3, P8). |
| 9 | I, contribution 1 | Same hybrid change: "presents the outputs … together as a mixed hybrid" → two-stage cascade with cold-user switching, displayed alongside a deduplicated visual list in a mixed presentation layer. | P3, P8. |
| 10 | I, contribution 3 | "against ID-only and popularity baselines, with a separate analysis of items with few interactions" → "against popularity, repurchase, and ID-only collaborative baselines (ALS, BPR), with separate reporting for cold-start (zero fit-window purchases) and warm items". | Repurchase, ALS and BPR baselines are implemented in the repository; repeat purchases are 14.1% of transactions; cold-start defined as zero purchases in the fit window (P2). |
| 11 | I, RQ1 | "measured by Recall@K" → "measured by item-level Recall@K". | Many DeepFashion items have several shop images; a hit counts if any of them is in the top K (P5). |
| 12 | I, RQ2 | Baselines listed as "popularity, repurchase, and ID-only"; "items with few interactions" → "cold-start items". | Same as rows 10 and 11 (P2). |
| 13 | I, last paragraph | Roadmap sentence now describes Section III; "data and methodology" removed from the list of later sections. | Section III added. |
| 14 | II, Table I | Table set in one column (shorter cell text: "classif.", "human", "Factual consist."); reference numbers updated. | Space; numbering shift from row 5. |
| 15 | II.A–II.D, II.F | Reference numbers from [9] onward shifted by one; II.A split into two paragraphs. | H&M reference inserted as [9]. |
| 16 | II.E | "We therefore plan tuned popularity and matrix-factorization baselines, full-catalogue ranking and a time-based split, to be detailed in the methodology section of a later version" → "We therefore adopt tuned popularity, repurchase, and matrix-factorization baselines, full-catalogue ranking, and a frozen time-based split, detailed in Section III". | Section III added; repurchase baseline added; split frozen. |
| 17 | References | [9] H&M dataset added; [6] authors "senkin13 et al." → "senkin13 and 30CrMnSiA"; [1] author list shortened to "R. Shiau et al.". | Missing reference and author error in v0.1; IEEE style uses "et al." for more than six authors. |
| 18 | I–II (throughout) | Serial commas added in lists. | Copy-editing. |
