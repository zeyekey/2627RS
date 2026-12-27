# Revision Log — v1.0 → final (DRAFT)

Working list of the changes made after the v1.0 submission (22 Dec 2026). It becomes the final
version's revision log when the package is built. Rows marked *pending* are not in the report yet.

Report: *Evaluating Fashion-Specific Retrieval and Visually-Aware Personalization for Photo-to-Shop
Recommendation* — Group b (v1.0 title: *Snap and Match: Evaluating Fashion-Specific Retrieval and
Visually-Aware Personalization for Open Photo-to-Shop Recommendation*).

| # | Section | Change | Why |
|---|---|---|---|
| 1 | Title | "Snap and Match:" and "Open" removed. | Instructor feedback at the v1.0 review (22 Dec): the title was liked; "Snap and Match" is not needed and "Open" was unclear. |
| 2 | Abstract | "We build an open photo-to-shop recommender" → "We build a reproducible photo-to-shop recommender on public data". | Same feedback on "open". |
| 3 | All tables | Table text in the body font (Times New Roman) instead of Calibri (v1.0 revision log, row 41). | Instructor feedback (22 Dec): the font difference in the tables. |
| 4 | Tables VIII–IX | First column wider so that no row label wraps; no number changed. | With the body font, three row labels wrapped. |
| 5 | V-D, III-E | Table X added at the end of V-D: example output of the demonstration cascade for one street photo — the visual top-10 and its VBPR re-ranking for one shopper per profile template (new shopper = visual order), chosen from fit-window purchases only; product type and colour only, "Leggings/Tights" printed as "Leggings". III-E cites it in the cascade sentence. Source: supplementary `demo_scenarios/`. | Instructor feedback (22 Dec): an example output, the mixed hybrid's top-10 for a user with a given profile. |
| 6 | III-B, III-D, III-F, IV-E, V-D | Wording shortened so that Table X fits in eight pages, no fact or number removed: III-B "were backups for RQ1" → "were RQ1 backups", "(its image host returns 404)" → "(image host returns 404)"; III-D "on the discordant queries … the discordant odds ratio" → "on discordant queries … their odds ratio"; III-F "and, in v1.0, are fitted" → "and are fitted", "the winner by validation MAP@12" → "the validation-MAP@12 winner"; IV-E "because most users … the relative changes" → "as most users … relative changes"; V-D Data: "(September 2020)" removed (the split dates are in III-B and Table III); V-D Implementation: "The ALS winner lies on the edge of its grid." removed (stated in V-B). | Page limit. |

Final numbering after row 5: Tables I–IX as in v1.0, Table X example output; Fig. 1 unchanged.
