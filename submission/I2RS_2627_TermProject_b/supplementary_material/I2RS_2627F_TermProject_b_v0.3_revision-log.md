# Revision Log - v0.2 to v0.3 weekly draft

Report: *Snap, Match, Explain: A Photo-to-Shop Fashion Recommender with Visually-Aware Personalization and Verified Explanations* - Group b.

This is a three-page insert for Sections IV-V plus integration notes. It is not yet merged into the eight-page v0.2 PDF. The revision entries below describe the v0.3 draft wording and the corresponding edits required when integrating it into the master report.

| Section | Change in this draft | Why |
|---|---|---|
| Abstract | Reframes the paper as work in progress and reports only the validation profile and the archived MAP@12 diagnostic, with its missing run metadata. States that the prescribed metrics and five-seed results are pending. | Avoids presenting the planned protocol as completed experiments or claiming unsupported model gains. |
| III, ranking metrics | Replace the prior MAP@12/Recall@12 wording with MAP and Recall at K = 10 and K = 20; define the full-catalogue ranking, binary article relevance, macro-averaging, and intended validation-user denominator. | Aligns the evaluation description with the v0.3 instructions and makes each metric reproducible from the text. |
| III, tuning and reproducibility | Retains the 20-trial validation-only budget and seeds 42-46, and adds an explicit note that the VBPR search-grid row is blank in the v0.2 table and must be completed before fair tuning can be claimed. Marks result runs as pending. | The existing v0.2 table specifies other model grids but does not provide VBPR's grid; no matching run folders are in the tracked checkout. |
| III, RQ3 protocol | States article as the default sampling unit, keeps purchase as a sensitivity option, disables the four extra catalogue fields for verification by default, and reports supported share with and without not_checkable claims in the denominator. | Makes the current protocol defaults explicit without choosing a headline score or inventing a synonym table. |
| IV, Experimental Setup and Preliminary Results | Adds the split, candidate set, metric definitions, validation-only profile, intended tuning budget, two beyond-accuracy metrics, and a results/status table. Labels 0.00660 as an archival validation MAP@12 diagnostic with incomplete provenance; reports no test-week score. | Answers the requested experimental setup and preliminary-results questions while distinguishing observed aggregates from missing model runs. |
| V, Discussion | Interprets only the available validation cohort rates; includes the missing VBPR grid, absent multi-seed results, unfinished RQ3 verifier, and test-week access as limitations; lists v1.0 ablations, paired uncertainty analysis, and open decisions. | Keeps discussion within the evidence and makes unfavorable status visible. |
| II and other parts of III | No unrelated literature-review or system-architecture prose is revised in this weekly insert. | Keeps this week's changes scoped to evaluation and discussion. |

## Integration note

The v0.2 PDF is already eight pages including statements and references. Appending this insert would exceed the eight-page cap. Before submission, merge/reflow the insert into the master, shorten earlier sections as needed, retain the required CRediT and AI statements, and verify the final page count and single-zip package rules.
