# Metric card

Code: `code/src/eval/metrics.py`, `code/scripts/rq2_eval.py`. Hand-computed examples: `code/tests/test_metrics.py`, `code/tests/test_rq2_new_items.py`, `code/tests/test_rq2_significance_v11.py`; the test output is in `code/tests/test_output.txt`.

| Metric | Definition | Used for | Reading and limits |
|---|---|---|---|
| Recall@K (RQ1) | Share of consumer photos with at least one shop image of the same item in the top K | CLIP vs FashionCLIP | A visually equivalent item with another id counts as a miss |
| AP@K, MAP@K | Sum of precision at each hit up to K, divided by min(K, number of relevant articles); mean over all customers of the week | RQ2; MAP@12 selects the settings | Rewards early hits. Values are small because 105,542 articles are ranked and customers buy few |
| Recall@K (RQ2) | Share of the customer's articles of the week that are in the top K | RQ2 | Same ranking, not position-sensitive |
| All-purchases view | Relevant = every article bought in the validation week; repeated articles allowed in the lists | v1.0 protocol | Favours models that repeat earlier purchases |
| New-articles view (v1.1) | The customer's earlier purchases are removed from the list and from the relevant set; customers without a new article are left out (70,127 remain) | Recommendation of new products, the aim of the project | Repurchase has only its popularity padding left here |
| Cold-article slice | Only articles never sold in the fit window count as relevant | Value of the image term | Few customers and very low values; read with the coverage |
| Coverage@K | Share of the 105,542 articles shown to at least one customer | Beyond accuracy | High coverage alone is not quality |
| Gini@K, Novelty@K | Concentration of the recommendations over articles; mean negative log2 popularity of the shown articles | Beyond accuracy (v1.0 runs) | Not tests of customer satisfaction |
| Claim support | Share of the claims in a text that the rule-based verifier matches with a catalogue attribute; also unsupported and not checkable | RQ3 | The verifier only knows the attribute fields and the synonym list. The labels it is compared with were proposed by Claude, which also wrote the texts, and reviewed by the authors, so they are not an independent audit |

**Uncertainty.** RQ2: values per customer are averaged over seeds 42–46, compared with a paired t-test over customers, Holm-corrected within one result file, with a 95% interval from 1,000 paired bootstrap resamples and Cohen's d_z. With about 70,000 customers even tiny differences are significant, so the size of the difference decides. RQ1: exact McNemar test with Holm correction.

**Selection.** Settings are chosen on the same validation week that is reported, so the RQ2 values are optimistic for every tuned model. The test week was opened early in the project by an exploratory script and is therefore not reported.
