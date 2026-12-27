# Decision log

Decisions that change a number or its reading. Section-level text changes are in the revision logs (`history/` and the v1.1 revision log).

| Date | Decision | Reason | Effect |
|---|---|---|---|
| 2026-11-30 | RQ1 uses DeepFashion Consumer-to-Shop; Exact Street2Shop only as related work | Its official page is gone and only lists of image links circulate | RQ1 is measured on a public benchmark with ground truth |
| 2026-12 (v0.1–v0.2) | Time split of H&M: train to 2020-09-08, validation week, test week; no k-core filter | The task is next-week recommendation; filtering would hide cold start | 7.5% of the validation customers are cold |
| 2026-12 (v0.2–v0.3) | The test week is not reported | An exploratory script had read it early, so it is no longer blind | All RQ2 values are validation values and optimistic for tuned models |
| 2026-12-14 | Detector settings (Grounding DINO tiny, prompt, thresholds) fixed before running on the test split | Tuning the detector on the evaluated photos would leak | det and det-both are reported next to ground-truth boxes |
| v1.0 | All RQ2 models fitted on the full train window; 84 days as an ablation | One protocol for every model | ALS and BPR score lower than in v0.3; the ablation shows the gain of recent data |
| v1.0 | 20 trials per model, seed 42; five seeds (42–46) for the final runs; Holm correction | Equal tuning effort; differences are tested, not only listed | Table II, Tables IV–IX |
| v1.0 | RQ3 texts written by Claude, not by the planned local model | Qwen3-4B did not run on the available machines | One generator; labels proposed by the same model |
| 2026-12-26 | Alara's version of the report is the base of v1.1 | Team decision | One line of text for all sections |
| 2026-12-27 | VBPR's projection E is trained with its own Adam step instead of the mini-batch mean | In v1.0 the weight decay shrank E to almost zero (norm 0.0018), so the image term had no influence. "The visual term adds nothing" was a result of the optimiser, not of the images | VBPR re-tuned with 20 new trials and re-run with five seeds; the v1.0 statement on the visual term is withdrawn |
| 2026-12-27 | Foils of VBPR come only from articles sold in the fit window | A never-sold article used as a foil is pushed down for a reason that has nothing to do with taste | Never-sold articles can be recommended from their image |
| 2026-12-27 | Second view of RQ2: only articles new to the customer | The project recommends new products; repeating earlier purchases answers a different question | Every model is reported in both views; 96% of the validation purchases are new |
| 2026-12-27 | Full comparison also on the 84-day window, with separate VBPR trials | Every personal model gains more from recent data than from any other setting | Two result sets, `rq2-v11-84d` and `rq2-v11-full` |
| 2026-12-27 | The demo re-ranks photo matches with the evaluated VBPR model; a shopper without purchases keeps the visual order | The demo must show the model that the report evaluates | `demo/`, `code/src/demo_ui/service.py` |
| 2026-12-27 | The image term of VBPR is reported as giving no gain on the 84-day window | With the repaired model the version without images scores higher on all purchases (MAP@10 1.488 against 1.413 x10^-2); on new articles the MAP@10 difference is not significant. The version without images uses the settings chosen for VBPR | ALS is the best model for new articles on this window (MAP@10 0.871 against 0.654 x10^-2) |
| 2026-12-27 | The image term of VBPR is reported per window, not as one finding | On the full window the version with images scores higher in both views (MAP@10 0.513 against 0.408 x10^-2 on all purchases, 0.308 against 0.277 on new articles; both significant); on the 84-day window it does not. The two windows also use different selected settings, so the cause of the difference is not isolated | On the full window VBPR beats BPR on new articles but stays below ALS and Popularity |
