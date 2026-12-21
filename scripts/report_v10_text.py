"""Text of the v1.0 report.

Constants hold text without run numbers (dataset and EDA numbers are the v0.3
values, unchanged). Functions take the ``Report`` object of
``build_report_v10.py`` and read every RQ1/RQ2 number from the result files.
Markup for ``report_docx.add_runs``: **bold**, *italic*, `mono`, _{sub}, ^{sup}.
"""

from __future__ import annotations

import math

TITLE = (
    "Snap and Match: Evaluating Fashion-Specific Retrieval and Visually-Aware Personalization "
    "for Open Photo-to-Shop Recommendation"
)

AUTHORS = [
    ("Zeynep Kurt", "zeynepkurt693@gmail.com"),
    ("Zeynep Alara Taş", "z.alaratas@gmail.com"),
    ("Pariya Jahanbakhsh", "pariyajhb1880@gmail.com"),
]

INDEX_TERMS = (
    "fashion recommendation, street-to-shop retrieval, vision–language models, visually-aware "
    "recommendation, implicit feedback, offline evaluation, explainable recommendation, claim verification"
)

INTRO = [
    "People often see a garment they like in a photograph, on the street or on social media, and cannot "
    "find it or anything similar in a shop they use; text search fails because users rarely know the words "
    "for a cut, pattern, or fabric. Pinterest's visual shopping system [1] addresses part of this problem "
    "but is proprietary. Academic work treats the pieces separately: exact street-to-shop matching on "
    "benchmarks [2]–[4], or personalized ranking from purchase logs in research [5] and competitions [6]. "
    "Either piece alone helps little: a shopper may get a near-duplicate item they would never buy, or no "
    "reason why an item is shown. A recent survey treats explainability as a recommendation objective in "
    "its own right [7], yet text-based explainable recommenders score highly on text similarity while "
    "stating few facts supported by the underlying evidence [8].",
    "We build an open photo-to-shop recommender with three components: (i) garment detection and visual "
    "retrieval from a photograph; (ii) personalized re-ranking of the retrieved items from the shopper's "
    "purchase history and item images; and (iii) a natural-language explanation for each item, checked "
    "against its catalogue attributes. It uses public data: the H&M Personalized Fashion Recommendations "
    "dataset [9] as catalogue and interaction log, and the DeepFashion consumer-to-shop benchmark [3] for "
    "retrieval. No public dataset links a street photograph to an H&M customer, so retrieval and "
    "personalization are evaluated on separate data, each against tuned simple baselines under a "
    "time-based, leakage-free protocol; the cascade hybrid that joins them is shown only in a "
    "demonstration. The focus is the careful evaluation of established components (Section II), not a new "
    "model for any single step; pretrained detectors and encoders are used without fine-tuning, and "
    "complementary-item suggestion [10] is left to future work.",
    "The contributions are (1) a reproducible photo-to-shop pipeline whose retrieval and personalization "
    "stages are joined in a cascade hybrid with cold-user switching (demonstration only); (2) a controlled "
    "comparison of a general-purpose and a fashion-specific vision–language encoder for consumer-to-shop "
    "retrieval, with and without a garment detector; (3) a measurement, with ablation and corrected "
    "significance tests, of what frozen image features add to an implicit-feedback ranker on H&M, against "
    "popularity, repurchase, and ID-only baselines, reported separately for cold-start users and items; and "
    "(4) a catalogue-grounded explanation generator with an atomic-claim verifier, calibrated on "
    "explanations that are true by construction and evaluated with a hand audit. The research questions are:",
]

RQS = [
    "**RQ1:** Does a fashion-specific encoder retrieve the exact product from a consumer photograph more "
    "effectively than a general-purpose encoder, measured by item-level Recall@K on DeepFashion "
    "consumer-to-shop data, with the detector and index held constant?",
    "**RQ2:** Does adding an item-image embedding term to an implicit-feedback ranker improve next-week "
    "purchase ranking on H&M compared with popularity, repurchase, and ID-only baselines? Is the "
    "improvement concentrated among cold-start items?",
    "**RQ3:** What proportion of atomic claims in generated explanations is supported by the product's "
    "catalogue attributes, and how much does a verification step increase it?",
]

ROADMAP = (
    "Section II reviews related work; Section III gives the data, protocol, and methods; Section IV the "
    "setup, results, ablation, and significance tests; Section V the discussion and limitations; "
    "Section VI concludes."
)

RELATED = [
    ("Street-to-shop retrieval",
     "Kiapour et al. [2] introduced exact street-to-shop matching; DeepFashion [3] and DeepFashion2 [4] "
     "(873K commercial–consumer pairs) scaled it up, all evaluated by top-K retrieval. Kucer and Murray [11] "
     "trace the difficulty to the shift between shop and consumer photos and show that one detect-then-"
     "retrieve model can beat category- or domain-specific ones, as in our design. Shop the Look [1] runs "
     "detection and visual search in production; Complete the Look [10] targets complementary items. None "
     "uses a shopper's history."),
    ("Vision–language embeddings and search",
     "CLIP [13] learns a joint image–text space from web data and transfers zero-shot; FashionCLIP [12] "
     "fine-tunes it on a fashion catalogue, and OpenFashionCLIP [14] uses open data only. Grounding DINO "
     "[15] localizes garments named in a text prompt, and FAISS [16] makes similarity search practical. "
     "These encoders are evaluated on whole images; RQ1 asks whether the fashion encoder still helps on "
     "detector crops of consumer photos."),
    ("Visually-aware and hybrid personalization",
     "Weighted matrix factorization [17] and BPR [18] are the standard implicit-feedback baselines. VBPR "
     "[5] adds pretrained image features to BPR (better AUC on Amazon, also for cold-start items); "
     "DeepStyle [19] separates style from category, and LightFM [20] uses metadata for cold start. "
     "Candidate generation plus ranking [21] also underlies the winning H&M Kaggle solution [6] (gradient "
     "boosting, MAP@12; a non-peer-reviewed write-up that found no gain from image or text features). "
     "CFALR [22] (preprint) adds a large language model to collaborative outfit recommendation. Here the "
     "input is a history, not a photo."),
    ("Explainable recommendation and faithfulness",
     "After the survey of Zhang and Chen [23], language-model explainers [24], [25] mostly treat user "
     "reviews as ground truth; FIRE [26] grounds explanations in feature attributions. On Amazon reviews, "
     "Kabongo and Guigue [8] find BERTScore F1 of 0.81–0.90 but only 4.38–32.88% supported atomic "
     "statements. Text can be checked by atomic-fact verification [27] or sample consistency [28], and "
     "large language models can judge explanations [29]. None uses catalogue attributes as evidence."),
    ("Evaluation practice and positioning",
     "Many neural recommenders were not reproducible or lost to tuned simple baselines [30], sampled "
     "metrics can reverse rankings [31], and the split changes the winner [32]; hence our tuned baselines, "
     "full ranking, and frozen temporal split. We share detect-then-retrieve [1], [11], VBPR [5], and "
     "factuality concerns [8], [26], but combine a photo, a purchase history, and catalogue-checked "
     "explanations, and measure each step reproducibly rather than aiming at a new state of the art."),
]

PROBLEM = (
    "Let U be shoppers, I the catalogue, and D = {(u, i, t)} the implicit-feedback log of user u buying "
    "item i on date t; each item has an optional image x_{i} and attributes A_{i}. (1) *Visual retrieval* "
    "(RQ1): given a cropped consumer query q, rank gallery items to maximize item-level Recall@K. (2) "
    "*Personalized ranking* (RQ2): given the history up to T, rank K distinct items per active user to "
    "maximize MAP@K and Recall@K (K = 10, 20) against next-week purchases Y_{u}. (3) *Explanation "
    "verification* (RQ3): generate an explanation e_{i} from A_{i}, split it into atomic claims C(e_{i}), "
    "and measure the share of claims supported by A_{i}."
)

DATASETS = [
    "**H&M Personalized Fashion Recommendations** [9] (Kaggle 2022 dump; non-commercial academic rules "
    "that prohibit redistribution; anonymized customer hashes, no PII). From 2018-09-20 to 2020-09-22 the "
    "log has 31,788,324 rows, 1,362,281 customers, and 105,542 articles (104,547 purchased): 27,306,439 "
    "unique (u, i) pairs (14.1% repeat-pair share) and 99.9808% sparsity; 442 articles (0.42%) lack images "
    "and 0.39% lack `detail_desc`. No k-core filter is applied, so low-activity users and new items stay.",
    "**DeepFashion consumer-to-shop** [3] (signed non-commercial agreement; consumer photos stay local). "
    "Its item-disjoint test split has 47,434 consumer queries, 11,312 shop gallery images, and 8,471 items "
    "(6,439 with one shop image). DeepFashion2 [4] and STL-Fashion [10] were backups for RQ1; Exact "
    "Street2Shop [2] is related work only (its image host returns 404).",
]

EDA = (
    "Split-dependent statistics use only the training and validation windows; the rows marked † come from "
    "the full log, which includes the test week (0.76% of rows), and no model was tuned on them. The long "
    "tail motivates recency-tuned popularity; repeat purchases motivate a repurchase baseline and allowing "
    "repeated items; the cold-start share motivates k = 1, visual features, and separate cold slices; "
    "missing images require explicit zero-vector fallbacks."
)

EDA_ROWS = [
    ["Property", "Value"],
    ["Tx / user (mean / median / p99)†", "23.33 / 9 / 187"],
    ["Tx / item (mean / median / p99)†", "304.06 / 65 / 3,185"],
    ["Top 1% items' share / items with < 5 tx†", "18.62% / 12.12%"],
    ["Repeat (u, i) transaction share†", "14.1%"],
    ["Catalogue items with 0 train purchases", "2,575"],
    ["Validation rows on items with 0 train tx", "5.2%"],
    ["Validation users unseen in train", "7.5% (5,395 of 72,019)"],
    ["8-week popularity MAP@12 (mean ± std)", "0.00515 ± 0.00206"],
]

PROTOCOL = [
    ("Temporal split (item 1)",
     "Following Meng et al. [32], H&M transactions are split chronologically in "
     "`configs/split_config.json`: train ≤ 2020-09-08 (31,292,772 rows), validation 2020-09-09–15 "
     "(255,241 rows), and test 2020-09-16–22 (240,311 rows)."),
    ("Leakage-free order (item 3)",
     "Splitting comes first; indices, counts, cold-start labels, popularity windows, and hyperparameters use "
     "train only. All v1.0 runs drop the test-week rows while reading the file, so no model code can see "
     "them; an earlier exploratory script did read them (disclosed since v0.2), so the test week is not "
     "called a blind holdout and no test score is reported."),
    ("Cold start",
     "A cold item or user has zero purchases in the fit window (train). In the validation week 5,395 of "
     "72,019 active users (7.49%) are cold, and 8,418 users bought at least one cold item. In RQ2, cold "
     "users get 7-day popularity from ALS, BPR, and VBPR; in the demonstration, the plain visual order."),
    ("Ranking protocol (items 4, 5)",
     "RQ2 ranks the full catalogue (105,542 articles, no negative sampling [31], repurchases allowed) and "
     "uses the Kaggle AP definition at K = 10 and 20; MAP@12 is kept only as the registered selection "
     "metric. With ŷ_{u,r} the r-th recommended item and P_{u}(r) the precision at r,"),
]

EQUATIONS_RANK = [
    "AP@K(u) = (1 / min(|Y_{u}|, K)) Σ_{r=1}^{K} P_{u}(r) 𝟙[ŷ_{u,r} ∈ Y_{u}],",
    "MAP@K = (1 / |U_{eval}|) Σ_{u} AP@K(u),",
    "Recall@K(u) = |L̂(u, K) ∩ Y_{u}| / |Y_{u}|,",
]

PROTOCOL_AFTER = (
    "both macro-averaged over all active users. For RQ1, frozen encoders are scored directly on the "
    "DeepFashion test split with item-level Recall@K, K ∈ {1, 5, 10, 20, 50} (a hit if any shop image of "
    "the item is in the top K)."
)

MISSING_DATA = (
    "Feedback is implicit and MNAR: an unobserved pair is unknown, never a true negative. BPR and VBPR use "
    "unobserved items only as ranking foils, sampled uniformly. The 442 items without images get the zero "
    "vector in VBPR and are left out of the visual index rather than given fabricated embeddings; missing "
    "`detail_desc` falls back to structured fields."
)

def uncertainty(r) -> str:
    n_tests = r.holm_n
    n_comp = n_tests // 4 if n_tests else 0
    return (
        "Every configuration runs with seeds 42–46 and is reported as mean ± sample std (deterministic "
        "models give std = 0). For each RQ2 comparison, per-user AP@K and Recall@K (K = 10, 20) are first "
        "averaged over the seeds; the 95% interval of the mean paired difference comes from 1,000 paired "
        f"bootstrap resamples of the {r.n_users:,} users (seed 42), the p-value from a paired t-test over "
        f"users, and all RQ2 tests ({n_comp} comparisons × 4 metrics = {n_tests}) are Holm-corrected "
        "together. Where both models are stochastic, a paired t-test over the five seed means is a check. "
        "Effect sizes are the relative change and Cohen's d_{z} (mean over standard deviation of the "
        "per-user differences). For RQ1, the exact McNemar test on the discordant queries is Holm-corrected "
        "over its six tests, with the discordant odds ratio as effect size."
    )

ARCH_INTRO = (
    "Fig. 1 shows the pipeline across three workstreams (B: retrieval, A: personalization, C: explanation)."
)

ARCH = [
    ("Detection and visual search (B, RQ1)",
     "Pretrained Grounding DINO [15] crops garments from a photo via a text prompt; multi-box crops are "
     "searched and merged by the maximum score. Frozen CLIP ViT-B/32 [13] and FashionCLIP [12] map crops "
     "and catalogue images to L2-normalized 512-d vectors, searched by cosine similarity with an exact "
     "FAISS `IndexFlatIP` index [16]."),
    ("Visually-aware ranker (A, RQ2)",
     "Following VBPR [5], a user–item score combines collaborative factors with the frozen FashionCLIP "
     "vector v_{i} of the item's catalogue image:"),
]

VBPR_EQ = "x̂_{u,i} = γ_{u}^{⊤}γ_{i} + θ_{u}^{⊤}(E v_{i}),"

VBPR_AFTER = (
    "where γ_{u} and γ_{i} have k_{c} entries, θ_{u} has k_{v}, and E is a k_{v} × 512 projection; unlike "
    "[5], the item bias β_{i} and the visual bias β_{v} are not used. ALS and BPR are the ID-only "
    "references. Parameters Θ are trained with pairwise BPR [18]:"
)

BPR_OBJ = "max_{Θ} Σ_{(u,i,j)} ln σ(x̂_{u,i} − x̂_{u,j}) − λ‖Θ‖^{2},"

BPR_AFTER = (
    "where i is a purchased item and j an unobserved item sampled uniformly, in mini-batches of 4,096 "
    "positives on a GPU; each parameter row moves by the mean of its contributions in the batch. Items "
    "without images have v_{i} = 0, and items never bought in train keep their random initial factors, so "
    "only the visual term can lift them."
)

FIG1_CAPTION = (
    "Fig. 1. End-to-end photo-to-shop architecture. Blue solid boxes mark the components with an offline "
    "evaluation protocol (RQ1–RQ3); the dashed box marks "
    "the demo-only cascade/switching and mixed presentation layer."
)

FIG2_CAPTION = (
    "Fig. 2. Results at a glance. (a) RQ1 Recall@10 on 47,434 DeepFashion queries with 95% bootstrap "
    "intervals; (b) RQ2 MAP@10 on the H&M validation week (orange: best model, blue: proposed VBPR); "
    "(c) RQ3 verifier verdicts per claim, before (v1) and after (v2) the calibration fix and on LLM explanations."
)

CASCADE = (
    "Stage 1 retrieves the top N = 100 visual candidates; Stage 2 re-ranks them by x̂_{u,i} and shows 12; a "
    "user with no fit-window purchase switches to the visual order. A second, deduplicated \u201cvisually "
    "closest\u201d list fills 12 more slots. This mixed layer uses only evaluated component code, but stays "
    "outside offline evaluation because no public data link street photos to H&M customers."
)

EXPLAIN = (
    "An LLM generates e_{i} strictly from catalogue fields (`product_type_name`, `colour_group_name`, "
    "`graphical_appearance_name`, `department_name`, `detail_desc`) with a fixed prompt, for 200 articles "
    "sampled (seed 42) from validation-week purchases. The planned local Qwen3-4B could not be run, so the "
    "generator is Claude (Opus 5.5) answering the same prompt per article; its texts are stored with the run. A rule-based verifier splits e_{i} into atomic "
    "claims [27], labels each supported, unsupported, or not checkable against A_{i}, and drops "
    "unsupported ones [8]; at least 50 explanations are audited by hand. Before the LLM run, the same "
    "pipeline is run with a template generator that copies A_{i}, which turns every unsupported verdict "
    "into a measurable verifier error (Section IV-C)."
)

BASELINES = (
    "Following [30], all models share `fit(train)` / `recommend(user_ids, k)`: Popularity (top-K of the last "
    "W days), Repurchase (the user's distinct past purchases by recency over the full fit history, padded "
    "with W-day popularity), implicit ALS [17] (c_{u,i} = 1 + αr_{u,i}), BPR [18] (learning rate 0.01, "
    "library `implicit` [33]), and VBPR. All allow repeated items and, in v1.0, are fitted on the full "
    "train window. Every model receives the same budget of 20 validation trials (Table II): Popularity and "
    "Repurchase evaluate all 20 windows, larger grids sample 20 combinations with seed 42, and the winner "
    "by validation MAP@12 is refit with seeds 42–46."
)

EDA_NOTE = "†Full log including the test week; all other rows use train/validation only."

SEARCH_NOTE = (
    "Grid = number of combinations; every model gets 20 trials (all 20 windows, or 20 combinations sampled "
    "with seed 42), selected by validation MAP@12 on the full train window. Selected values follow the "
    "order of the search space."
)

SEARCH_ROWS = [
    ["Model", "Search space", "Grid", "Selected"],
    ["Pop. / Rep.", "W ∈ {1–10, 12, 14, 15, 18, 21, 28, 30, 45, 60, 90} days", "20", "W = 14 / 3"],
    ["ALS", "k_{c} {32, 64, 128}, λ {0.01, 0.1, 1}, iter {10, 15, 20}, α {20, 40}", "54",
     "128, 1, 10, 20"],
    ["BPR", "k_{c} {32, 64, 128}, λ {0.001, 0.01, 0.1}, iter {50, 100, 150}", "27", "128, 0.001, 150"],
    ["VBPR", "k_{c} {32, 64}, k_{v} {32, 64}, λ {0.01, 0.1}, lr {0.01, 0.05}, epochs {50, 100}", "32",
     "64, 64, 0.01, 0.01, 100"],
]

N_TESTS_PASSING = 125  # pytest on v1.1-integration (v1.0 + RQ3 + demo UI), 21 Dec 2026; 1 skipped (implicit)


def repro(r) -> str:
    tests = f"`pytest`, {N_TESTS_PASSING} passing" if N_TESTS_PASSING else "`pytest`"
    return (
        f"Code, unit tests ({tests}), dependency versions (`requirements.txt`), the frozen "
        "`configs/split_config.json`, the VBPR grid (`configs/vbpr_grid.json`, written before the first VBPR "
        "fit), and the run scripts are in the public repository (zeyekey/2627RS, branch `v1.0`). Every "
        "run writes its "
        "configuration, seed, data window, metrics, and per-user AP@K and Recall@K; the RQ2 tuning and "
        "ablation outputs, the significance file, and the RQ1 result files are in the supplementary material."
    )

CREDIT = (
    "**Zeynep Kurt:** Conceptualization, Methodology, Software (repository setup, RQ2 baselines, VBPR, "
    "ablation and significance scripts, demonstration cascade), Formal analysis and Investigation (RQ2 "
    "experiments), Visualization, Writing – original draft, Writing – review & editing. **Zeynep Alara "
    "Taş:** Conceptualization, Data Curation, Investigation (H&M EDA, DeepFashion ingestion, RQ1 "
    "experiments, H&M catalogue image vectors), Formal analysis (RQ1), Software (RQ1 retrieval and detector "
    "pipeline, photo-to-candidates search), Writing – original draft, Writing – review & editing. **Pariya "
    "Jahanbakhsh:** Conceptualization, Methodology (architecture and team plan), Software (temporal split "
    "exploration, RQ3 pipeline, local demonstration interface), Writing – original draft, Writing – review "
    "& editing. Workstreams: A: "
    "Zeynep Kurt (RQ2); B: Zeynep Alara Taş (RQ1); C: Pariya Jahanbakhsh (RQ3)."
)

AI_STATEMENT = (
    "Drafting and programming tools were used under author supervision (v0.2: Gemini, Claude, Cursor; "
    "v0.3: Grok Bot and Claude; v1.0: Grok Build for the VBPR, ablation and significance code and runs and "
    "the first draft of the v1.0 text and revision log; Claude for the H&M image-vector notebook and the "
    "photo-to-candidates helpers, the merge of the RQ3 code, the verifier fix, the vector figures and tables). "
    "In RQ3, Claude is also part of the experiment: it wrote the 200 explanations as the generator and "
    "proposed the audit labels, which the authors are checking. Every reported number is read by script from the run outputs (RQ2) or "
    "the RQ1 result files in the supplementary material. Methodological choices, citations, and claims "
    "were checked by the authors, who remain responsible for the submitted text. Session notes are in the "
    "AI log in the supplementary material."
)

REFERENCES = [
    "R. Shiau et al., “Shop the look: Building a large scale visual shopping system at Pinterest,” in Proc. 26th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD), 2020, doi: 10.1145/3394486.3403372.",
    "M. H. Kiapour, X. Han, S. Lazebnik, A. C. Berg, and T. L. Berg, “Where to buy it: Matching street clothing photos in online shops,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2015.",
    "Z. Liu, P. Luo, S. Qiu, X. Wang, and X. Tang, “DeepFashion: Powering robust clothes recognition and retrieval with rich annotations,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016.",
    "Y. Ge, R. Zhang, X. Wang, X. Tang, and P. Luo, “DeepFashion2: A versatile benchmark for detection, pose estimation, segmentation and re-identification of clothing images,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2019, pp. 5337–5345.",
    "R. He and J. McAuley, “VBPR: Visual Bayesian personalized ranking from implicit feedback,” in Proc. AAAI Conf. Artif. Intell., 2016.",
    "senkin13 and 30CrMnSiA, “H&M personalized fashion recommendations: 1st place solution,” Kaggle competition write-up (not peer-reviewed), 2022. [Online]. Available: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/writeups/senkin13-30crmnsia-1st-place-solution",
    "Y. Deldjoo, F. Nazary, A. Ramisa, J. McAuley, G. Pellegrini, A. Bellogín, and T. Di Noia, “A review of modern fashion recommender systems,” ACM Comput. Surv., vol. 56, no. 4, 2024.",
    "B. Kabongo and V. Guigue, “On the factual consistency of text-based explainable recommendation models,” arXiv:2512.24366, Dec. 2025 (preprint).",
    "C. García Ling et al., “H&M Personalized Fashion Recommendations,” Kaggle, 2022. [Online]. Available: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations",
    "W.-C. Kang, E. Kim, J. Leskovec, C. Rosenberg, and J. McAuley, “Complete the look: Scene-based complementary product recommendation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2019.",
    "M. Kucer and N. Murray, “A detect-then-retrieve model for multi-domain fashion item retrieval,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), 2019.",
    "P. J. Chia et al., “Contrastive language and vision learning of general fashion concepts,” Sci. Rep., vol. 12, Art. no. 18958, 2022, doi: 10.1038/s41598-022-23052-9.",
    "A. Radford et al., “Learning transferable visual models from natural language supervision,” in Proc. Int. Conf. Mach. Learn. (ICML), 2021.",
    "G. Cartella, A. Baldrati, D. Morelli, M. Cornia, M. Bertini, and R. Cucchiara, “OpenFashionCLIP: Vision-and-language contrastive learning with open-source fashion data,” in Proc. Int. Conf. Image Anal. Process. (ICIAP), 2023.",
    "S. Liu et al., “Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection,” in Proc. Eur. Conf. Comput. Vis. (ECCV), LNCS, vol. 15105, 2024, doi: 10.1007/978-3-031-72970-6_3.",
    "J. Johnson, M. Douze, and H. Jégou, “Billion-scale similarity search with GPUs,” IEEE Trans. Big Data, vol. 7, no. 3, pp. 535–547, 2021.",
    "Y. Hu, Y. Koren, and C. Volinsky, “Collaborative filtering for implicit feedback datasets,” in Proc. IEEE Int. Conf. Data Min. (ICDM), 2008.",
    "S. Rendle, C. Freudenthaler, Z. Gantner, and L. Schmidt-Thieme, “BPR: Bayesian personalized ranking from implicit feedback,” in Proc. Conf. Uncertainty Artif. Intell. (UAI), 2009.",
    "Q. Liu, S. Wu, and L. Wang, “DeepStyle: Learning user preferences for visual recommendation,” in Proc. 40th Int. ACM SIGIR Conf. Res. Develop. Inf. Retr., 2017, doi: 10.1145/3077136.3080658.",
    "M. Kula, “Metadata embeddings for user and item cold-start recommendations,” in Proc. 2nd Workshop New Trends Content-Based Recommender Syst. (CBRecSys), 2015.",
    "P. Covington, J. Adams, and E. Sargin, “Deep neural networks for YouTube recommendations,” in Proc. 10th ACM Conf. Recommender Syst. (RecSys), 2016.",
    "Y. Ding et al., “CFALR: Collaborative filtering-augmented large language model for personalized fashion outfit recommendation,” arXiv:2606.13001, Jun. 2026 (preprint).",
    "Y. Zhang and X. Chen, “Explainable recommendation: A survey and new perspectives,” Found. Trends Inf. Retr., vol. 14, no. 1, pp. 1–101, 2020.",
    "L. Li, Y. Zhang, and L. Chen, “Personalized prompt learning for explainable recommendation,” ACM Trans. Inf. Syst., vol. 41, no. 4, 2023.",
    "Y. Luo, M. Cheng, H. Zhang, J. Lu, Q. Liu, and E. Chen, “Unlocking the potential of large language models for explainable recommendations,” arXiv:2312.15661, 2023 (preprint).",
    "S. M. F. Sani, A. Meskin, M. Amanlou, and H. R. Rabiee, “FIRE: Faithful interpretable recommendation explanations,” arXiv:2508.05225, 2025 (preprint).",
    "S. Min et al., “FActScore: Fine-grained atomic evaluation of factual precision in long form text generation,” in Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP), 2023.",
    "P. Manakul, A. Liusie, and M. J. F. Gales, “SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models,” in Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP), 2023.",
    "X. Zhang et al., “Large language models as evaluators for recommendation explanations,” in Proc. 18th ACM Conf. Recommender Syst. (RecSys), 2024.",
    "M. Ferrari Dacrema, P. Cremonesi, and D. Jannach, “Are we really making much progress? A worrying analysis of recent neural recommendation approaches,” in Proc. 13th ACM Conf. Recommender Syst. (RecSys), 2019.",
    "W. Krichene and S. Rendle, “On sampled metrics for item recommendation,” in Proc. 26th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD), 2020, doi: 10.1145/3394486.3403226.",
    "Z. Meng, R. McCreadie, C. Macdonald, and I. Ounis, “Exploring data splitting strategies for the evaluation of recommendation models,” in Proc. 14th ACM Conf. Recommender Syst. (RecSys), 2020.",
    "B. Frederickson, “implicit: Fast Python collaborative filtering for implicit datasets,” software, v0.7.3. [Online]. Available: https://github.com/benfred/implicit",
]

from report_v10_results import *  # noqa: E402,F403
