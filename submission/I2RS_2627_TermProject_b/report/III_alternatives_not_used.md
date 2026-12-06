# III.H Alternatives Considered and Not Used

*(Paste into Section III after Baselines / before Reproducibility, or as the last methodology subsection. Remove this heading level as needed for IEEE style.)*

Several common alternatives were considered and rejected so that the evaluation remains leakage-free, comparable across models, and matched to the research questions.

**Filtering and negatives.** We do not apply k-core or other activity filters (k = 1): removing low-activity users or rare items would shrink the cold-start mass that RQ2 is meant to measure. We likewise do not evaluate ranking with sampled negatives or sampled softmax; full-catalogue MAP@12 and Recall@12 follow the protocol of Krichene and Rendle and match the H&M competition metric definition.

**Data and scope.** Exact Street2Shop is not used as an RQ1 gallery because its official image host returns 404; it remains related work only. Complementary outfit suggestion (Complete the Look) is out of scope: it needs outfit-compatibility data and a separate protocol. We do not fine-tune CLIP/FashionCLIP or train a new collaborative backbone; the project compares frozen encoders and standard implicit rankers under equal tuning budgets.

**Hybrid evaluation and indexing.** The cascade-plus-mixed presentation layer is not scored offline end-to-end: no public dataset links a street photograph to an H&M customer, so the demo only composes lists from already evaluated components. Approximate FAISS indexes (e.g., IVF) are unnecessary at about 105K catalogue vectors; IndexFlatIP keeps recall exact. Articles without images (442) are omitted from the visual index rather than filled with fabricated embeddings; the visual ranker uses a zero vector for those IDs when a visual term is present.
