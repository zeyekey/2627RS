# CRediT and AI usage statements (v0.2 camera-ready)

Replace the draft CRediT paragraph and add the AI statement at the end of the report (before or after references per course template).

## CRediT author contribution statement

**Zeynep Kurt:** Conceptualization; Methodology; Software (repository layout, frozen split consumers, RQ2 baselines: popularity, repurchase, ALS, BPR; metrics integration); Writing – original draft; Writing – review and editing. **Workstream A** owner (personalization / RQ2).

**Zeynep Alara Taş:** Conceptualization; Data curation; Investigation (H&M exploratory analysis, DeepFashion ingestion and split statistics); Software (`src/data/deepfashion.py`, dataset documentation); Writing – original draft (Section III methodology); Writing – review and editing. **Workstream B** owner (retrieval / RQ1).

**Pariya Jahanbakhsh:** Conceptualization; Methodology (architecture and team plan); Software (temporal split exploration supporting the frozen protocol); Writing – original draft; Writing – review and editing. **Workstream C** owner (evaluation scaffolding already in-repo; RQ3 explanation and verification lead).

## AI usage statement (short, for the report body)

Parts of this manuscript were prepared with assistance from large language model tools (Google Gemini, Anthropic Claude, and Cursor’s coding assistant). The tools were used for drafting and editing Section III, structuring the revision log, and implementing repository code under human direction. All methodological decisions (P1–P12), citations, and factual claims were reviewed and approved by the authors. The authors remain responsible for the scientific content. A detailed session log appears in the supplementary material.

## Workstream table (optional footnote / plan alignment)

| Stream | Owner | Delivers |
|--------|--------|----------|
| A | Zeynep Kurt | Split config, RQ2 baselines → visual term, personal scores |
| B | Zeynep Alara Taş | Detection, embeddings, FAISS, RQ1 Recall@K |
| C | Pariya Jahanbakhsh | Metrics/run logs, RQ3 explanations + claim support tables |
