# Photo-to-Shop Team Handoff - RQ3 and v0.3

Updated after E3. This note records the code state and next actions for the team. It does not report a real-data experiment.

## Completed milestones

The RQ3 implementation is on branch `rq3-explanations`:

| Milestone | Commit | Contents |
|---|---|---|
| E1 | `00fa463` | Catalogue evidence loader and evaluation-period article sampler |
| E1.1 | `8cc0825` | Sampling/evidence review fixes |
| E2 | `c1e72ea` | Prompt template, deterministic template generator, injected-client interface, prompt provenance |
| E3 | `f7c7a07` | Atomic claim splitter, rule-based verifier, example synonym YAML, synthetic tests |

E3 splits sentences and coordinated attribute phrases into stable claim IDs. The verifier returns `supported`, `unsupported`, or `not_checkable`; it removes unsupported claims and preserves all verdicts. The four extra catalogue fields are controlled by a Boolean option and default to off. The synonym file is intentionally only a small `EXAMPLES ONLY` scaffold.

## Verification and how to run

The latest full test run was **48 passed, 1 skipped**. The skipped ALS integration test requires `implicit`; the current Python environment does not have it installed. The suite uses synthetic fixtures and does not validate behavior on the H&M catalogue or real model outputs.

From the repository root on Windows:

```powershell
cd D:\irs_proje\2627RS
python -m pytest -q
python -c "from src.explain.claims import split_claims; print(split_claims('A black dress with a floral pattern.', 'demo'))"
```

No H&M or DeepFashion files are currently in the repository checkout. Put accepted datasets under local `data/`; never commit data, images, credentials, run outputs, or generated LLM text.

## RQ3 next steps

1. Add `scripts/rq3_catalogue_values.py`. It reads `articles.csv` and writes value/count CSVs for `product_type_name`, `colour_group_name`, `graphical_appearance_name`, and `department_name` under `outputs/rq3/`. The outputs stay local and ignored by Git.
2. The team replaces the example entries in `configs/rq3_synonyms.yaml` with the agreed table; do not grow the table by guessing.
3. Implement E4: supported-claim-share metric, audit-sheet generation for at least 50 explanations using seed 42, and human-label precision/recall/agreement. Report support share with and without `not_checkable` in the denominator; do not choose a headline. The post-verification headline must use human labels, while verifier-judged share is reported separately as circular.
4. Add `scripts/run_rq3.py` with `--dry-run`, `--note` (default empty), configurable sample unit and extra-field option, run provenance, and output files only under `outputs/`. It must reject test-period access without `--final` before opening the relevant period data.
5. Complete E6.1 in `src/explain/pipeline.py`: `explain_items(...)` returns before/after text, claims, verdicts, and clearly labels unverified text.
6. For E6.2, write only a proposal at `docs/rq1_result_schema.md`, then ask workstream B to confirm it. Do not implement the collector against RQ1 until that confirmation.
7. E5 remains blocked until the project owner supplies provider, model, temperature, and request budget. Do not select a provider or put keys in files.

## RQ1 and RQ2 still needed for the project

- RQ1 currently has annotation readers, split statistics, and image-path helpers. It does not have the CLIP/FashionCLIP embedding, full-gallery FAISS retrieval, or item-level Recall@10/@20 evaluation pipeline. Dataset access and compatible vision/FAISS dependencies must be arranged first.
- RQ2 has popularity, repurchase, ALS, and BPR baselines. It has no VBPR visual-factor model and the current runner reports `@12`, while v0.3 asks for `@10` and `@20` plus beyond-accuracy measures. Preserve the protected model/runner files; add a separate implementation/runner unless the team explicitly changes that restriction.
- The current baseline runner and split explorer materialize or print information about the H&M test split even without `--final`. Do not use them for development under the validation-only rule. Build a validation-only entry point that does not process or log test-week rows.
- Clarify whether the five-seed requirement applies to every hyperparameter trial or only each selected model configuration; the compute budget differs substantially.

## Holdout and report notes

An earlier exploratory workflow accessed the reserved H&M test interval. No test-week score is reproduced here. Keep that interval blocked from further work; the team must decide whether to designate a later untouched period for final evaluation or disclose the existing interval as no longer blind.

The v0.3 Sections IV-V draft is an editable HTML insert, not a final PDF. The v0.2 PDF already uses eight pages including statements and references, so the insert must be merged by shortening earlier sections. The report draft, revision log, AI log, and integration notes are in `submission/I2RS_2627_TermProject_b/`.
