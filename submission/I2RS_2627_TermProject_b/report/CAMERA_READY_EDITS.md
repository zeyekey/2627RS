# Camera-ready edits for v0.2 PDF/TeX (P1–P12 approved 6 Dec 2026)

Apply these edits in the `.tex` source, then recompile PDF. The draft PDF in this folder still contains blue `[P#]` and `[TEAM: …]` markers.

## 1. Delete every `[P1]` … `[P12]` marker (keep the surrounding sentence)

Approved meanings (already in the prose):

| Tag | Decision |
|-----|----------|
| P1 | No k-core (k=1) |
| P2 | Cold = 0 purchases in fit window; MAP overall/cold/warm |
| P3 | Cascade N=100→12; cold users → visual order; demo only |
| P4 | `filter_already_liked_items=False` |
| P5 | RQ1: 47,434 queries / 11,312 gallery; item-level; K∈{1,5,10,20,50}; GT + detector crops |
| P6 | Paired bootstrap 1,000 + 8-week popularity std |
| P7 | Equal budget 20; seed-42 sample when grid > 20 |
| P8 | Second “visually closest” list, deduped vs main, filled to 12 |
| P9 | 442 imageless articles out of FAISS; `vi=0` in visual ranker |
| P10 | FAISS IndexFlatIP |
| P11 | CLIP ViT-B/32 and FashionCLIP, 512-d |
| P12 | RQ3: 200 test-week items, seed 42; five catalogue fields only |

## 2. Replace `[TEAM: …]` notes

| Find | Replace with |
|------|----------------|
| `[TEAM: okundu mu?]` (all) | *(delete; team confirms citations were read for methodology use)* |
| `[TEAM: Add 1–2 sentences interpreting what these EDA patterns imply for expected visual gains on cold vs. warm items in RQ2.]` | See paste block **EDA interpretation** below. |
| `[TEAM: finalize prompts and multi-garment rule]` | `Prompts are garment type words (e.g., “dress”, “jacket”); if several boxes are returned, each crop is searched and lists are merged by max visual score pending the demo UI choice.` |
| `[TEAM: confirm exact visual term and primary baseline]` | `The primary ID-only references are ALS and BPR; the visual term follows (4) with FashionCLIP vi. Exact (kc, kv, λ, lr) remain in the equal 20-trial budget (Table IV).` |
| `[TEAM: 20-trial budget; specify kc, kv, λ, lr]` | `Same budget of 20 validation trials as ALS/BPR; grid over kc, kv ∈ {32,64}, λ ∈ {0.01,0.1}, and learning rate ∈ {0.01,0.05} (seed-42 sample if larger).` |
| `[TEAM: specify LLM and prompt]` | `LLM and prompt text will be fixed before RQ3 runs and recorded in the run log; generation is constrained to the five catalogue fields in P12.` |
| `[TEAM: specify verifier type and manual audit sample size]` | `Rule-based attribute matching first, with an LLM-assist option; a hand-labelled audit set of at least 50 explanations will estimate verifier error.` |
| `[TEAM: Verify v0.2 CRediT roles and finalize Workstream B/C owners.]` | Use the **CRediT** block in `credit_and_ai_statements.md`. |

### EDA interpretation (paste into III.C)

> The long tail and the non-trivial share of validation purchases on items with zero or few train interactions imply that ID-only collaborative models will under-serve cold items; a visual term is therefore most likely to help on the cold slice rather than on head items already well covered by popularity and repurchase. Weekly MAP volatility further cautions against reading a single test week as definitive without the planned bootstrap and multi-week context.

## 3. Insert new subsection after III.F (or at end of III.E)

Paste the English text from `III_alternatives_not_used.md` (keeps Section III ≤ ~3 pages if one sentence elsewhere is tightened).

## 4. Page budget

After edits: whole report ≤ 8 pages; Section III ≤ 3 pages; AI statement remains one short paragraph.
