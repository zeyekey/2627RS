# Demonstration

A local web page: choose a photo, find the visually closest H&M articles with FashionCLIP, re-rank them with the shopper's purchase history, and show short product texts whose claims were checked against the catalogue.

```
cd code
python scripts/run_demo_ui.py --data data --vectors data/hm_vectors/hm_vectors
```

The page opens at http://127.0.0.1:8501 and nothing leaves the computer. It needs `articles.csv`, `transactions_train.csv`, the article images and the vectors (see `data/README.md`). The FashionCLIP weights (0.6 GB) are downloaded on first use.

1. **Choose a photo**: upload one or take a catalogue sample.
2. **Visual retrieval**: "FashionCLIP · full catalogue" is the encoder evaluated in RQ1.
3. **Shopper profile**: two returning shoppers and a new shopper, all anonymous.
4. **Ranking strategy**: "Personal re-ranking" sorts the 100 closest articles by the personal score; "Weighted scores" mixes both scores.

**The mixed hybrid.** The personal score comes from the VBPR model evaluated in RQ2. It is read from `outputs/rq2_v11_84d/demo_scores.npz`, which `run_rq2_v11.py --window 84d --stage vbpr --demo-users <profiles.json>` writes. Without that file the page falls back to the repurchase model, and the badge above the results names the model in use. A new shopper keeps the visual order.

For a returning shopper the page shows two lists side by side: "For this shopper", the 12 best of the 100 matches by personal score, and "Visually closest", the 12 best matches to the photo that the first list does not show, numbered by their visual rank. "Visual only" and the new shopper have one list of 12 in visual order.

The combination of photo search and personal ranking has no offline score, because no public data set links street photos to purchases. Its two parts are evaluated separately in RQ1 and RQ2.
