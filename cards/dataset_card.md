# Dataset card

## H&M Personalized Fashion Recommendations (RQ2, RQ3, demo)

| | |
|---|---|
| Source | Kaggle competition of the same name; every member downloads it with their own account after accepting the rules |
| Content | 31,788,324 purchases, 2018-09-20 to 2020-09-22; 1,362,281 customers with a purchase; 105,542 catalogue articles with text attributes; 442 articles without an image |
| Unit | One row = one article bought by one customer on one day. 14.1% of the rows repeat an earlier customer–article pair |
| Split (time) | Train up to 2020-09-08: 31,292,772 rows. Validation 2020-09-09 to 09-15: 255,241 rows, 72,019 customers. Test 2020-09-16 to 09-22: 240,311 rows, not used for any reported number |
| Cold start | 5,395 validation customers (7.5%) have no train purchase. 5.2% of the validation rows are articles never sold in train |
| New articles | 70,127 of the 72,019 validation customers buy at least one article they had not bought before; 96.07% of the customer–article pairs of that week are new |
| Missing data | Only purchases are seen. An article that was not bought is unknown, not disliked (missing not at random). Returns, stock and exposure are not in the data |
| Known bias | Sales are concentrated: the top 1% of articles take 18.6% of the purchases. One retailer, one two-year period, and one validation week |
| Personal data | Customer ids are pseudonymous hashes. No id, purchase row or image is in this package; per-user result files hold scores in a fixed order without ids |
| Terms | Non-commercial and academic use; no redistribution. The package holds only code that reads the data and aggregate results |

## DeepFashion Consumer-to-Shop (RQ1)

| | |
|---|---|
| Source | MMLab, CUHK; released after a signed agreement |
| Used part | Test split: 47,434 consumer photos, 11,312 shop images, 8,471 items. No model is trained, so train and validation parts are not used |
| Labels | Item identity and one ground-truth garment box per image |
| Known bias | Shop images show one garment on a plain background; some boxes are badly placed. Results do not transfer directly to H&M, which has no street photos |
| Terms | Non-commercial research; no copying or distribution. Not in this package |

## Derived data

| | |
|---|---|
| Catalogue vectors | 105,100 H&M images encoded once with frozen CLIP and FashionCLIP (512 values, float16). Rebuilt with `code/notebooks/hm_item_vectors_kaggle.ipynb` |
| RQ3 texts | 200 short descriptions of catalogue articles, written by Claude from `configs/rq3_prompt.txt`; 147 claims of 50 texts carry audit labels, proposed by Claude and reviewed by the authors (the notes in `audit_filled.csv` date from the proposal) |
| Street photos | Team members' own photos, used only for the demonstration, not distributed |
