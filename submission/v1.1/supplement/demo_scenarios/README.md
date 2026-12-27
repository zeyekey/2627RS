# Table X source (example output of the demonstration cascade)

`photo2_fashionclip_table_vbpr.json` / `.md` are the output of `scripts/demo_scenarios.py table` and the input of
`scripts/build_report_v10.py --scenario-table`. They hold product type and colour per rank and short profile lines;
no customer id, article id or image. The table is an illustration, not an evaluated result.

How it was made (27 December 2026, on a team member's laptop):

1. `scripts/demo_scenarios.py select`: one shopper per template in `configs/demo_scenarios.json`, from purchases up to
   2020-09-08 only; a typical match per template (purchase count nearest the median of the matching customers, then
   share nearest the median share, then smallest id).
2. The 100 FashionCLIP candidates of one street photo of the team (photo 2, not included; the detector found jeans and
   a blouse, both crops were searched) were re-ranked per shopper. The personal scores come from the seed-42 VBPR of
   the full-window run of the report (`scripts/run_rq2_v11.py --window full --stage vbpr --demo-users <users.json>`),
   not from a separate fit. The full window is used because the dress buyer and the repeat buyer bought nothing in
   the last 84 days.
3. `scripts/demo_scenarios.py table`: the shopper with no purchase sees the visual order, so that column is the
   "Visual only" column.

Tables were built for two photos; this one is shown because its candidates vary more (the other gave almost only black
trousers). The v1.0 table used another photo and the v1.0 model, so the two tables cannot be compared.

The selected customer ids, the candidate lists and the per-shopper score files stay on that laptop.
