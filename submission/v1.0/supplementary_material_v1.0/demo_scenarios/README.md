# Table X source (example output of the demonstration cascade)

`20260710_204706_fashionclip_table_vbpr.json` / `.md` are the output of
`scripts/demo_scenarios.py table` and the input of
`scripts/build_report_v10.py --scenario-table`. They hold product type and colour per rank and
short profile lines; no customer id, article id, or image.

How they were made (27 Dec 2026, one team member's laptop, `11_senaryolar.bat`):

1. `scripts/demo_scenarios.py select`: one shopper per template in `configs/demo_scenarios.json`,
   from fit-window purchases only (t_dat ≤ 2020-09-08); a typical match per template (purchase
   count nearest the median of the matching customers, then share nearest the median share,
   then smallest id).
2. `scripts/hybrid_demo.py --model vbpr --params-from configs/demo_tuned_params.json`: VBPR fitted
   on the full fit window with the selected settings; the 100 FashionCLIP candidates of one street
   photo (`20260710_204706`, the team member's own photo, not included) re-ranked per shopper.
3. `scripts/demo_scenarios.py table`: the shopper with no fit-window purchase sees the visual
   order (Section III-E), so that column is the "Visual only" column.

The selected customer ids (`scenario_users.json`) and the per-user cascade files stay on that
laptop and are not part of the repository or this material.
