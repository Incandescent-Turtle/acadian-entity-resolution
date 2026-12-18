# Pair lists

Identifiers and tags only: no names, no dates, no places, no free-text notes. A person is
`(tree id, GEDCOM xref)` as in the WebTrees database, so these lists can be checked against the
database by someone who has it and tell nobody else anything about the people. Written by
`scripts/export_pair_lists.py` from files that are not committed (`data/`, `results/`).

| File | Content |
| --- | --- |
| `rq2_labelled_pairs.csv` | The 190 hand-labelled RQ2 pairs: `pair_id`, both people's `tree_*` and `id_*`, `label` (`match` / `not_match` / `unsure`), `family_decisive` (the labeller's rough judgement that a relative, spouse included, settled it), `source`, `other_sources`, `same_tree`, `name_relation`. Design in [RQ2.md](../docs/RQ2.md). |
| `census_pairs_min4.csv` | Whole-database census of the old method with name variants: every pair with at least 4 of its 7 criteria. `n_variants` / `n_exact` count criteria hit with and without variants (`n_own` own facts, `n_family` relatives' names), `kin_distance`, `name_clash` and `year_gap` are the tags that keep relatives from passing as duplicates, `criteria` lists the criteria hit. Details in [PROGRESS.md](../docs/PROGRESS.md), item 13. |
