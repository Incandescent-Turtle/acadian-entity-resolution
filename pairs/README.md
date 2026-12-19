# Pair lists

Identifiers and tags only: no names, no dates, no places, no free-text notes. A person is
`(tree id, GEDCOM xref)` as in the WebTrees database, so these lists can be checked against the
database by someone who has it and tell nobody else anything about the people. Written by
`scripts/export_pair_lists.py` from files that are not committed (`data/`, `results/`).

| File | Content |
| --- | --- |
| `rq2_labelled_pairs.csv` | The 190 hand-labelled RQ2 pairs: `pair_id`, both people's `tree_*` and `id_*`, `label` (`match` / `not_match` / `unsure`), `family_decisive` (the labeller's rough judgement that a relative, spouse included, settled it), `source`, `other_sources`, `same_tree`, `name_relation`. Design in [RQ2.md](../docs/RQ2.md). |
| `rq2_batch2_labelled_pairs.csv` | The 200 hand-labelled RQ2 batch-2 pairs (`p0191` onwards), same columns as `rq2_labelled_pairs.csv`; batch-2 sources are tagged `b2_*`. Design in [RQ2.md](../docs/RQ2.md). |
| `census_pairs_min4.csv` | Whole-database census of the old method with name variants: every pair with at least 4 of its 7 criteria. `n_variants` / `n_exact` count criteria hit with and without variants (`n_own` own facts, `n_family` relatives' names), `kin_distance`, `name_clash` and `year_gap` are the tags that keep relatives from passing as duplicates, `criteria` lists the criteria hit. Method: [RQ2.md](../docs/RQ2.md), whole-database pair census. |
| `rq1_per_query.csv` | The target's rank for every RQ1 method and query (depth 1, 13 methods × 1,800 queries, tiers t0–t5 and m1–m3): `method`, `tier`, `query_tree`, `query_id` (the clone), `target_tree`, `target_id` (the original), `n_candidates`, `rank` (empty when blocking left the target out of the list), `perturbation_kind`. Written by `scripts/export_rq1_per_query.py` from `results/rq1_webtrees/rq1/per_query.csv`, which is not committed. Dropped: the `perturbation` column, free text that can hold real given names (for example a dit name used as a given name); `perturbation_kind` replaces it with a category from a fixed vocabulary. Design in [RQ1.md](../docs/RQ1.md). |
