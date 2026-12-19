# Irregular names investigation

Analysis of unusual name forms in the WebTrees `wt_name` table (2026-12-14). It decided the
name-parsing rules of the library (`genealogie_acadienne.commun.noms` and `commun.variantes`,
library commits `dceacf0`..`1836c3d`). Every known data problem is catalogued in the library's
`documents/problemes_donnees.md`; findings about the data are in `docs/DATASET_NOTES.md`. To be cleaned up at hand-off.

- `find_irregular_names.py`: categorises every name (trees in `ARBRES_IGNORES` excluded):
  number of names, share, trees, and how many the library functions (`tokens_prenoms`,
  `alias_dit`, `cles_noms_famille`) get wrong. Writes `output/report.md`,
  `output/category_counts.csv`, `output/examples_<category>.csv`,
  `output/uncategorised_punctuation.csv` and the "à" chain lists.
- `mine_nicknames.py`: mines given-name variant candidates (dit nicknames, "dit X ou Y",
  parentheses in the given name). Writes `output/nickname_candidates.csv`.
- `blocking_stats.py`: blocking-key statistics (keys per person, block sizes, pairs).
- `PROPOSED_RULES.md`: one rule per category, ordered by impact, with a status table at the
  top. All rules are implemented except rule 10 (extra words after the surname), which was
  not approved.

Run from the project root (about 15 s each, small memory; reads `../data/parquet`):

    uv run python investigations/irregular_names/find_irregular_names.py
    uv run python investigations/irregular_names/mine_nicknames.py
    uv run python investigations/irregular_names/blocking_stats.py after

## Results in git, and what stays local

Only count tables are committed (no names): `category_counts.csv` (after the new rules),
`category_counts_before.csv`, `before_after.csv`, `blocking_stats_before.json`,
`blocking_stats_after.json`. The "before" files were measured with the library before
`dceacf0` and cannot be regenerated with the current pin.

Everything else in `output/` lists **real names** from the genealogy data. It is gitignored:
never commit or share it.

Note: `nickname_candidates.csv`, column `deja_meme_groupe`, is computed with the current
`GROUPES_PRENOMS` (after the nickname additions).
