# Data model

How `genealogie_acadienne`'s `Personne` maps onto our graph and features, and what
we **assume** versus what is **confirmed**. The assumptions below were checked against the
offline export on 2026-11-26 with `scripts/audit_real_data.py` (report in
`results/audit/audit.md`, not committed); the facts found are in `DATASET_NOTES.md`.

Legend:
- **Confirmed**: read in the library code (`genealogie_acadienne`, `package-module`) or its
  documented statistics.
- **Assumed**: a guess about the real data, to check once we have access.
- **Refuted**: an assumption the audit showed to be wrong.
- **Synthetic**: a property our generator imposes, which the real data may not share.

## Source: WebTrees tables read by the library

| Table | Used for | Status |
| --- | --- | --- |
| `wt_individuals` (`i_id`, `i_file`, `i_sex`, `i_gedcom`) | person, sex, raw GEDCOM (full dates, places) | confirmed (queries in `donnees/personnes.py`) |
| `wt_name` (`n_id`, `n_file`, `n_num`, `n_type`, `n_full`, `n_givn`, `n_surn`) | names; first `NAME` by `n_num` is the main name | confirmed |
| `wt_families` (`f_id`, `f_husb`, `f_wife`, `f_gedcom`) | couples, marriage place/date text | confirmed |
| `wt_link` (`l_type` FAMC / FAMS / CHIL) | parent/child/spouse links | confirmed |
| `wt_dates` (`d_fact`, `d_year`) | years of BIRT, BAPM, CHR, DEAT, BURI, MARR | confirmed |
| `wt_gedcom` | tree names; `FAMILLES.ACADIENNES`, `BABIN_TEST`, `MY_PROJECT` are skipped | confirmed |

We read these tables from the offline Parquet export (`../data/parquet/`, from the
`webtree-testing.sql` dump) through an in-memory SQLite copy, with the same SQL as on
MariaDB. **Confirmed (2026-11-26)** that the two agree: on the export, the library's
`genealogie-apparier` reproduces the 29,980 pairs of the `person_comparisons` table made
earlier on MariaDB (same pairs, same values), and `genealogie-statistiques` reproduces
`rapports/statistiques.md`. SQLite compares text with case sensitivity where MariaDB
usually ignores case; WebTrees codes (`NAME`, `FAMC`...) and xrefs are stored consistently. Snapshot (2026-11-26, with HANKINSON ignored as well): 140,045 people in 65 trees after
skipping 9,508 in the ignored trees.

Statistics in the library's notes: 149,553 individuals and 149,594 name records; about
12,000 names shared by more than one person (316 Marie LeBlanc in 42 trees); CHR
appears about 4 times. These are **confirmed** (recorded by the user).

## `Personne` (library model) → our use

| Field | Content | Our use | Status |
| --- | --- | --- | --- |
| `tree_id`, `person_id` | `gedcom_id`, xref | node key `(tree_id, person_id)` | confirmed |
| `nom_complet`, `nom_norm` | main name, normalised | name features, candidates, exact-name pool | confirmed |
| `prenoms`, `nom_famille` | `n_givn`, `n_surn` (`@P.N.`/`@N.M.` → empty) | given-name and surname keys | confirmed fields; **assumed** that `n_givn`/`n_surn` are filled consistently |
| `noms_alternatifs` | other `wt_name` rows (`_AKA`, `_MARNM`, extra `NAME`) | extra candidate keys, record text | confirmed fields; in the real data only extra `NAME` rows, for 28 people (audit) |
| `sexe` | `M`/`F`/`U` | feature; candidates with opposite known sex are excluded | confirmed |
| `faits` | year per BIRT, BAPM, CHR, DEAT, BURI | year features, `comparer` | confirmed |
| `dates`, `lieux` | GEDCOM date text and place per fact, from `i_gedcom` | date shifts (tier 2), place features, RQ2 facts | confirmed parser (99.7% of dates parse); places are sparse: birth 28%, baptism 21%, marriage 32% (audit) |
| `mariages` | year, spouse name, `conjoint_id`, date text, place | marriage-year feature, spouse links, RQ2 facts | confirmed |
| `parents`, `enfants`, `conjoints` | `Proche`: name, birth year, `person_id` | **typed edges** (`child_of`, `parent_of`, `spouse_of`) | confirmed |

## Graph

- **Nodes:** one per `Personne`.
- **Edges:** from `genealogie_acadienne.commun.voisinage.tous_les_liens`, typed, always in both
  directions:
  - `parent_of` (parent → child) and its inverse `child_of`;
  - `spouse_of` (symmetric), from `conjoints` and from `mariages[].conjoint_id`.
- **Within one tree only.** An xref means nothing outside its tree. Cross-tree identity
  is exactly what we are trying to find, so there are no cross-tree edges.
- **Missing relatives:** a relative listed in `Proche` but not loaded gives no edge (it
  is still visible in `comparer`).

## Node features (`graph.features`, attribute-only)

| Block | Size (default) | Content |
| --- | --- | --- |
| given | 128 per channel | hashed given-name tokens + their character trigrams (dit aliases included), L2-normalised; one slice per name channel: original spelling, variant-group keys (Marie = Mary), FONEM codes |
| surname | 64 per channel | hashed character trigrams of the surname tokens (dit alias as a second surname); same three channels (Comeau = Comeaux in the variant channel) |
| sex | 3 | one-hot M / F / unknown |
| years | 10 | for BIRT, BAPM, DEAT, BURI, first MARR: present flag + (year − `year_center`) / 100 (`year_center` 1750 by default, 1875 in the real-data configs) |
| place | 32 | hashed tokens of the birth or baptism place (generic tokens such as "nouvelle", "ecosse", "canada" skipped) |

The channels are set by `features.name_channels` (default all three); a checkpoint trained with a different layout is incompatible. Relatives' names are **not** features. Family information reaches the model only through
edges, so k=0 is attribute-only.

What the audit found about the real data (dit names, name types, dates, places, families, overlap between trees, excluded trees) is in [DATASET_NOTES.md](DATASET_NOTES.md).

## What the synthetic generator imposes (synthetic, not facts about the real data)

- Founders born 1640–1680; generations 19–27 years apart; up to 10 children.
- About 55% of girls have "Marie" as their first given name.
- 40 Acadian surnames, 12 of them with dit names; surname spelling variants from a
  fixed table.
- Each tree has its own noise rates:
  - missing dates 10–50%;
  - missing places 20–70%;
  - wrong year 0–10%;
  - dropped first given name 0–30%;
  - surname variant 0–40%;
  - dit name shown 0–60%;
  - about 20% of trees anglicise given names.
- Trees are descendants of a founder (or a later person) over 3 generations, plus
  spouses and the spouses' parents.
- Only BIRT, BAPM, DEAT, BURI and MARR are generated; no CHR, no extra NAME rows apart
  from a married name for some women.
