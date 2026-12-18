# 0010 — Phonetic name baselines (Soundex, Daitch-Mokotoff, FONEM, Double Metaphone)

**Update 2026-12-18: the "structural" pair set was biased; name-independent sets added.**
`structural_pairs` picks same-person pairs by IDENTICAL father's and mother's normalised full
names, which favours trees that write names consistently (59% of its pairs have identical own
names), so it understates what variant and phonetic keys add. It is now labelled
"structural_exact_parents (name-selected, biased)". Two sets chosen without any name were added
(`acadian_er.baselines.name_pairs`, run through `scripts/name_search_eval.py`, results in
`results/name_search_unbiased`): `shared_citation` (cross-tree records citing the same source
title, PAGE, event and full date; 160 pairs) and `same_marriage` (cross-tree couples with the same
full marriage date; the paired persons share sex and birth year and the spouses' birth years agree
when both are known; 1,576 pairs). Group sizes are capped at 4. Only 31% and 36% of these pairs have
identical own names. Every encoder is also applied to the father's, mother's and spouse's names.
On these sets the library keys and the phonetic codes find clearly more matches than exact names
(both keys: 72% exact to 77% library keys to 80-81% Soundex / DM / Double Metaphone on shared
citations; 81% to 84% to 85% on marriages), so the earlier "no encoder finds many more" holds only
for the name-selected set. The sets use no name evidence at all (different parents suggest, never prove, different people: `DATASET_NOTES.md`). They are unlabelled and still noisy (dates can collide by chance). The rest
of this record is unchanged.

**Update 2026-12-17: RQ1, part 1 (preliminary to the retrieval comparison: the name step of the old method), not a ranker in part 2.**
The encoders are studied as the analysis of how the old method finds candidates by name:
exact names vs the library's variant keys vs Soundex / Daitch-Mokotoff / FONEM / Double
Metaphone (`scripts/name_search_eval.py`, `results/name_search`). They are no longer scored as
rankers in the RQ1 retrieval table (part 2: `criteria_own`, `criteria_family`, text baselines,
R-GCN k=0/1/2), so they are removed from `rq1.methods` in `rq1_webtrees*.yaml`; the code stays
and `tiny_test.yaml` still runs them. The rest of this record is unchanged.

**Context.** WebTrees, the software behind the Centre acadien's site, finds similar names
with Soundex and Daitch-Mokotoff codes. Our attribute baselines (TF-IDF, sentence
transformer) read the whole record. A name-code baseline answers RQ1 more directly: how far
does the person's own name get you, compared with the family structure? It also lets us say
how well the site's name search works on these (mostly French) names. The literature
(`report/literature.md`, theme 6) names FONEM, Soundex, Double Metaphone and Beider-Morse.

**Decision.**
- Four baselines, selectable in `rq1.methods`: `soundex`, `daitch_mokotoff`, `fonem`,
  `double_metaphone` (`baselines/phonetic.py`). The codes come from `abydos` (GPL-3.0, pure
  Python; the user approved the dependency). They are computed here from the library's
  normalised names, never read from the stored `n_soundex_*` columns, because clones and
  perturbed records have none.
- Name units follow the library's blocking: the surname and each *dit* alias are surnames
  (`nom_famille_probable`, `alias_dit`); given names are `tokens_prenoms`. A multi-word
  surname is encoded as one word (Le Blanc = LeBlanc). Daitch-Mokotoff and Double Metaphone
  give several codes per word; all are kept as a set.
- Score = 1 if the two records share at least one surname code, plus the Jaccard overlap of
  their given-name code sets (0 to 2). A surname match always outranks given names alone.
  Candidates and ties are as in ADR 0006: the same shared list, seeded tie-breaking. Many
  candidates tie (the list already shares a surname key), so these baselines are mostly
  ordered by the given-name overlap and then by the hash.
- Soundex uses abydos `var="special"`: it reproduces WebTrees' stored codes (H and W
  separate letters with the same code). See `scripts/phonetic_fidelity.py`.
- Beider-Morse is not a baseline. It is only an extra encoder in the name-search
  evaluation (`scripts/name_search_eval.py`).

**Limits.**
- Phonetic codes compare sounds in one language. They do not link Marie/Maria, Élisabeth/
  Isabelle, Jacques/James or Guillaume/William; the library's variant table does.
- Soundex and Daitch-Mokotoff are designed for English and Slavic/Yiddish names. They do not
  merge Comeau/Comeaux (C500 vs C520), where the French silent final letters matter. FONEM is
  French but keeps a final T (Boudreau/Boudrot, Doucet/Doucette stay apart in abydos' version).
- They are attribute-only (ADR 0007): no dates, places or relatives.
- Real duplicates found by the old method are useless for evaluating name codes: that method
  only compared identical normalised names (see the evaluation script's notes).

**Consequences.**
- One extra runtime dependency (`abydos`, GPL-3.0). Check this against how the project is
  licensed and published.
- Adding the methods to a config adds seconds, not minutes; no GPU or training.
- Other methods and their defaults are unchanged.
