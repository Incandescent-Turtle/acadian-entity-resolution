# 0014 — `criteria_family_variants`: the old criteria method with name variants

**Status: accepted (2026-12-18), built on the graded comparison of ADR 0015 (library `NiveauNom`). Implemented and tested; not yet run on the real data.**

**Context.** The old method (the old repo's method, kept as `criteria_family`, ADR 0011)
compares relatives' names as exact strings: a shared parent, child or spouse counts only when the
two normalised names are identical, and the candidate pool is exact `nom_norm` equality. The
method's own TODO says so (`commun/comparaison.py`, above `comparer_mariage`: compare names more
loosely, variants, spelling). Family records spell the same relative differently across trees
("J. Ernest Arseneau" / "Ernest Arseneau", "Elizabeth Gaudet" / "Elise Gaudet"), so exact
comparison throws away agreement the data holds. The library already has a variant scheme
(`commun/variantes.py`: given-name canonical forms, surname spelling keys, "dit" aliases).

**Decision.**
- The library gets `cles_nom` and `meme_nom_variante` (moved from the RQ2 source code, same rule:
  a shared surname key AND one side's given-name keys contained in the other's; empty given names
  never match). "Marie Louise" ~ "Louise" ~ "Mary Louise", but not "Marie Anne". A different set
  of parents is therefore not treated as proof of a different person; only agreement is counted.
  (This first rule is now the `SOUS_ENSEMBLE` level of the graded comparison; the method counts
  identical, variant and subset levels as the same name, never the phonetic or partial levels.)
- `comparer`, `comparer_mariage`, `comparer_ascendants`, `comparer_descendants` take
  `variantes: bool = False`. The default is byte-for-byte the old behaviour.
- New method `criteria_family_variants`: `criteria_family` with `variantes=True` for relatives,
  and the pool bonus given when the candidate's name is a variant of the query's (identical
  `nom_norm` still counts). Same criteria set, same score formula, same shared candidate list.
- `criteria_family` and `criteria_own` are unchanged, so every existing number is identical. The
  report presents `criteria_family` as the existing system, and `criteria_family_variants` as the
  old method after our improvements (with `criteria_own`, our k=0 reference).
- Bootstrap pair `criteria_family_variants − criteria_family` is appended to the list.

**Consequences.**
- The comparison is not "old vs ours" in kind: both use the same counted criteria and the same
  candidate list; only the name test changes. That isolates what better name matching is worth
  inside the old design.
- Variant matching can add false agreements (common given names, short surnames). Not tuned.
- RQ2 source code now calls the library functions; `same_name_variant` remains as a thin wrapper.
