# 0015 — Graded name comparison everywhere except the old method

**Status: accepted and implemented (2026-12-18); not yet run. All RQ1 numbers predate it and will be rerun. Replaces the earlier design draft (deleted).**

**Context.** Every name comparison except the legacy old method should use the library's
normalisation, cleaning and name variants as robustly as possible, for own names and relatives'
names (parents, spouses, children), in search, pair sources, tags, features and comparisons. The
library's single-key functions had problems:
- `cle_prenom` / `cles_prenoms` return canonical forms only, so the original spelling is lost and
  everything in a group looks identical (Elise and Isabelle both become `elisabeth`).
- Ambiguous nicknames were already handled without chaining: a name maps to the SET of groups it
  belongs to (Fred -> {alfred, frederic}; Alfred and Frédéric do not match each other).
- Table gaps: Harry only in the Henri group (not Harold); Acadian anglicised surnames such as
  Geddry/Guidry and Amiro/Amirault; FONEM finds real variants the table lacks (Vignault/Vigneau).
  Gaps are filled from checks and from the labelling notes (`variant: x = y`), user-approved.

**Decision.** The library gets a graded comparison, `NiveauNom` (`commun/variantes.py`), which always keeps
the original spelling. Levels, strongest first:

| Level | Meaning |
| --- | --- |
| `IDENTIQUE` | same spelling after normalisation (case, accents, punctuation), any shape; always a match |
| `VARIANTE` | both names in one group of the variant table or one spelling key (Elise ~ Élisabeth); reordered given names count here |
| `VARIANTE_AMBIGUE` | matched only through a nickname listed in several groups (Harry) |
| `SOUS_ENSEMBLE` | one side dropped given names or an initial (Marie Louise ~ Louise); below variants, above phonetic |
| `PHONETIQUE` | same phonetic code; the function is passed in by the project (FONEM, the most precise encoder on Acadian surnames, ADR 0010) |
| `PARTIEL` | some given names shared, each side has one the other lacks (Marie Louise / Marie Anne) |
| `AUCUN` | none |

Given names and surnames are compared separately; dit names count as alternative given names or
surnames, as before. **No chaining of groups, ever**: a nickname shared by two base names is
listed in both groups and groups are never merged (Harrison ~ Harry ~ Harrington does not make
Harrison ~ Harrington); a test enforces it. A name is never replaced by a single canonical form.

Where it is used:

| Stage | How |
| --- | --- |
| RQ1 candidate list (`benchmark.variant_candidates`, on for real configs) | library index under original spelling, variant groups and FONEM; one list shared by all methods |
| `criteria_family_variants` (ADR 0014) | relatives and the name pool compared with the graded function |
| TF-IDF and sentence-transformer `_variants` rows | best score over up to 4 profiles per person: the record as written plus one profile per variant group |
| R-GCN | three name channels (original, variant, FONEM); old checkpoints are incompatible |
| RQ2 sources 4 and 5, the `name_relation` tag and `rq2-retag` | graded level (lowercase tag); source 4 compares parents with it |
| RQ2 prompt | one computed `[name_comparison]` fact, own names only, identical for every k |
| Name-search study | the graded comparison is added as an encoder |
| Library error checks | a variant-aware same-tree homonym check next to the exact one |

Exact on purpose: `criteria_own` and `criteria_family` (the old method, the existing-system
baseline), RQ2 source 2's "names differ" filter (it exists to collect differently written names),
the RQ2 faithfulness check (a quoting check) and the RQ1 perturbation tiers (they generate noise).

**Consequences.**
- Every earlier result is "before the redesign" and is kept for comparison (`results/*_before_*`).
- The rerun covers all methods, R-GCN k=0..3 and clone depths 1, 2, 3.
- Variant matching can add false agreements (common given names, short surnames); not tuned.
- Tier-1 noise and the variant-aware methods draw on the same table, so some circularity remains.
