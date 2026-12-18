# 0012 — `tfidf_family`: the same text method with and without family

**Context.** RQ1 asks when family structure helps. `tfidf` (own facts, ADR 0007) and the R-GCN
k=0/1/2 and `criteria_own` / `criteria_family` (ADR 0011) each have a with/without-family
contrast, but the strongest baseline, TF-IDF, did not. RQ2 also needs candidate pairs that
the own-facts ranker would not propose.

**Decision.**
- RQ1 baseline `tfidf_family`: identical to `tfidf` (char 2–4-gram TF-IDF, same settings and
  candidate lists) but the text is `record_text(p)` plus
  ` | parents: A; B | spouses: C | children: D; E`: the names stored on `Personne.parents`,
  `conjoints` and `enfants` (the relatives `criteria_family` compares), in that fixed order;
  an empty group is left out.
- Bootstrap pair `tfidf − tfidf_family` (MRR). `tfidf` itself stays own-facts only.
- RQ2 source 6 `tfidf_family_only` (quota 20, last in the order): for the same seeded query
  sample as `tfidf_names_differ`, pairs in the top `top_n` of `tfidf_family` but not in the top
  `top_n` of plain `tfidf`. Same rules as the other sources (no self pairs, same-tree allowed
  and flagged, dedup keeps the first source).

**Consequences.**
- Added on 2026-12-17, after the first RQ1 runs. The evaluate stage was rerun on the existing
  benchmark and R-GCN checkpoints; every other method's per-query ranks are identical.
- Source 6 is reported separately in RQ2: a family-aware ranker proposes pairs whose families
  already agree, which favours k=2. The k=0 / k=2 comparison on the other sources is not
  affected (ADR 0007 and `docs/RQ2.md` still require those candidates to come from own-facts
  rankers).
