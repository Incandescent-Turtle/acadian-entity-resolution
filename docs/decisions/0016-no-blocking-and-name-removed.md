# 0016 — No-blocking retrieval and the name-removed tier

**Context.** Every RQ1 method ranks the same name-blocked candidate list (ADR 0006), so a
duplicate whose name is badly damaged, or a record with no usable name, never reaches any list and
caps every method. The criteria methods compare records rule by rule and need a list; the
embedding methods do not.

**Decision.**
- **A second setting for the embedding methods only** (`tfidf*`, `sentence_transformer*`,
  `rgcn_k*`): each query is ranked against the whole population (the real trees; clone trees
  excluded; a query never competes with itself). The main table stays blocked.
- **Exact search, no new dependency.** Exact top-K by chunked matrix products: dense embeddings
  (sentence model, R-GCN) on the GPU when there is one, sparse TF-IDF with scipy on the CPU,
  variant rows by the best profile pair per person (`maximum.reduceat` over each person's rows).
  FAISS was not added: an exact search over about 140k vectors is cheap, approximate search would
  add an error source, and the rank of the target must be exact. The rank is computed by counting
  higher scores plus seeded-hash tie-breaks (`evaluation/exact_search.py`), the same rule as the
  blocked setting.
- **Tier `t6_name_removed`**: the clone's given names, surname, other names and name-derived fields
  are blanked (also in its relatives' view of it); dates, places, sex and family stay. Under
  blocking every method scores zero on it by construction, so the main table leaves it out
  (`rq1.unblocked.only_tiers`); the no-blocking results report it. k=0 against k=1..3 on this tier
  is the purest test of what the family alone recovers.
- **Outputs** go to `results/<name>/rq1_unblocked/` (own summary, per-query table, bootstrap
  intervals, paired differences), seeded and config-driven (`rq1.unblocked`). Each query carries
  both ranks (whole population and blocked, same ranker), so the two settings compare on the same
  queries, with the number of targets blocking misses and how many of them each method puts in the
  top K.

**Consequences.**
- The text methods are refit on the whole population here (TF-IDF vocabulary and weights), so their
  blocked columns can differ slightly from the main table.
- Embedding all people with the R-GCN (k=3 especially) costs more than embedding the candidates;
  real people's embeddings are cached per k and shared by the stages (RQ1.md, "Embedding cache").
- Real nameless records (no ground truth) are not run here; the same ranker could suggest matches
  for them (open, optional).
