# 0013 — R-GCN k=3 and depth-3 clones

**Status: accepted (2026-12-17); partly run. k=3 was trained and scored at clone depths 1 and 2 (2026-12-18); the depth-3 run was stopped before finishing, to be redone with the RQ1 rerun after the name-variant redesign (ADR 0015). The k=1/k=2 shift seen when k=3 was added was a library name-table change, not the k=3 code; run manifests now record the library commit.**

**Context.** RQ1 asks when connections help and when they stop helping, so it should cover
k = 0, 1, 2, 3, not only up to 2. The ego-subgraph batching (ADR 0003) already works for any k.
But a clone made at depth 1 or 2 (ADR 0009) has a truncated neighbourhood at k=3: the original
person's 3-hop neighbourhood reaches people the clone does not contain.

**Decision.**
- `train.ks` is `[0, 1, 2, 3]` and `rq1.methods` includes `rgcn_k3` in the real-data and
  synthetic RQ1 configs (and in the config defaults).
- The existing runs (`rq1_webtrees`, `rq1_webtrees_depth2`) get only `rgcn_k3` trained
  (`acadian-er train --only-missing`); existing checkpoints are kept, and `evaluate` is rerun.
- New `configs/rq1_webtrees_depth3.yaml` (`clone_depth: 3`): a full run with every method, so
  k=3 is compared on clones that carry the whole 3-hop neighbourhood. The cloning code takes
  `profondeur` as a plain number of hops, so no code change was needed.
- Bootstrap pairs `rgcn_k3 − rgcn_k0` and `rgcn_k2 − rgcn_k3` are appended to the list, so
  existing rows and intervals do not change.

**Consequences.**
- Depth-1 and depth-2 clones are still reported; their k=3 numbers are a lower bound for what 3
  hops can add. The depth-3 run is the fair k=3 test, but its clones carry more copied
  structure, so every graph method finds it easier (as in ADR 0009).
- Seeds are the same, so the depth-3 run picks the same anchors; the other methods' numbers differ
  from the depth-1 run only because the clones differ.
- RQ2 stays at k=0 and k=2 (the k=3 R-GCN is RQ1 only). *Superseded 2026-12-18: RQ2 now runs k=0, 1, 2 for the local models and k=0..3 for the hosted model; see `docs/RQ2.md`. The k=3 R-GCN is still RQ1 only.*
