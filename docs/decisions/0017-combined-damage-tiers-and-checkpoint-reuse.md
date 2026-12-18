# 0017 — Combined-damage tiers, and re-evaluating without retraining

**Context.** The 2026-12-18 RQ1 rerun showed a saturated benchmark: most tiers at MRR near 1.0 and
no query missed by every method (RQ1.md, "Results"). Each tier applies one mild damage to the
anchor, and the relatives are copied intact, so the benchmark cannot show when the family fails to
recover a duplicate. Real duplicates differ in several ways at once, in the record and in its
relatives.

**Decision.**
- **Three combined tiers** `m1_mild`, `m2_moderate`, `m3_severe`: the single damages applied
  together to the anchor and to each surviving relative (one parental line only, relatives dropped,
  name altered, dates removed or shifted, parents' names blanked), with a chance per step that rises
  from m1 to m3 (`benchmark/mix.py`, `MIX_LEVELS`; table in RQ1.md). The levels are a sensitivity
  ladder, not measured rates; a mix at rates measured on the labelled RQ2 matches stays planned.
- **One definition per damage.** All record changes live in `benchmark/operations.py`; `mix.py`
  only chooses which operations to call, and `tiers.py` is the name registry. A damage is never
  written twice.
- **The tiers are added to the three real configs and run on the existing R-GCN checkpoints**
  (`scripts/run_rq1_reuse.sh`: `benchmark`, `evaluate`, `rq1-unblocked`, no retraining), depth 1
  first. Training uses the population without the clone trees and leaves out every tier's anchors;
  the 600 anchors of the three new tiers were all already among the excluded ones (checked against
  `benchmark.json`), so the checkpoints have not seen them. The seeded benchmark rebuild reproduces
  the seven older tiers exactly. Depths 2 and 3 follow only if depth 1 shows misses, because depths
  agreed within .025 MRR in the first rerun.

**Consequences.**
- A rerun that adds tiers costs about 25 minutes per config instead of about 65 (estimate).
- Reuse is valid only while the training inputs are unchanged: the features, train and
  text-embedding blocks, the library commit and the excluded anchors. If a new tier ever draws
  anchors that were not excluded, retrain.
- The m tiers are scored with blocking (main table) and without (`rq1_unblocked`); an anchor name
  or relative that cannot be damaged (no dit, no dates) is skipped, so stated chances are upper
  bounds on what happens (RQ1.md).
