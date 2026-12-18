# 0011 — The old method twice: `criteria_own` and `criteria_family`

**Context.** The old repo's method (exact-name pool, then the number of concordant criteria
from `comparer`) uses spouses', parents' and children's names, so it was the one exception to
ADR 0007. RQ1 contrasts R-GCN k=0 (own facts) with k=1/2 (family graph); the old method needs
the same contrast to be comparable.

**Decision.**
- `criteria_family`: the old method as-is (`exact_name` before 2026-12-17; the name still
  works as an alias for old configs and outputs).
- `criteria_own`: same pool bonus (`POOL_BONUS` for an identical normalised name), but the
  criteria count only the person's own facts: `naissance`, `bapteme`, `deces`, `sepulture`.
  The library's metric functions are called directly, filtered by name; no logic is copied.
- Left out of `criteria_own`: `mariage` (compares spouse names), `ascendants` and
  `descendants` (relatives' names). `periode_estimee` is also excluded: `periode_active`
  uses marriages and children's birth years to estimate the end of life, and the library does
  not count it as a criterion anyway (commented out of `VERDICTS_POSITIFS`).
- Bootstrap pairs: criteria_family−criteria_own, criteria_own−rgcn_k0, criteria_family−rgcn_k2.

**Consequences.**
- ADR 0007 has no exception any more. Checked by
  `tests/test_baselines_and_metrics.py::test_criteria_own_ignores_relatives_criteria_family_does_not`.
- `criteria_own` has only four criteria, so it ties often; ties are broken by the seeded rule
  (ADR 0006).
