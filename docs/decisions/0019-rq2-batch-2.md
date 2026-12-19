# 0019 — RQ2 batch 2: 200 more family-blind pairs

**Context.** Batch 1 (190 pairs, labelled and run on the hosted model) leaves the main group
(sources 1, 2 and 5) with 83 decided pairs, of which only 23 are matches, and its hard negatives
all come from source 1. The k=2 minus k=0 interval on recall is therefore wide (0.000 to 0.208).
Batch 2 was decided on 2026-12-18 **after** the first hosted results were seen. That is why its
sources, quotas, seed, exclusions and analysis are fixed here and committed before any batch-2
pair is labelled, and why batch 1's result is always shown next to the pooled one.

**Decision.**
- **Three family-blind sources, different trees only**, in this order; a shortfall passes to the
  next source:
  - A `b2_shared_citation` (quota 100): source 1's rule (same source title, page, event and date,
    different trees).
  - B `b2_same_name_year` (quota 60): the same birth year and the same name, identical or variant
    (graded level at least `VARIANTE`: no omitted given name, no phonetic-only match, no ambiguous
    nickname). No condition on parents or any other relative.
  - C `b2_same_marriage_date` (quota 40): the same marriage date exact to the day (no `ABT`, `BEF`,
    `AFT`, `BET` or `OR`, day and month present), the same sex and the same birth year. No condition
    on the spouse or the name. People are grouped by (date, sex, birth year) and a group of more than
    4 people is dropped whole (`rq2.marriage_group_cap`).
  - Sources 2 and 5 are not reused.
- **Exclusions:** no batch-1 pair (`rq2.exclude_pairs_from`), no self pair, no ignored tree (the
  snapshot already drops them), no placeholder name.
- **Selection** is the batch-1 code (seeded shuffle per source, `seed: 0`, dedup, shuffled order
  for the labeller). Pair ids continue from batch 1 (`p0191` to `p0390`). The candidates go to a
  separate frozen file and batch 1 is untouched. Config: `configs/rq2_batch2.yaml`.
- **Pool sizes** (dry run, batch 1 excluded): A 229, B 2,239, C 2,999; every quota is met.
- **Labelling** is blind, as for batch 1: same page, same protocol, sources and name tags hidden.
- **Pre-stated analysis:** the same metrics, paired bootstrap and retry rule as batch 1 (ADR 0018),
  reported for (1) batch 2 alone (`batch2` group) and (2) the pooled main group (`pooled_main`:
  batch-1 sources 1, 2, 5 plus batch-2 A, B, C), with the batch-1-only `headline` result still
  shown. The hosted model runs first; other models only if time allows.
- **Release:** batch-2 identifiers and labels go in `pairs/`, as for batch 1 (no names).

**Consequences.**
- The pooled result is not independent of the decision to collect it: the decision followed a wide
  interval. Showing batch 1 alone, batch 2 alone and the pooled group, all three, is the guard.
- Sources B and C bring hard negatives that source 1 lacks (namesakes born the same year; people
  married the same day), and B brings matches with identical or variant names. The mix of the
  pooled group differs from batch 1, so it is a different purposive sample, not a larger copy.
- A shared marriage date, like a shared citation or an identical name, suggests but does not prove
  the same person (DATASET_NOTES).
