# Progress

Status and to-do only. Designs and results: [RQ1.md](RQ1.md), [RQ2.md](RQ2.md); data facts:
[DATASET_NOTES.md](DATASET_NOTES.md); decisions: [DECISIONS.md](DECISIONS.md). Last updated 2026-12-19.

## Where we are

- **RQ1 is done**, including the combined-damage tiers m1-m3; tables in [RQ1.md](RQ1.md).
- **RQ2:** both batches are labelled. Hosted gpt-4.1-mini and the notebook Llama run are scored for
  batch 1, batch 2 and pooled; Jellyfish for batch 1; tables in [RQ2.md](RQ2.md).
- **Jellyfish-8B**: batch 1 only (no further runs); its citations are unusable (RQ2.md).
- Library `package-module` and project `main` are pushed; the project pins the library by commit.
  Check `git status` for work not yet committed.

## To do

1. **Runs are finished (decision 2026-12-18: no more model runs).** Jellyfish-8B is scored on
   batch 1 only; its batch-2 runs were stopped (runaway generation) and not repeated; its failure is
   written up in [RQ2.md](RQ2.md), "Results". All runs were rescored after the citation-parser fix.
   The remote notebooks and datasets are deleted; the report uses the rescored faithfulness numbers.
2. **Blind label re-review (done).** 175 pairs re-labelled; 4 labels changed (2 of 93
   disputed, 2 of 82 controls), no F1 moved by more than 0.003. Results and the unreliable
   family-decided tick are in [RQ2.md](RQ2.md), "Label re-review"; script
   `scripts/rq2_relabel_analysis.py`. The headline stays on the original labels. Not in the report (decision: not significant).
3. **`rq2-profile`: done.** Results in [RQ2.md](RQ2.md), "Per-pair retrieval profile"; in the report.
4. **Relative check on pairs** (not built): see [RQ2.md](RQ2.md), "Open design questions".
5. **RQ1 extras (future work in the report):** a damage tier at rates measured on the labelled real
   matches (m1-m3 use chosen rates); redo
   the name-search study on the labelled matches and on purified name-independent sets (also require a
   matching birth place or spouse birth year).
6. **Not planned: other ways to use the family** (decision 2026-12-19: not implemented; may or may
   not be mentioned in the report): role-by-role relative comparison with soft scores, and the
   split given-name case. Written up in [RQ1.md](RQ1.md), "Possible avenues (not implemented)".
7. Optional RQ1 follow-ups: read `failures.md` after the rerun; run the m tiers at depths 2 and 3;
   harden the ladder further (`MIX_LEVELS` in `benchmark/mix.py`); for the nameless suggestions,
   restrict candidates to other trees and review a sample by hand.
8. Review the `variant: x = y` notes from labelling and add accepted variants to the library table
   (user-approved).
9. Report: all results are in; remaining work (cuts to the page limit, dataset source, fact check) is in
   `../report/REPORT_LOG.md`, "START HERE", and `../report/REPORT_CUTS.md`.
10. Optional: hosted stability rerun (a sample of pairs sent again, to measure reply variation).
11. **Code cleanup, now that the runs are done** (agreed 2026-12-18; audit findings; the remote
    runner's resume, timeout and output-cap problems are fixed):
   - RQ2 resume reuses a reply when the user prompt matches, without checking the system prompt, model
     or temperature; R-GCN checkpoint reuse checks the features config only (not seed, epochs or
     library commit): store and check these;
   - split `experiments/rq2.py` (resume and IO into their own module; break up `stage_verify`; one
     pair-order helper, pair selection once, pair metadata built once) and `rq2/sources.py` (pools,
     name tags, quota selection; pair selection must stay identical);
   - one shared JSONL reader.
12. **Optional, not started: constraint propagation over graph neighbourhoods.** Infer date intervals
    and place priors for records with a missing date or place, from the person's family neighbours.
    - Date rules: mother 18-45 at a child's birth, parent 15-50 years older than a child, baptism days
      or weeks after birth, marriage between the spouses' births and the first child's birth, death
      after the last child's birth. Place prior: parents, spouse and siblings usually share the parish
      or a neighbouring one (distance from the `wt_place_location` coordinates, about 74% of rows).
    - Output is an interval plus a confidence, never a point value written back as fact.
    - Possible uses: soft blocking or filter features for RQ1 retrieval (reject pairs whose plausible
      lifespans or regions cannot overlap); labelled estimates as extra RQ2 prompt context.
    - Caveats: an estimate must come only from a record's own side of the family, or it leaks the
      duplicate match; validate by masking known dates, predicting them and measuring the error; first
      check coverage (how many records with a missing birth have any dated relative; birth is dated on
      about 45%, death 14%, places filled 20-30%); in the report it would be a deliberate change from
      Milestone 2 and must be justified and reproducible.
    - A learned spatio-temporal model was judged a poor fit (sparse events, no trajectories); rules
      plus priors are the suggested version.
13. **To read: OmniMatch** ([IJPDS, 2024](https://ijpds.org/article/download/2588/5407/15161)), an
    LLM-based record linkage tool evaluated on census data. If it covers historical person records,
    cite it in the report's related work and narrow the claim that no LLM study of genealogical
    duplicate detection exists.

## Decisions waiting for the user

- Two example names taken from real records were replaced by invented ones in tests and docs, but the
  library commit `71818e5` (pushed) still contains them in tests and a docstring. Removing them from
  history needs a force push.
- Whether RQ1 should also run an exact-name baseline and the four phonetic encoders (dropped on purpose; their
  comparison lives in the name-search study, `results/name_search/table.md`, good appendix material).

## Open issues

- **Synthetic generator.** `genealogie_acadienne/commun/synthetique.py` still uses founders 1640-1680
  and married names, so [DATA_MODEL.md](DATA_MODEL.md) describes it correctly, but its fill rates do not
  match the real data (19th-20th century; birth year about 45%, baptism 25%, death 14%, burial 9%,
  marriage 42%, places 20-30%; dits on about 10% of names; no married-name rows).
- **Name-search sets** are noisy; see the caveat in [RQ1.md](RQ1.md).
- **Local Llama run** (`rq2_ollama`) stopped at 163 replies (k=0 and 2); it is only a cross-check of
  the notebook run and is not needed.
- Which config produced which RQ2 result: [RQ2.md](RQ2.md), "Results".

## Working notes

- Orchestrate with cheap agents (Sonnet for code and review, Haiku for sweeps) and recount every
  number an agent reports with a script before it reaches a document.
- Agents and their child processes stop when the session ends; use `nohup` for long jobs.
- Wording: "old method (`criteria_family`)" in project docs ("existing system" only in the report);
  "family decided it"; different parents suggest, never prove, different people.
