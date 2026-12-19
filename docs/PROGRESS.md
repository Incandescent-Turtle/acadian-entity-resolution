# Progress

Status and to-do only. Designs and results: [RQ1.md](RQ1.md), [RQ2.md](RQ2.md); data facts:
[DATASET_NOTES.md](DATASET_NOTES.md); decisions: [DECISIONS.md](DECISIONS.md). Last updated 2026-12-18.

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
   Left: delete the remaining remote notebooks and datasets (rq2-jellyfish-run, rq2-b2-llama-run;
   datasets rq2-prompts-jellyfish, rq2-batch2-prompts) once nothing needs their outputs; update the
   report's faithfulness paragraph (`report/RQ2.tex`) to the rescored numbers.
2. **Blind label re-review (sensitivity check, in progress).** `scripts/rq2_relabel_set.py` built 175
   pairs: the 93 decided pairs where gpt-4.1-mini or Llama disagreed with the label, plus 82 controls
   with the same batch and label mix, shuffled under fresh ids, no earlier label or model output shown
   (`configs/rq2_relabel.yaml`; answers in `data/rq2/relabel_pairs.jsonl`, key in
   `data/rq2/relabel_key.jsonl`). Then: changed-label rate in disputed vs control pairs, and each
   model's F1 on original vs re-reviewed labels, as a sensitivity table in RQ2.md. The headline stays
   on the original labels.
3. **`rq2-profile`:** the stage is built and tested; run it (the RQ1 checkpoints exist) and wire the
   per-model cross-table (which matchers retrieve each labelled pair, and the smallest k at which each
   model is right).
4. **Relative check on pairs** (not built): see [RQ2.md](RQ2.md), "Open design questions".
5. **RQ1 extras:** a "realistic mix" damage tier at rates measured on the labelled real matches; redo
   the name-search study on the labelled matches and on purified name-independent sets (also require a
   matching birth place or spouse birth year).
6. Optional RQ1 follow-ups: read `failures.md` after the rerun; run the m tiers at depths 2 and 3;
   harden the ladder further (`MIX_LEVELS` in `benchmark/mix.py`); for the nameless suggestions,
   restrict candidates to other trees and review a sample by hand.
7. Review the `variant: x = y` notes from labelling and add accepted variants to the library table
   (user-approved).
8. Report: fill the remaining sections.
9. Optional: hosted stability rerun (a sample of pairs sent again, to measure reply variation).
10. **Code cleanup, now that the runs are done** (agreed 2026-12-18; audit findings; the remote
    runner's resume, timeout and output-cap problems are fixed):
   - RQ2 resume reuses a reply when the user prompt matches, without checking the system prompt, model
     or temperature; R-GCN checkpoint reuse checks the features config only (not seed, epochs or
     library commit): store and check these;
   - split `experiments/rq2.py` (resume and IO into their own module; break up `stage_verify`; one
     pair-order helper, pair selection once, pair metadata built once) and `rq2/sources.py` (pools,
     name tags, quota selection; pair selection must stay identical);
   - one shared JSONL reader.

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
