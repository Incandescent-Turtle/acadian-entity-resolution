# Progress

Status and to-do only. Designs and results: [RQ1.md](RQ1.md), [RQ2.md](RQ2.md); data facts:
[DATASET_NOTES.md](DATASET_NOTES.md); decisions: [DECISIONS.md](DECISIONS.md). Last updated 2026-12-18.

## Where we are

- **RQ1 is done**, including the combined-damage tiers m1-m3; tables in [RQ1.md](RQ1.md).
- **RQ2:** both batches are labelled. Hosted gpt-4.1-mini and the notebook Llama run are scored for
  batch 1, batch 2 and pooled; tables in [RQ2.md](RQ2.md).
- **Jellyfish-8B** (notebook run) is pending: see To do, item 1.
- Library `package-module` and project `main` are pushed; the project pins the library by commit.
  Check `git status` for work not yet committed.

## To do

1. **Finish Jellyfish.** When both notebook shards are complete:
   - download their outputs;
   - replace the 12 batch-1 timeout rows by the shard-b replies with the same `prompt_sha1`;
   - score batch 1 with `configs/rq2_ollama_jellyfish_replay.yaml` (run `rq2_jellyfish_kaggle`);
   - concatenate and score batch 2 and pooled with `configs/rq2_batch2_jellyfish_replay.yaml` and
     `configs/rq2_pooled_jellyfish_replay.yaml` (replies files `data/rq2/remote/b2_jellyfish_replies.jsonl`
     and `pooled_jellyfish_replies.jsonl`; `num_ctx` 8192);
   - add the tables to [RQ2.md](RQ2.md), then delete the remote notebooks and datasets.
2. **`rq2-profile`:** the stage is built and tested; run it (the RQ1 checkpoints exist) and wire the
   per-model cross-table (which matchers retrieve each labelled pair, and the smallest k at which each
   model is right).
3. **Relative check on pairs** (not built): see [RQ2.md](RQ2.md), "Open design questions".
4. **RQ1 extras:** a "realistic mix" damage tier at rates measured on the labelled real matches; redo
   the name-search study on the labelled matches and on purified name-independent sets (also require a
   matching birth place or spouse birth year).
5. Optional RQ1 follow-ups: read `failures.md` after the rerun; run the m tiers at depths 2 and 3;
   harden the ladder further (`MIX_LEVELS` in `benchmark/mix.py`); for the nameless suggestions,
   restrict candidates to other trees and review a sample by hand.
6. Review the `variant: x = y` notes from labelling and add accepted variants to the library table
   (user-approved).
7. Report: fill the remaining sections.
8. Optional: hosted stability rerun (a sample of pairs sent again, to measure reply variation).
9. **Code cleanup, after Jellyfish is scored** (agreed 2026-12-18; audit findings):
   - `remote/run_ollama.py`: a request that failed with an error counts as done (`read_done`), so a
     restart never retries it;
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
- **Jellyfish GGUF:** the notebook run uses a different GGUF than the local config
  `configs/rq2_ollama_jellyfish.yaml`, which stays untested until the replies are scored
  ([RQ2.md](RQ2.md), "Conditions and models").
- **Local Llama run** (`rq2_ollama`) stopped at 163 replies (k=0 and 2); it is only a cross-check of
  the notebook run and is not needed.
- Which config produced which RQ2 result: [RQ2.md](RQ2.md), "Results".

## Working notes

- Orchestrate with cheap agents (Sonnet for code and review, Haiku for sweeps) and recount every
  number an agent reports with a script before it reaches a document.
- Agents and their child processes stop when the session ends; use `nohup` for long jobs.
- Wording: "old method (`criteria_family`)" in project docs ("existing system" only in the report);
  "family decided it"; different parents suggest, never prove, different people.
