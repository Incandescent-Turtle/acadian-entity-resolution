# Progress

The single home for status: what is done, what is running, what comes next, and what is open.
Designs live in [RQ1.md](RQ1.md) and [RQ2.md](RQ2.md), data facts in
[DATASET_NOTES.md](DATASET_NOTES.md), choices in [decisions/](decisions/). Last updated 2026-12-18 (late evening).

## Start here (next session)

Library `package-module` and project `main` are pushed; the project pins the library by commit.
Work done on 2026-12-18 is committed by the user after review; check `git status` for what is not.

**RQ1 state.**
- The full rerun finished on 2026-12-18 (`scripts/run_rq1_all.sh`, `results/logs/rq1_all.status`, no
  errors, about 3.5 hours). Tables in [RQ1.md](RQ1.md), "Results".
- **The single-damage tiers are saturated** (most tiers MRR near 1.0, no query missed by every method),
  so they cannot show when family fails. Decision (ADR [0017](decisions/0017-combined-damage-tiers-and-checkpoint-reuse.md)):
  three combined-damage tiers `m1_mild`, `m2_moderate`, `m3_severe` damage the anchor and its relatives
  together. They ran on 2026-12-18 (depth 1, no retraining; finished 13:07): at m3 no method is above
  .781 MRR and queries are missed, so the ladder is no longer saturated at m2 and m3. Tables and the
  paired comparison are in [RQ1.md](RQ1.md), "Combined damage".
- Possible follow-ups, not done: read `failures.md`, run the m tiers at depths 2 and 3, harden the
  ladder further (`MIX_LEVELS` in `benchmark/mix.py`).
- Nameless-record suggestions (`rq1_unblocked/nameless_candidates.csv`): 87% of first suggestions are
  in the query's own tree and the methods disagree, so they are leads, not results (RQ1.md). To make
  them useful: restrict candidates to other trees, review a sample by hand.
- Still open: R-GCN timing at k=3 (the whole sequence took about 3.5 hours; per-step times in
  `results/logs/rq1_all.status`), `failures.md` not re-read after the rerun, the name-search study not
  rerun after the redesign, optional checkpoint reuse inside `run_rq1` (item 9; the reuse script covers
  the add-a-tier case only).
- The Hugging Face "unauthenticated requests" warning in the logs is harmless (the model hub is asked
  whether the cached sentence model is current); `HF_HUB_OFFLINE=1` silences it (RQ1.md).

**RQ2.** Both batches are labelled: batch 1, 190 pairs (55 match, 97 not_match, 38 unsure); batch 2
(ADR [0019](decisions/0019-rq2-batch-2.md)), 200 pairs (133 match, 63 not_match, 4 unsure), released
as identifiers and tags in `pairs/`. Scored and in [RQ2.md](RQ2.md), "Results": hosted gpt-4.1-mini
(batch 1, batch 2, pooled) and Llama-3.1-8B from Kaggle notebooks (batch 1, batch 2, pooled). All
finished reports are also bundled for the write-up in `../report/rq2_results_bundle_2026-12-18.md`
(outside git). Still to do for RQ2: Jellyfish (below), the retrieval profile (`rq2-profile`), the
optional hosted stability rerun, and the write-up.

**Jellyfish-8B (running when this was written).** Batch 1 replies are downloaded
(`data/rq2/remote/kaggle_out/rq2-jellyfish-run/`; 570, of which 12 are Ollama ReadTimeouts at 300 s
and 8 long k=2 prompts overflow the 8k window). Batch 2 runs as two private Kaggle notebooks:
`rq2-b2-jf-a` (batch-2 prompt lines 0-299) and `rq2-b2-jf-b` (lines 300-599 plus the 12 batch-1
timeout prompts), timeout 900 s; kernel folders `data/rq2/remote/kaggle_b2_jf_{a,b}/`. When both are
COMPLETE: `kaggle kernels output <user>/<kernel> -p data/rq2/remote/kaggle_out/<kernel>`; replace the
12 timeout rows of the batch-1 replies by the shard-b replies with the same `prompt_sha1`; score batch
1 with `data/rq2/remote/jellyfish_replay_retag.yaml` (run `rq2_jellyfish_kaggle`), then batch 2 and
pooled with copies of the Llama replay configs (below) pointed at the Jellyfish replies, `num_ctx`
8192. Then delete the Kaggle kernels (rq2-jellyfish-run, rq2-b2-llama-run, rq2-b2-jf-a, rq2-b2-jf-b)
and datasets (rq2-prompts-jellyfish, rq2-batch2-prompts). The old `kaggle_autopilot.sh` waits on a
kernel that was deleted and can be killed.

**Configs that produced the RQ2 numbers but are not in git** (they sit in `data/rq2/remote/`, which is
ignored; the organisation step should move them into `configs/` with clear names):
- batch-1 hosted rescore with retagged name tags: `hosted_retag.yaml` (run `rq2_openai_compat`);
- batch-1 Llama replay with retagged tags: `llama_replay_retag.yaml` (run `rq2_llama_kaggle`);
- batch-2 hosted scoring: `configs/rq2_batch2.yaml` plus `rq2.resume: true` (run `rq2_batch2`;
  without resume it would call the API again); the pre-run used `b2_hosted_prerun.yaml`;
- hosted pooled: `configs/rq2_pooled.yaml` with `labels_path` set to
  `data/rq2/labelled_pairs.retagged.jsonl`, after concatenating both runs' `responses.jsonl` into
  `results/rq2_pooled/rq2/` (run `rq2_pooled`);
- batch-2 Llama: `b2_llama_replay.yaml` over `b2_llama_replies.jsonl` (run `rq2_b2_llama_kaggle`);
- pooled Llama: `pooled_llama_replay.yaml` over `pooled_llama_replies.jsonl` (both batches'
  replies concatenated; run `rq2_pooled_llama_kaggle`);
- batch-1 Jellyfish: `jellyfish_replay_retag.yaml` (run `rq2_jellyfish_kaggle`, not yet run). The census finished (item 13); the
pipeline on the whole database and the sample for a prevalence estimate are next (items 10, 14).

**Decisions waiting for the user**
- Two example names taken from real records were replaced by invented ones in tests and docs,
  but the library commit `71818e5` (pushed) still contains them in tests and a docstring. Removing
  them from history needs a force push: the user's call.
- Whether RQ1 should also run `exact_name` and the four phonetic encoders (dropped on purpose; their
  comparison lives in the name-search study, `results/name_search/table.md`, good appendix material).

## Done

**Data and library**
- Real data audited (2026-11-26, `scripts/audit_real_data.py`; findings in DATA_MODEL.md and
  DATASET_NOTES.md). The real data has no free ground truth, so RQ1 is clone-based and RQ2 uses
  hand labels.
- HANKINSON (a re-import of the HARRINGTON file) is in the library's ignored trees; the snapshot has
  140,045 people in 65 trees.
- The library cleans data in the loader (place annotations, baptism dates in birth places,
  placeholder names, "A OR B" dates, births in `EVEN`) and parses irregular names (parentheses, "à"
  chains, suffixes, titles, nicknames). Every known data problem is catalogued in
  `../genealogie-acadienne/documents/problemes_donnees.md` and found by `genealogie-erreurs`.
  Rejected: stop using a dit alias as a surname key when it is one of the person's own given names
  (a junk surname key costs little, and a rare surname that is also a given name must not be missed).
- Not done in the library: extra words after the surname (survey rule, not approved); the new
  `prenoms_ascendants` and `suffixe` fields are not used by the comparison.
- Real-data features: generic place tokens skipped, `year_center: 1875`.
- Tier 1 rebuilt as "the dit as another tree records it" (2026-12-14); tiers use only anchors their
  perturbation can change (2026-12-17).
- Small real run (20 anchors, 1 epoch: 1 min 40 s, 3.2 GB RAM); a full run takes about 14 minutes.

**RQ1** (numbers in [RQ1.md](RQ1.md); the full rerun with the name-variant redesign was done 2026-12-18)
- Full runs at clone depths 1 and 2 with bootstrap CIs, failure cases, `criteria_own` /
  `criteria_family` (ADR 0011), `tfidf_family` (ADR 0012) and R-GCN k=3 (ADR 0013).
- Name-search study (RQ1 part 1, ADR 0010) with name-independent pair sets and two blind checks.

**Name-variant redesign (ADR 0015): implemented, tested and run in the 2026-12-18 RQ1 rerun.** The library's graded
comparison `NiveauNom` is used in the variant-aware candidate list, `criteria_family_variants`, the
`_variants` text rows, the R-GCN name channels, RQ2 sources 4 and 5, the `name_relation` tag and
`rq2-retag`, the prompt's `[name_comparison]` fact, the name-search "graded" encoder, and a variant
same-tree homonym check in the library.

**RQ2 preparation** (see [RQ2.md](RQ2.md))
- Six pair sources, 190 candidate pairs, every rule re-checked by an independent script against the
  snapshot (0 problems); the candidate file is frozen as the labelled set.
- Labelling page, `rq2-retag`, prompts for k=0..3, backends (fake, Ollama, OpenAI-compatible, replay),
  configs for the models, prompt lengths per k and hosted cost (about $1.30) measured.
- Analysis plan agreed (2026-12-18), including the scope of claims and the per-pair retrieval profile.
- **Labelling finished** (190 pairs, 152 decided); the pair identifiers and labels, without names,
  are committed in `pairs/`.
- **Hosted run finished**: gpt-4.1-mini via OpenRouter, 760 calls, results in
  `results/rq2_openai_compat/rq2/` (not committed; tables in RQ2.md).
- RQ2 code added 2026-12-18 (ADR [0018](decisions/0018-rq2-unsure-run-replay-and-groups.md)):
  per-group, source, name-relation and family-decided tables; paired k=2 minus k=0 bootstrap over
  pairs; smallest correct k per pair; `overflow` status; exploratory unsure tables; `rq2.resume`;
  the notebook route (`scripts/rq2_export_prompts.py`, `remote/run_ollama.py`, `replay` backend).
- **Pair census finished** (item 13; `results/pair_census/`).

## In progress

- **Jellyfish-8B notebook runs**: see "Start here" for the exact state and steps.
- **RQ2 local Llama run** (Ollama, `rq2_ollama`): stopped at 163 replies (k=0 and 2); only a
  cross-check of the notebook run, not needed for the results.

## Next steps, in order

1. ~~Build the no-blocking mode and the name-removed tier~~ (done, see "Start here").
2. ~~Finish labelling~~ (done). Review the `variant: x = y` notes and add accepted variants to the library
   table (user-approved).
3. ~~RQ1 rerun and tables~~ (done 2026-12-18, including m1..m3). Optional for RQ1: read `failures.md`,
   add a cross-tree filter for the nameless suggestions.
4. RQ2 runs: hosted and Llama are done for both batches and pooled (RQ2.md "Results"); finish
   Jellyfish (see "Start here") and add its tables (say which run produced which
   number; where the local and notebook runs of the same model overlap, compare them as a
   cross-check). Prompts that fill the context window are stored as `overflow` and counted, not scored.
5. **Per-pair retrieval profile** (`acadian-er rq2-profile`, built and tested; run after the RQ1
   rerun, whose checkpoints exist; a stage that writes the cross-table per model is still to wire): for each labelled pair, which family-blind and
   family-aware matchers retrieve it and at what rank, plus the smallest k at which each model's
   verdict is correct; the report states this explicitly and notes that the RQ2 results describe a
   purposive sample, not LLM verification in general (RQ2.md, "Analysis plan").
6. After labelling: (a) a "realistic mix" damage tier for RQ1 at rates measured on the labelled real
   matches; (b) redo the name-search study on the labelled matches and on purified name-independent
   sets (also require a matching birth place or spouse birth year).
7. Report: fill the remaining sections (`../report/REPORT_NOTES.md`).
8. Optional, if time allows: one extra RQ2 condition "k=2 + sources", each citation as a short fact
   (`[S3] cites "<title>", p. 112, baptism`), same pairs, hosted model only. Sources and notes
   (343k citations, 114k notes in kept trees) are otherwise left out of RQ1 and RQ2 as future work:
   they would change a second variable next to k, notes are free text the faithfulness check cannot
   verify (it checks cited fact ids), 63% of notes are import logs, and they would lengthen k=2
   prompts. Next steps for that work: citations as short structured facts in the LLM context, and
   a shared-citation feature for retrieval.
9. Optional, saves about 40 min per run: let the depth-2 and depth-3 runs reuse depth 1's R-GCN
   checkpoints instead of retraining. Training gets identical inputs at every clone depth: the
   training graph is the population without the clone trees, the anchor pool is drawn independently
   of depth, and each tier's skip rule only looks at what a depth-1 clone already holds (the anchor's
   own name and dates, its parents, whether it has any relatives). The `train`, `features` and
   `text_embedding` blocks of the three configs are also identical. Today `run_rq1` always retrains
   and each config looks only in its own `checkpoints/`. Either add a checkpoint-source option, or
   run `benchmark`, copy the checkpoints, then `evaluate` and `rq1-unblocked` (check that it loads
   checkpoints the same way). Guard: `checkpoint_matches` compares the features config but not the
   library commit, so reuse only checkpoints trained with the same library commit, and say in the
   report that the depths share models.
10. **Pair-count estimate for the Dataset section** (nothing reports how many duplicate pairs the
    database holds; the only counts are the old method's 29,980 same-name pairs, the 190 sampled RQ2
    pairs and the RQ1 candidate-list sizes). Cheap part: write down, per RQ2 pair source, the pool the
    source could offer (the `rq2-candidates` log prints "pairs available"), its quota and, after
    labelling, the share judged a match; say plainly that the sampling is purposive, so this gives a
    scale, not a prevalence. Proper part, if wanted: label a small random sample from one defined pool
    (e.g. all same-name cross-tree pairs) for a prevalence with a confidence interval.
11. **Relative check on pairs (not done; no code checks it today).** A proposed pair can be two
    different people who are kin, typically father and son with the same name. Not a proof of
    difference (the two could still be one person), so tag it, do not drop it. Checks to add as pair
    metadata and report per source: (a) same tree: graph distance between the two (parent, child,
    spouse, sibling, grandparent; from the clone-depth adjacency); (b) cross tree: either person
    matches a relative of the other (same or variant name with compatible dates), which is the
    father/son signature; (c) a birth-year gap of about 15+ years between same-name people. Use it to
    (i) flag these pairs in the RQ2 candidate file and the labelling page, and report how many of each
    source they are, (ii) exclude them from the RQ2 headline sources if the labels show they are
    non-matches, and (iii) filter the RQ1 nameless suggestions, where a nameless record's top hit is
    often its own relative (87% of first suggestions share its tree). The RQ2 candidate file is
    frozen, so this means re-tagging, like `rq2-retag`, not redrawing.
12. **Matches propagate to relatives (design note, nothing built).** If A and B are the same person,
    their parents are probably the same pair too (and, less surely, spouses and children). This
    matters in four places:
    - *Labelling and the pair count (item 10):* a confirmed match implies candidate pairs for its
      relatives, so labels are not independent. Count matched people, not pairs, and bootstrap the
      RQ2 metrics over clusters of connected pairs, not single pairs. A match found through its
      parents' agreement must not be used to check the model that was shown those same parents:
      record on the labelling page which evidence the labeller used.
    - *RQ2 at k=2:* the parents' agreement is real evidence that the model is meant to use; but it
      also means the k=2 gain on a pair can be inherited from a pair already labelled, so report the
      share of pairs whose parents' pair is also in the file.
    - *RQ1:* the clone benchmark builds this in (the clone's relatives are copies of the original's),
      which is part of why it is saturated; the combined-damage tiers (ADR 0017) damage the
      relatives too, but never make them different people.
    - *The relative check (item 11):* a pair whose parents are also a likely match is not a father/son
      case; a same-name pair whose parents clearly differ is. Use parents' agreement as one of the
      tags.
13. **Whole-database pair census (script written; first full run started 2026-12-18 12:50, about 50 minutes,
    niced beside the RQ1 job).** `scripts/pair_census.py` pairs everyone in the snapshot with the
    variant-aware candidate index (same tree allowed), counts the old method's seven criteria with
    variant-aware relative names, and tabulates pairs by criteria hit, with and without the kin tags of
    item 11 (same-tree graph distance 1-2, a parent or child carrying the other's name), plus distinct
    people and clusters (item 12). Only pairs with at least `--min-criteria` (default 4) are counted
    exactly: a pair with no own-fact criterion (birth, baptism, death, burial) can hit at most 3 of 7, so
    it is skipped unseen. Output: `results/pair_census/` (`table.md`, `counts.csv`, `pairs_min4.csv`; keys
    and tags only, no names); log `results/logs/pair_census.log`. "Very sure" is a threshold the user
    picks from the table, not fixed here. Caveats to state with any number: criteria are not
    independent (a pair with the same relatives' names also agrees on parents and children), the kin tags
    are partial (cross-tree kin without a name clash is not caught), and nobody has checked a sample by
    hand yet; the RQ2 labels are the place to check the precision of each threshold.

14. **Our pipeline on the whole database (next steps, decided 2026-12-18).** Run the project's own
    methods (the R-GCN and text retrievers, then the LLM verifier) over everyone in the snapshot and
    report how many pairs they pick up and we think could be real, next to the census's old-method
    count (item 13, which uses no embeddings). Needs a similarity cutoff, a rule for clusters, and a
    labelled representative sample to estimate how many of the picked-up pairs are real (stratified
    by stage, see item 13's caveats). Not started; it is future work, not part of the report's
    results.
15. **Ideas for a real pairing system (next steps, 2026-12-18).**
    - *Name variants from relatives.* Give each person extra name variants built from their father's
      surname and their spouses' surnames, next to their own. The database has no married-name or
      alias rows (DATASET_NOTES), so a woman recorded under her birth name is not found under her
      married name, and the reverse. Keep the original spelling and add these as graded variants,
      never replace it (the variants rule, ADR 0015). This changes candidate search, the name
      comparison and the text rows, so it is a library change first.
    - *Show more per candidate.* The pair view should rank how similar the parents, spouses and
      children are (graded name comparison per role, best match first) rather than only listing
      them, and name the likely explanations it can see, for example "name changed through
      marriage" (surname matches a spouse's, same given names, compatible dates), "dit name",
      "variant spelling". These are suggestions for a reviewer, not evidence of identity.

## Open issues

- **Synthetic generator** ("Step 4" of the old real-data plan): tests and development use data that
  should resemble the real data (19th–20th century, fill rates birth year about 45%, baptism 25%,
  death 14%, burial 9%, marriage 42%, places 20–30%, given names 60% one / 37% two / 3% more, dits on
  about 10% of names mostly nicknames, no married-name rows). DATA_MODEL.md still describes the older
  generator (founders 1640–1680, married names); it is not verified here whether the generator was
  updated.
- **Tuning:** none, by decision (defaults for every method). Milestone 2's promise to tune only on a
  validation split is moot and the report says so.
- **Depth-3 run:** `results/rq1_webtrees_depth3` holds partial outputs from a run that was stopped;
  they are not usable.
- **Name-search sets** are noisy; see the caveat in RQ1.md.
- **Jellyfish GGUF:** the RichardErkhov community GGUF produced unusable output; the notebook run
  uses the `mradermacher/Jellyfish-8B-GGUF` file, so the local config for it stays untested until
  that run's replies are scored (RQ2.md).
- **Hosted run covers one model** and the headline group has only 23 matches, so its intervals are
  wide; the other models' results are pending.

## Resolved

- **R-GCN k=1/k=2 shift when k=3 was added** (−.0025 on t2; exactly one query, rank 1 to 2, at both
  clone depths): caused by adding "elise" to the library's name table after the k=0..2 checkpoints
  were trained. `evaluate` rebuilds features with the current library, so the old checkpoints saw
  different features. Reproduced by removing "elise". The k=3 model saw the new features, so the k=3
  versus k=2 comparison was not like for like either. Fix: run manifests now record the library
  commit and dirty state, and the rerun retrains everything.
- **Review of the redesign before the rerun (2026-12-18):** R-GCN checkpoints now store their
  feature settings (`--only-missing` retrains a mismatched one; loading refuses it); the library
  caches name analysis (`criteria_family_variants` about 7x faster); the manifest reads the pinned
  library commit from the install metadata; the library proposes same-tree candidates by default
  (`exclure_meme_arbre=True` to opt out; RQ1 is unaffected, every query being a clone in its own tree).
- **RQ2 k values** are now k=0/1/2 local and k=0..3 hosted (ADR 0013 notes the change).

## Working notes

- Orchestrate with cheap agents (Sonnet for code and review, Haiku for sweeps) and recount every
  number an agent reports with a script before it reaches a document.
- Agents and their child processes stop when the session ends; use `nohup` for long jobs.
- Wording: "old method (`criteria_family`)" in project docs ("existing system" only in the report);
  "family decided it"; different parents suggest, never prove, different people.
