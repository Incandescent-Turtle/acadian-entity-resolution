# Progress

The single home for status: what is done, what is running, what comes next, and what is open.
Designs live in [RQ1.md](RQ1.md) and [RQ2.md](RQ2.md), data facts in
[DATASET_NOTES.md](DATASET_NOTES.md), choices in [decisions/](decisions/). Last updated 2026-12-18 (second session).

## Start here (next session)

Library `package-module` and project `main` are pushed; the project pins the library by commit.
Nothing in this repo is committed since 2026-12-18 (docs, configs, `benchmark/` split, tests and two
scripts are uncommitted; the user reviews and commits).

**RQ1 state.**
- The full rerun finished on 2026-12-18 (`scripts/run_rq1_all.sh`, `results/logs/rq1_all.status`, no
  errors, about 3.5 hours). Tables in [RQ1.md](RQ1.md), "Results".
- **The benchmark is saturated** (most tiers MRR near 1.0, no query missed by every method), so it
  cannot show when family fails. Decision (ADR [0017](decisions/0017-combined-damage-tiers-and-checkpoint-reuse.md)):
  three combined-damage tiers `m1_mild`, `m2_moderate`, `m3_severe` damage the anchor and its relatives
  together. Built, tested, in the three real configs.
- **Running (launched 2026-12-18 12:35, in the background):** `scripts/run_rq1_reuse.sh
  configs/rq1_webtrees.yaml` (depth 1; benchmark, evaluate, no-blocking search; no retraining).
  Progress: `cat results/logs/rq1_reuse.status`; step logs `results/logs/reuse_rq1_webtrees_*.log`.
  When it says ALL DONE, read `results/rq1_webtrees/rq1/report.md` (tiers m1..m3) and
  `rq1_unblocked/report.md`, then replace the m-tier lines in RQ1.md "Results" and REPORT_NOTES.md.
  If misses appear, run depths 2 and 3 the same way; if they stay saturated, make the ladder harsher
  (`MIX_LEVELS` in `benchmark/mix.py`) and rerun.
- Nameless-record suggestions (`rq1_unblocked/nameless_candidates.csv`): 87% of first suggestions are
  in the query's own tree and the methods disagree, so they are leads, not results (RQ1.md). To make
  them useful: restrict candidates to other trees, review a sample by hand.
- Still open: R-GCN timing at k=3 (the whole sequence took about 3.5 hours; per-step times in
  `results/logs/rq1_all.status`), `failures.md` not re-read after the rerun, the name-search study not
  rerun after the redesign, optional checkpoint reuse inside `run_rq1` (item 9; the reuse script covers
  the add-a-tier case only).
- The Hugging Face "unauthenticated requests" warning in the logs is harmless (the model hub is asked
  whether the cached sentence model is current); `HF_HUB_OFFLINE=1` silences it (RQ1.md).

**RQ2 (a new agent plans it next).** Everything RQ2 needs is under "Done / RQ2 preparation" and
"Next steps" below and in [RQ2.md](RQ2.md): 190 frozen candidate pairs, labelling page, prompts for
k=0..3, backends, the analysis split agreed 2026-12-18 (headline k=2 vs k=0 on family-blind sources 1,
2, 5). Waiting on: hand labelling, the per-pair retrieval profile (`rq2-profile`, needs the RQ1 tables,
which exist now), the hosted privacy checklist before any OpenRouter call, and the long-prompt
decision.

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
- Labelling page, `rq2-retag`, prompts for k=0..3, backends (fake, Ollama, OpenAI-compatible), configs
  for the three models, prompt lengths per k and hosted cost (about $1.30) measured.
- Analysis plan agreed (2026-12-18), including the scope of claims and the per-pair retrieval profile.

## In progress

- **Hand labelling** of the 190 pairs (`labeller/`).
- **RQ1 combined-damage run (depth 1, no retraining)**, launched 2026-12-18 12:35 in the background; see "Start here".

## Next steps, in order

1. ~~Build the no-blocking mode and the name-removed tier~~ (done, see "Start here").
2. Finish labelling. Review the `variant: x = y` notes and add accepted variants to the library
   table (user-approved).
3. ~~RQ1 rerun and tables~~ (done 2026-12-18). Next for RQ1: read the m1..m3 results (running), harden
   the ladder if still saturated, read `failures.md`, add a cross-tree filter for the nameless
   suggestions.
4. RQ2 runs: `rq2-synthetic` with each backend to test the prompt (never report those numbers), then
   `rq2` on the labelled pairs. Decide the long-prompt handling (7 pairs exceed about 7,000 tokens at
   k=2: larger `num_ctx` for Llama, skip or truncate for Jellyfish and report it). Build the small
   export/import step for the Kaggle notebook plan; fix the Jellyfish GGUF (RQ2.md, "Conditions and
   models"). Remind the user of the hosted privacy checklist before the first hosted call.
5. **Per-pair retrieval profile** (`acadian-er rq2-profile`, built and tested; run after the RQ1
   rerun; a stage that writes the cross-table per model is still to wire): for each labelled pair, which family-blind and
   family-aware matchers retrieve it and at what rank, plus the smallest k at which each model's
   verdict is correct; the report states this explicitly and notes that the RQ2 results describe a
   purposive sample, not LLM verification in general (RQ2.md, "Analysis plan").
6. After labelling: (a) a "realistic mix" damage tier for RQ1 at rates measured on the labelled real
   matches; (b) redo the name-search study on the labelled matches and on purified name-independent
   sets (also require a matching birth place or spouse birth year).
7. Report: fill the remaining sections (`../report/REPORT_NOTES.md`); mention in the ethics part that
   real names leave the machine for the hosted model and the Kaggle notebook.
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
- **Jellyfish GGUF:** the RichardErkhov community GGUF produced unusable output; the
  `mradermacher/Jellyfish-8B-GGUF` file is untested (check its metadata first; RQ2.md).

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
