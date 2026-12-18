# Progress

The single home for status: what is done, what is running, what comes next, and what is open.
Designs live in [RQ1.md](RQ1.md) and [RQ2.md](RQ2.md), data facts in
[DATASET_NOTES.md](DATASET_NOTES.md), choices in [decisions/](decisions/). Last updated 2026-12-18.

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

**RQ1** (all numbers predate the name-variant redesign; see [RQ1.md](RQ1.md))
- Full runs at clone depths 1 and 2 with bootstrap CIs, failure cases, `criteria_own` /
  `criteria_family` (ADR 0011), `tfidf_family` (ADR 0012) and R-GCN k=3 (ADR 0013).
- Name-search study (RQ1 part 1, ADR 0010) with name-independent pair sets and two blind checks.

**Name-variant redesign (ADR 0015): implemented and tested, not run.** The library's graded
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
- **RQ1 rerun** (the user launches it): all methods, R-GCN k=0..3 retrained, clone depths 1, 2 and 3.
  Every RQ1 number in the docs and in `../report/REPORT_NOTES.md` is replaced afterwards.

## Next steps, in order

1. Review and commit the uncommitted work in both repos (the user reviews; the user is the only
   author; never push without permission). `pyproject.toml` / `uv.lock` currently point at the
   local library as an editable install: before the project commit, commit and push the library,
   bump the pin and restore the git dependency. `results/*_before_*` directories hold earlier
   results for comparison; keep them for now.
2. Finish labelling. Review the `variant: x = y` notes and add accepted variants to the library
   table (user-approved).
3. RQ1 rerun, then replace the tables in RQ1.md and REPORT_NOTES.md. Depth-3 clones with k=3 are the
   fair k=3 test.
4. RQ2 runs: `rq2-synthetic` with each backend to test the prompt (never report those numbers), then
   `rq2` on the labelled pairs. Decide the long-prompt handling (7 pairs exceed about 7,000 tokens at
   k=2: larger `num_ctx` for Llama, skip or truncate for Jellyfish and report it). Build the small
   export/import step for the Kaggle notebook plan; fix the Jellyfish GGUF (RQ2.md, "Conditions and
   models"). Remind the user of the hosted privacy checklist before the first hosted call.
5. **Per-pair retrieval profile** (after the RQ1 rerun): for each labelled pair, which family-blind and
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

## Resolved

- **R-GCN k=1/k=2 shift when k=3 was added** (−.0025 on t2; exactly one query, rank 1 to 2, at both
  clone depths): caused by adding "elise" to the library's name table after the k=0..2 checkpoints
  were trained. `evaluate` rebuilds features with the current library, so the old checkpoints saw
  different features. Reproduced by removing "elise". The k=3 model saw the new features, so the k=3
  versus k=2 comparison was not like for like either. Fix: run manifests now record the library
  commit and dirty state, and the rerun retrains everything.
- **Jellyfish tokenizer problem:** the first community GGUF was unusable; use the
  `mradermacher/Jellyfish-8B-GGUF` file (RQ2.md).
- **RQ2 k values** are now k=0/1/2 local and k=0..3 hosted (ADR 0013 notes the change).

## Working notes

- Orchestrate with cheap agents (Sonnet for code and review, Haiku for sweeps) and recount every
  number an agent reports with a script before it reaches a document.
- Agents and their child processes stop when the session ends; use `nohup` for long jobs.
- Wording: "old method (`criteria_family`)" in project docs ("existing system" only in the report);
  "family decided it"; different parents suggest, never prove, different people.
