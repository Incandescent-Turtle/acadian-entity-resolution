# RQ2: verification

> Given a candidate pair, does an LLM answer match / not_match / insufficient better, and cite
> its evidence more faithfully, with the family neighbourhood (k=2) than with the two records
> alone (k=0)?

This file is the single home for the RQ2 design, pair sources, protocol, models, prompt,
analysis plan and how to run it. RQ1 is in [RQ1.md](RQ1.md); status is in
[PROGRESS.md](PROGRESS.md). Labelling is complete and the hosted run is finished; see "Results" for what exists so far.

## Pairs: six sources, 190 pairs

190 real pairs (150 was the floor promised in Milestone 2), hand-labelled, kept separate
from the RQ1 clones. A pair comes from one of six sources; each pair records its `source`
(the first source that proposed it) and `other_sources`. Changes from Milestone 2: pairs come
from several sources rather than only RQ1 rankers' top results, so the set holds easy matches,
hard matches and pairs where the family is likely to disagree.

| # | Source | Quota | Chosen with family information? | Names compared | Purpose |
|---|---|---|---|---|---|
| 1 | `shared_citation`: same source title, `PAGE`, fact and full date (the library's `paires_meme_citation`); different trees only | 40 | no | not used to choose | likely matches, some with different names |
| 2 | `tfidf_names_differ`: top `top_n` (3) own-facts `tfidf` candidates of `n_queries` (300) sampled real-named people, kept when the normalised names differ | 50 | no | exact: the filter exists to collect differently written names | mixed; names do not settle it |
| 3 | `old_method`: `person_comparisons` pairs with `n_criteria >= 4` | 30 | **yes**: 3 of the old method's 7 criteria are spouse, parents and children (previously undocumented) | identical by construction | mostly easy matches |
| 4 | `same_name_year_diff_parents`: same name and birth year, both with a named parent of a comparable role, and no parent of one the same as a parent of the other | 30 | **yes**: chosen by parents | graded: identical or variant counts as the same name, for the people and the parents; only parents of the same role are compared; both sides must have a comparable parent | probably mostly non-matches, not certain (see below) |
| 5 | `random_same_surname`: random pairs sharing a surname up to variants | 20 | no | surname variants | clear non-matches |
| 6 | `tfidf_family_only`: in the top 3 of `tfidf_family` but not of plain `tfidf`, same query sample as source 2 (ADR 0012) | 20 | **yes**: found only through relatives' names | as written (text) | pairs only the family brings up |

- Same-tree pairs are allowed (duplicates exist inside trees) and flagged `same_tree`; source 1 is
  cross-tree only, because inside one tree shared citations are mostly siblings and spouses on the
  same register page (data facts in [DATASET_NOTES.md](DATASET_NOTES.md)). No self pairs. Ignored
  trees are absent from the snapshot, and the RQ1 clone trees exist only inside the benchmark.
- Placeholder names never enter a name-based source.
- A source below its quota passes the shortfall to the next ones. A pair found by several sources
  keeps the first. The file order is shuffled so the labeller does not see sources in blocks.
- The candidates come from rankers that do not see family (sources 1, 2, 5), because a
  family-aware ranker proposes pairs whose families already agree, which favours k=2. Sources 3, 4
  and 6 use family information on purpose and are reported apart (below). Source 4's different
  parents suggest different people but do not prove it (caveat in
  [DATASET_NOTES.md](DATASET_NOTES.md)); the hand label decides, not the source. The aim was roughly
  40–50% matches among decided pairs; the labelled share is 55 of 152 (36%).
- **The 190-pair candidate file is frozen as the labelled set.** `rq2-candidates` refuses to
  overwrite it. A label belongs to the pair, whatever later changes in how pairs are found; tags
  are recomputed with `rq2-retag`, never by regenerating pairs. The labeller refuses labels whose
  `pair_id` now names a different pair, and backs up the labels file at start.
- Name tag per pair, `name_relation`: the lowercase level of the graded name comparison of the two
  records' own names: `identical`, `variant`, `variant_ambiguous`, `subset`, `phonetic`,
  `partial`, `none` (ADR 0015). It is computed for the analysis and for the prompt; the sources
  decide on their own what counts as the same.

## Labelling protocol

Labelling is complete. Of the 190 pairs, 55 are `match`, 97 `not_match` and 38 `unsure`, so 152 are
decided. By source (match / not_match / unsure): `old_method` 30/0/0; `same_name_year_diff_parents`
1/27/2; `shared_citation` 23/16/1; `tfidf_names_differ` 0/28/22; `random_same_surname` 0/16/4;
`tfidf_family_only` 1/10/9. The three family-blind sources (the headline group, 110 pairs) hold 83
decided pairs, 23 of them matches (all from `shared_citation`), and 27 `unsure`; the family-informed
group holds 69 decided pairs, 32 of them matches. "Family decided it" was ticked on 81 pairs (it also
counts the spouse as family, and is a rough judgement), and 62 pairs are same-tree.

- One labeller marks each pair `match` / `not_match` / `unsure`, and whether the family decided it
  ("family decided it", field `family_decisive`; any relative the page shows counts, the spouse
  included, not only parents and children): labels are made with the whole tree visible,
  which can favour k=2. `unsure` pairs are kept but excluded from precision and recall.
- The labelling page (`labeller/`, stdlib only, 127.0.0.1) shows both records and their families side
  by side, one pair per block, and **hides each pair's source, name tag and same-tree flag** (blind
  labelling). Keys: **m** match, **n** not a match, **u** unsure (each saves and moves on); **← / →**
  previous / next. Tick "family decided it" and type a note *before* pressing the key. Notes of the
  form `variant: x = y` record name variants missing from the library table; they are reviewed
  before being added. Going back shows the saved answer. It resumes at the first unlabelled pair.
- Effort: 1–2 minutes a pair, 3–5 hours for 190. There was one labeller; a second labeller on about
  40 pairs, for Cohen's kappa, was optional and is not done.
- The identifiers and labels, without names or notes, are committed in [`pairs/`](../pairs/README.md) (batch 1: `rq2_labelled_pairs.csv`; batch 2: `rq2_batch2_labelled_pairs.csv`).
- Format, one JSON object per line (`data/rq2/labelled_pairs.jsonl`, never committed):
  ```json
  {"pair_id": "p0001", "tree_a": 12, "id_a": "I345", "tree_b": 40, "id_b": "I77",
   "label": "match", "family_decisive": false, "labeller": "RM",
   "notes": "same parents, baptism 2 days apart", "source": "shared_citation",
   "other_sources": [], "same_tree": false, "name_relation": "variant"}
  ```

## Conditions and models

| Model | Where | k | Status | Notes |
|---|---|---|---|---|
| gpt-4.1-mini via OpenRouter (`configs/rq2_openai_compat.yaml`) | hosted | 0, 1, 2, 3 | complete: 760 calls, all 190 pairs | 0.40 / 1.60 $ per 1M tokens, JSON mode and seed supported; about $1.30 for k=0..3 over 190 pairs; budget well under $10 |
| Llama-3.1-8B-Instruct, Q4_K_M | local, Ollama (`configs/rq2_ollama.yaml`) | 0, 1, 2 | in progress: k=0 and 2 on the 152 decided pairs first; unsure pairs and k=1 added afterwards with resume | larger `num_ctx` possible |
| Llama-3.1-8B-Instruct, Q4_K_M (Ollama library build) | remote GPU notebook, replayed (`configs/rq2_llama_replay.yaml`, run `rq2_llama_kaggle`) | 0, 1, 2 | in progress: 570 exported prompts | cross-check of the local Llama run where they overlap |
| Jellyfish-8B (data-wrangling Llama-3 fine-tune, CC BY-NC 4.0), Q4_K_M | remote GPU notebook, replayed (`configs/rq2_ollama_jellyfish_replay.yaml`, run `rq2_ollama_jellyfish`) | 0, 1, 2 | in progress: 570 exported prompts | capped at an 8k context; the local config `configs/rq2_ollama_jellyfish.yaml` is the same model served by Ollama |

The 570 prompts per notebook run are 190 pairs at k=0, 1 and 2. The report states which run
produced which number. The builds differ between routes (the notebook serves its own Ollama and
GGUF build on other hardware), so where a local and a notebook run of the same model overlap, they
are a cross-check, not an exact replication.

Milestone 2 promised k=0 versus k=2; k=1 was added to get a k=0/1/2 curve like RQ1's, and k=3 is
hosted-only because the prompts outgrow an 8k context. Measured prompt lengths over the 190 pairs
(approximate tokens, median / 90th percentile / max): k=0 427 / 505 / 624; k=1 896 / 1,783 / 3,072;
k=2 2,532 / 5,241 / 8,797; k=3 6,451 / 15,186 / 37,849. Seven pairs exceed about 7,000 tokens at
k=2: use a larger context for Llama; a prompt that fills the window is stored as `overflow`, kept out of the metrics and counted (see Metrics).
Temperature is 0, the model version is pinned in the config, and raw replies are kept. Ollama
truncates silently, so `rq2.backend.num_ctx` is set (8192 in the Ollama configs) and the backend
raises if a prompt fills the window.

Model facts: the RichardErkhov Jellyfish GGUF (pre-tokenizer `smaug-bpe`) produced unusable output
in our tests, even with its documented raw prompt; the notebook run uses `mradermacher/Jellyfish-8B-GGUF`
(`Jellyfish-8B.Q4_K_M.gguf`, 4.92 GB). As a last resort,
convert the official safetensors (16 GB) with llama.cpp. `ollama pull hf.co/…` can fail with
"EOF" on some Ollama versions; download the file and use the Modelfile instead.

### Running a model on a remote GPU notebook

Export the exact prompts, run them in the notebook, copy the replies back, and score them locally:

```bash
uv run python scripts/rq2_export_prompts.py --config configs/rq2_ollama_jellyfish_replay.yaml   # -> data/rq2/remote/prompts.jsonl
# in the notebook: upload prompts.jsonl, remote/run_ollama.py and the Modelfile, then
python run_ollama.py --prompts prompts.jsonl --out replies.jsonl --model-tag jellyfish-8b \
    --hf-repo mradermacher/Jellyfish-8B-GGUF --hf-file Jellyfish-8B.Q4_K_M.gguf \
    --modelfile Jellyfish-8B.Modelfile --install-ollama
# copy replies.jsonl to data/rq2/remote/jellyfish_replies.jsonl, then
acadian-er rq2 --config configs/rq2_ollama_jellyfish_replay.yaml
```

The runner sends the same request as `OllamaBackend` and can be re-run to resume. The `replay`
backend looks each reply up by the hash of the prompt and goes through the normal scoring; a
prompt without a reply aborts the run, and a flagged overflow is counted as one. The model build is
whatever the notebook served, so the report names it. Real names leave the machine this way: the
prompts go in a private dataset and private notebooks, which are deleted after the replies are
downloaded.

**Hosted-provider privacy checklist** (before the first hosted call): in the OpenRouter privacy
settings turn off training on prompts and turn on the data-safety setting (the hosted run was made with training off and the data-safety setting on; the exact wording of each setting is not recorded here); put `OPENROUTER_API_KEY` in
`.env` (never committed). Hosted calls also send real names to the provider.

## Results

Status of the runs (2026-12-18, evening). Every number below is copied by script from the pooled
runs' `summary_by_group.csv` and `paired_k_comparison.csv`; the batch-1 rows of a pooled run equal
the batch-1 run's own tables.

| Model / route | k | Pairs | Run (results/…) | Status |
|---|---|---|---|---|
| gpt-4.1-mini, hosted | 0–3 | batch 1 (190) | `rq2_openai_compat` | complete (retagged name tags) |
| gpt-4.1-mini, hosted | 0–3 | batch 2 (200) | `rq2_batch2` | complete |
| gpt-4.1-mini, hosted | 0–3 | pooled | `rq2_pooled` | complete (replies reused, 0 calls) |
| Llama-3.1-8B, notebook | 0–2 | batch 1 | `rq2_llama_kaggle` | complete (8 long k=2 prompts rerun at 16k) |
| Llama-3.1-8B, notebook | 0–2 | batch 2 | `rq2_b2_llama_kaggle` | complete (`num_ctx` 16384) |
| Llama-3.1-8B, notebook | 0–2 | pooled | `rq2_pooled_llama_kaggle` | complete |
| Llama-3.1-8B, local | 0–2 | batch 1 | `rq2_ollama` | stopped at 163 replies (k=0, 2), not scored; cross-check only |
| Jellyfish-8B, notebook | 0–2 | batch 1 | `rq2_jellyfish_kaggle` | replies in; 12 Ollama timeouts being rerun; not scored |
| Jellyfish-8B, notebook | 0–2 | batch 2 | — | running on Kaggle in two shards |

Groups (fixed before any run, see Analysis plan): `headline` = batch-1 family-blind sources 1, 2, 5;
`family_informed` = batch-1 sources 3, 4, 6; `batch2` = all batch-2 pairs (family-blind sources,
ADR 0019); `pooled_main` = headline + batch2. Unsure pairs are run but never scored. Batch-2 labels:
133 match, 63 not_match, 4 unsure.

**F1 by group and k** (precision / recall in brackets; `n` = decided pairs, matches):

| model | group | n (matches) | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|---|
| gpt-4.1-mini, hosted | headline | 83 (23) | 0.930 (1.000 / 0.870) | 0.978 (1.000 / 0.957) | 0.978 (1.000 / 0.957) | 0.978 (1.000 / 0.957) |
| gpt-4.1-mini, hosted | family_informed | 69 (32) | 0.912 (0.861 / 0.969) | 0.984 (1.000 / 0.969) | 0.985 (0.970 / 1.000) | 0.985 (0.970 / 1.000) |
| gpt-4.1-mini, hosted | batch2 | 196 (133) | 0.962 (0.984 / 0.940) | 0.981 (1.000 / 0.962) | 0.981 (1.000 / 0.962) | 0.969 (0.992 / 0.947) |
| gpt-4.1-mini, hosted | pooled_main | 279 (156) | 0.957 (0.986 / 0.929) | 0.980 (1.000 / 0.962) | 0.980 (1.000 / 0.962) | 0.970 (0.993 / 0.949) |
| Llama-3.1-8B, notebook | headline | 83 (23) | 0.780 (0.639 / 1.000) | 0.852 (0.742 / 1.000) | 0.754 (0.605 / 1.000) | — |
| Llama-3.1-8B, notebook | family_informed | 69 (32) | 0.696 (0.533 / 1.000) | 0.713 (0.564 / 0.969) | 0.696 (0.533 / 1.000) | — |
| Llama-3.1-8B, notebook | batch2 | 196 (133) † | 0.922 (0.872 / 0.977) | 0.931 (0.896 / 0.970) | 0.949 (0.910 / 0.992) | — |
| Llama-3.1-8B, notebook | pooled_main | 279 (156) † | 0.897 (0.827 / 0.981) | 0.918 (0.869 / 0.974) | 0.914 (0.846 / 0.994) | — |

† one prompt (p0329, k=2) overflows Llama's 16k window: counted in `n_overflow`, in no metric.

**Paired k=2 minus k=0** (95% bootstrap CI over pairs, 2000 resamples):

| model | group | metric | k=0 | k=2 | difference | 95% CI | pairs |
|---|---|---|---|---|---|---|---|
| gpt-4.1-mini, hosted | headline | f1 | 0.930 | 0.978 | +0.048 | 0.000 to 0.122 | 83 |
| gpt-4.1-mini, hosted | headline | accuracy_on_decided | 0.987 | 0.988 | +0.001 | -0.036 to 0.037 | 83 |
| gpt-4.1-mini, hosted | family_informed | f1 | 0.912 | 0.985 | +0.073 | 0.001 to 0.156 | 69 |
| gpt-4.1-mini, hosted | family_informed | accuracy_on_decided | 0.882 | 0.986 | +0.103 | 0.014 to 0.203 | 69 |
| gpt-4.1-mini, hosted | batch2 | f1 | 0.962 | 0.981 | +0.019 | -0.001 to 0.043 | 196 |
| gpt-4.1-mini, hosted | batch2 | accuracy_on_decided | 0.978 | 0.979 | +0.001 | -0.025 to 0.027 | 196 |
| gpt-4.1-mini, hosted | pooled_main | f1 | 0.957 | 0.980 | +0.023 | 0.003 to 0.048 | 279 |
| gpt-4.1-mini, hosted | pooled_main | accuracy_on_decided | 0.981 | 0.982 | +0.001 | -0.018 to 0.023 | 279 |
| Llama-3.1-8B, notebook | headline | f1 | 0.780 | 0.754 | -0.026 | -0.124 to 0.063 | 83 |
| Llama-3.1-8B, notebook | headline | accuracy_on_decided | 0.843 | 0.819 | -0.024 | -0.120 to 0.060 | 83 |
| Llama-3.1-8B, notebook | family_informed | f1 | 0.696 | 0.696 | +0.000 | -0.045 to 0.047 | 69 |
| Llama-3.1-8B, notebook | family_informed | accuracy_on_decided | 0.594 | 0.594 | +0.000 | -0.087 to 0.087 | 69 |
| Llama-3.1-8B, notebook | batch2 | f1 | 0.921 | 0.949 | +0.028 | -0.000 to 0.056 | 195 |
| Llama-3.1-8B, notebook | batch2 | accuracy_on_decided | 0.887 | 0.928 | +0.041 | -0.000 to 0.082 | 195 |
| Llama-3.1-8B, notebook | pooled_main | f1 | 0.897 | 0.914 | +0.017 | -0.012 to 0.047 | 278 |
| Llama-3.1-8B, notebook | pooled_main | accuracy_on_decided | 0.874 | 0.896 | +0.022 | -0.018 to 0.061 | 278 |

The batch-2 paired rows for Llama use 195 pairs (the overflow pair has no k=2 row), so their k=0
value differs slightly from the table above.

Reading: for the hosted model the gain from family comes at k=1 (spouses and parents) and k=2..3 add
nothing; on batch 2 alone the k=2 minus k=0 interval touches zero, on the pooled main group it is
small but above zero. Llama finds nearly every match (recall near 1) but says match too readily
(lower precision), and its k effect is not distinguishable from zero. The full tables (every metric,
sources, name relation, family_decisive, unsure pairs) are in each run's `report.md`. Scope of
claims: these pairs are a purposive sample (see Analysis plan), so the numbers describe them and are
not an estimate of LLM verification in general.

Batch-2 hosted replies were collected in two sittings: 346 in a pre-run while labelling was still
blind (all pairs marked unsure so every pair ran), and 454 after an OpenRouter credit outage (HTTP
402) was fixed, with the same config and seeds. Since commit 749d582 such backend failures are
stored with `backend_error` and asked again on resume.

## Prompt

One prompt for every model and every k; only the facts differ, with one fixed fact order and
serialisation. The system message tells the model that spelling varies (Marie/Mary,
Comeau/Comeaux, dropped given names, "dit" names are aliases), dates may be approximate, missing
information is not evidence against a match, and that `[name_comparison]` is computed by a program
(identical, variant, subset, phonetic, partial or none), not read from a record. (A bare prompt
made Llama call Jean Doucet / John Doucette born the same year "not a match".) It asks for one
JSON object: `verdict` (`match` / `not_match` / `insufficient`), `evidence` (fact id and value
copied exactly, at most 8) and a one- or two-sentence `rationale`.

Facts have IDs (`A.birth.date`, `B.father.name`, `A.spouse1.mother.name`, …):
- k=0: only the two records' own facts (names, sex, dates and places of events, marriage dates and
  places), no relative's name (ADR 0007).
- k=1, 2, 3: plus every relative within k hops, addressed by role path (`A.father`, `A.spouse1.father`,
  `A.father.child3` for a sibling).
- Every k ends with one computed fact `[name_comparison]`: the graded comparison of the two records'
  own names (given names, surname, overall level), computed by the library with FONEM as the phonetic
  code, from the records' own names only, never from relatives, and identical at every k.

Parsing is tolerant; unparseable replies count as `invalid`.

## Metrics

Per k: precision, recall and F1 for `match` (an `insufficient` on a true match counts as a miss;
`unsure` pairs excluded); decided rate (coverage), accuracy on decided pairs, invalid rate;
faithfulness: the share of citations whose ID exists in the context with a matching value, and
the share of replies whose citations are all faithful. Bootstrap CIs and paired k=2 − k=0
differences as for RQ1 (`evaluation/bootstrap.py`): pairs are resampled, the same resample for
both k, over pairs with a scored row at both k (the others are counted as incomplete). `unsure`
pairs are sent to the model only when `rq2.include_unsure` is true (all three RQ2 configs set it; ADR [0018](decisions/0018-rq2-unsure-run-replay-and-groups.md)). A reply that did not fit the context window
gets verdict `overflow`: it is left out of every metric and counted in `n_overflow` (`n_pairs` =
scored rows). The pairs the labeller marked `unsure` get their own exploratory table: the share of
each verdict per source and k, and whether a pair's verdict changes with k. They have no ground
truth, so these verdicts are never scored as right or wrong. **Retry of broken replies.** A reply is broken when it parses to verdict `invalid` (empty reply,
no JSON object, unknown verdict). It is asked again up to `rq2.backend.retry_invalid` more times
(default 2, every model and config) with a secondary seed: attempt n uses the configured seed + n − 1
(seeds 1 and 2 when the base seed is 0), temperature unchanged. The rule looks only at whether the
reply is usable, never at which verdict a retry would give. A context overflow is not broken and is
never retried. The final reply is the one scored; each record also keeps `attempts`,
`verdict_attempt1` (the first attempt's verdict) and `seed_used`. `remote/run_ollama.py` applies the
same policy (`--retry-invalid`) and writes `attempts` and `first_attempt_broken`; replaying such a
file does not retry again. Every metrics table has `invalid_rate` (final, after retries) next to
`first_attempt_invalid_rate` (before any retry) and `n_retried` (rows with more than one attempt).
On resume, a stored record that used all its attempts is final; older records without `attempts`
that have an empty reply are still retried. A record whose last attempt failed in the backend
(network or HTTP error, for example 402 when the account is out of credit) carries
`backend_error` and is always asked again on resume: it is no answer from the model. The run
prints a warning with the number of such records.

Rerunning about 30 pairs 3 times per hosted model
to measure stability is planned, not done.

## Analysis plan (agreed 2026-12-18)

All 190 pairs are labelled (above); the group sizes below are the decided pairs.
- **Main result:** k=2 versus k=0 on the pairs chosen without family information: source 1
  (shared citation), 2 (TF-IDF, names differ) and 5 (random same surname): 110 pairs, 83 decided, 23 of them matches.
  Because there are only 23 matches, intervals on recall are wide.
- **Reported separately, "pairs chosen with family information":** source 3 (the old method),
  4 (different parents) and 6 (only TF-IDF with family finds it): 69 decided pairs, 32 matches.
- **Source 6 keeps its own question:** TF-IDF needed the family to retrieve these pairs; does the
  LLM need the family (k=2) to verify them, or can it decide from the records alone (k=0)?
- The pooled result over all 152 decided pairs is secondary.
- The 38 `unsure` pairs are an exploratory extra: they are run (ADR 0018) but never scored.
- The k=2 minus k=0 difference is a paired bootstrap over pairs (complete cases, pairs resampled).
  Per pair the smallest correct k is also recorded (`min_correct_k.csv`).
- Break results down by `name_relation` and by "family decided it" (the labeller's term). The
  second is the labeller's rough judgement, made with the whole tree visible, so that breakdown is
  exploratory and carries no headline claim.

**Batch 2 (ADR [0019](decisions/0019-rq2-batch-2.md), fixed 2026-12-18 after the first hosted
results and before any batch-2 label).** 200 more pairs, all family-blind and from different trees:
A more shared citations (quota 100), B the same name (identical or variant) and birth year with no
condition on relatives (60), C the same exact marriage date, sex and birth year (40). No batch-1 pair
is proposed again; ids continue at `p0191`. Labelled blind like batch 1. Reported with the same
metrics and bootstrap for batch 2 alone (`batch2`) and for the pooled main group (`pooled_main`:
batch-1 sources 1, 2, 5 and batch-2 A, B, C), always next to the batch-1 `headline` result.

**Scope of claims.** The 190 pairs are a purposive sample: each source over-represents some kinds
of pair. RQ2 results therefore describe these pairs, broken down precisely. They are not an
estimate of how well an LLM verifies duplicates in general, and the pooled numbers are not
representative of the database. This is a limitation and is stated as one.

**Per-pair retrieval profile** (`acadian-er rq2-profile`, built and tested; still to run: the RQ1
checkpoints it needs now exist). For each labelled pair, record which RQ1 matchers
retrieve it, and at what rank in RQ1's candidate list, querying with each side of the pair. People in
the same tree stay in the list (the library's `exclure_meme_arbre` option is off by default since
2026-12-18; in RQ1 it never mattered, as every query is a clone in its own clone tree).
Outputs: `profile.csv` (pair x matcher x direction) and `profile_summary.csv` (one row per pair,
`found_without_family` = a family-blind matcher ranks it in the top 3). The matchers are grouped as:
- family-blind (k=0): `exact_name`, `criteria_own`, `tfidf`, `tfidf_variants`,
  `sentence_transformer(_variants)`, `rgcn_k0`;
- family-aware: `criteria_family`, `criteria_family_variants`, `tfidf_family(_variants)`,
  `rgcn_k1`..`rgcn_k3`.

For each pair and model also record the smallest k at which the LLM's verdict is correct (0, 1, 2
or 3, or never). The report then states explicitly which pairs a family-blind matcher already
finds and which only family-aware matchers find, and, within each group, whether the LLM needed
the family (the k that first gave the right verdict). This cross-tabulation is finer than the
per-source split and complements it; the per-source split (main result on sources 1, 2 and 5)
stays the pre-registered headline.

## How to run

Set up the backend first (README, "GPU and local LLM setup"; `uv run python scripts/check_setup.py
--config configs/rq2_ollama.yaml`). `rq2.backend.kind` is `fake` (deterministic, offline; tests and
`rq2-synthetic`), `ollama`, `replay` (replies exported from a notebook), or `openai_compat` (`base_url`, `model`, `api_key_env`; OpenRouter is
`https://openrouter.ai/api/v1`; a vLLM or llama.cpp server on a cluster is
`http://<host>:<port>/v1`).

```bash
# 1) propose ~190 pairs from the six sources (quotas in rq2.candidate_sources); about 1 min
acadian-er rq2-candidates --config configs/rq2_ollama.yaml   # -> data/rq2/candidates_to_label.jsonl (refuses to overwrite)
#    batch 2 (ADR 0019): own config and files; --dry-run counts the pools and writes nothing
acadian-er rq2-candidates --config configs/rq2_batch2.yaml [--dry-run]   # -> data/rq2/batch2_candidates_to_label.jsonl
# 2) hand-label in the browser, http://127.0.0.1:8765 (batch 2: --config configs/rq2_batch2.yaml)
uv run python labeller/serve.py --config configs/rq2_ollama.yaml [--port 8765]   # -> data/rq2/labelled_pairs.jsonl
# 3) recompute name tags after a change to the name comparison; writes *.retagged.jsonl, frozen files untouched
acadian-er rq2-retag --config configs/rq2_ollama.yaml
# 4) verify with the LLM at every k in rq2.ks
acadian-er rq2 --config configs/rq2_ollama.yaml              # local; or rq2_ollama_jellyfish.yaml
uv run --env-file .env acadian-er rq2 --config configs/rq2_openai_compat.yaml   # hosted; the code does not read .env itself
acadian-er rq2 --config configs/rq2_llama_replay.yaml        # score notebook replies (see above); or rq2_ollama_jellyfish_replay.yaml
uv run --env-file .env acadian-er rq2 --config configs/rq2_pooled.yaml        # batch 1 + batch 2 (rq2.extra_labels_paths)
# development only: ground-truth synthetic pairs, to test prompts and backends; never report these numbers
acadian-er rq2-synthetic --config configs/dev_synthetic.yaml
```

To continue an interrupted `rq2` run, or to add pairs or a k to a finished one, set `rq2.resume: true` (or add it to the config). Records already in
`responses.jsonl` are reused without a model call when their prompt hash is unchanged and they are not an error or overflow; the rest are run. Replies are flushed to disk after every call.

The log of `rq2-candidates` prints per source the quota, target, pairs available, proposed (drawn,
including duplicates), kept (new) and same-tree. Run `rq2-synthetic` with each backend before the
first real run.

| Output (`results/<name>/rq2/`) | Content |
| --- | --- |
| `responses.jsonl` | per pair and k: pair metadata (source, name relation, …; never in the prompt), verdict, cited evidence, unsupported citations, raw reply, prompt hash |
| `summary.csv`, `report.md` | the metrics above, per k, with `n_overflow`; the report also holds the tables below |
| `summary_by_group.csv` | per k for `headline`, `family_informed`, `batch2`, `pooled_main`, `all` (Analysis plan; a group with no pairs in the run is absent) |
| `summary_by_source.csv` | per k and pair source |
| `summary_by_name_relation.csv`, `summary_by_family_decisive.csv` | per k; exploratory |
| `paired_k_comparison.csv` | k=2 − k=0 for precision, recall, F1, accuracy on decided: difference, 95% bootstrap CI (`rq2.bootstrap_resamples`, 0 disables), `n_pairs`, `n_incomplete` |
| `summary_unsure.csv`, `unsure_by_k.csv` | only when `unsure` pairs were run: verdict counts and shares per source and k; per pair, the verdict at each k and whether it changes (keys and verdicts only; exploratory, not scored) |
| `min_correct_k.csv` | per pair, the smallest k with a correct verdict (empty = none) |

Model and server versions are pinned in the config; `manifest.json` records the commits. The
faithfulness check stays exact on purpose (a quoting check).

## Threats to validity

- **Label quality and bias.** One labeller, and some hard pairs are inherently uncertain; pairs are
  marked `unsure` rather than forced. Labels are made with the whole tree visible, which may favour
  k=2, hence "family decided it" per label.
- **Pair selection.** Sources 3, 4 and 6 are chosen with family information; only 1, 2 and 5 are not.
  Even those are not clean: shared citations and "names differ" pairs can be different people.
  The mix is built to be hard and varied, not a random sample of real duplicate candidates.
- **LLM non-determinism and contamination.** Even at temperature 0 outputs can vary between runs
  and server versions; versions are recorded and raw replies saved. Public genealogies could appear
  in a model's pretraining data.
- **Quantisation, context and builds.** The local models are 4-bit quantised and have an 8k
  context, so the longest prompts can overflow (counted, not scored). Hosted, local and notebook
  runs differ in precision, hardware and server build, so their numbers are not directly comparable
  beyond the stated cross-check.
- **Prompt hint.** The `[name_comparison]` fact gives every k the same name help; it is computed
  from the own names only, so it does not leak family information, but it does tell the model that a
  variant is the same name.
- **Real names leave the machine** for the hosted model (OpenRouter, with training turned off and
  its data-safety setting on) and for the notebook route (private dataset and private notebooks,
  deleted after the replies are downloaded).
- **Resampling unit.** The bootstrap resamples pairs; pairs are not independent (a match implies
  matches among relatives, PROGRESS.md), so intervals are somewhat optimistic.
- **Same definition of attribute-only as RQ1** (the person's own facts), so the two answers are
  comparable.
