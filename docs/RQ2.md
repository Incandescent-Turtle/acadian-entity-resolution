# RQ2: verification

> Given a candidate pair, does an LLM answer match / not_match / insufficient better, and cite
> its evidence more faithfully, with the family neighbourhood (k=2) than with the two records
> alone (k=0)?

This file is the single home for the RQ2 design, pair sources, protocol, models, prompt,
analysis plan and how to run it. RQ1 is in [RQ1.md](RQ1.md); status is in
[PROGRESS.md](PROGRESS.md). No RQ2 result on real pairs exists yet.

## Pairs: six sources, 190 pairs

About 190 real pairs (150 is the floor promised in Milestone 2), hand-labelled, kept separate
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
  [DATASET_NOTES.md](DATASET_NOTES.md)); the hand label decides, not the source. Aim: roughly
  40–50% matches among 150–200 labelled pairs; the real share is known only after labelling.
- **The 190-pair candidate file is frozen as the labelled set.** `rq2-candidates` refuses to
  overwrite it. A label belongs to the pair, whatever later changes in how pairs are found; tags
  are recomputed with `rq2-retag`, never by regenerating pairs. The labeller refuses labels whose
  `pair_id` now names a different pair, and backs up the labels file at start.
- Name tag per pair, `name_relation`: the lowercase level of the graded name comparison of the two
  records' own names: `identical`, `variant`, `variant_ambiguous`, `subset`, `phonetic`,
  `partial`, `none` (ADR 0015). It is computed for the analysis and for the prompt; the sources
  decide on their own what counts as the same.

## Labelling protocol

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
- Effort: 1–2 minutes a pair, 3–5 hours for 190. Optionally a second labeller (for example someone
  at the Centre acadien) on about 40 pairs, for Cohen's kappa.
- The identifiers and labels, without names or notes, are committed in [`pairs/`](../pairs/README.md).
- Format, one JSON object per line (`data/rq2/labelled_pairs.jsonl`, never committed):
  ```json
  {"pair_id": "p0001", "tree_a": 12, "id_a": "I345", "tree_b": 40, "id_b": "I77",
   "label": "match", "family_decisive": false, "labeller": "RM",
   "notes": "same parents, baptism 2 days apart", "source": "shared_citation",
   "other_sources": [], "same_tree": false, "name_relation": "variant"}
  ```

## Conditions and models

| Model | Where | k | Notes |
|---|---|---|---|
| Jellyfish-8B (data-wrangling Llama-3 fine-tune, CC BY-NC 4.0), Q4_K_M | local, Ollama (`configs/rq2_ollama_jellyfish.yaml`) | 0, 1, 2 | capped at an 8k context |
| Llama-3.1-8B-Instruct, Q4_K_M | local, Ollama (`configs/rq2_ollama.yaml`) | 0, 1, 2 | larger `num_ctx` possible |
| gpt-4.1-mini via OpenRouter (`configs/rq2_openai_compat.yaml`) | hosted | 0, 1, 2, 3 | 0.40 / 1.60 $ per 1M tokens, JSON mode and seed supported; about $1.30 for k=0..3 over 190 pairs; budget well under $10 |

Milestone 2 promised k=0 versus k=2; k=1 was added to get a k=0/1/2 curve like RQ1's, and k=3 is
hosted-only because the prompts outgrow an 8k context. Measured prompt lengths over the 190 pairs
(approximate tokens, median / 90th percentile / max): k=0 427 / 505 / 624; k=1 896 / 1,783 / 3,072;
k=2 2,532 / 5,241 / 8,797; k=3 6,451 / 15,186 / 37,849. Seven pairs exceed about 7,000 tokens at
k=2: use a larger context for Llama, and for Jellyfish skip or truncate them and report it.
Temperature is 0, the model version is pinned in the config, and raw replies are kept. Ollama
truncates silently, so `rq2.backend.num_ctx` is set (8192 in the Ollama configs) and the backend
raises if a prompt fills the window.

Model facts: the RichardErkhov Jellyfish GGUF (pre-tokenizer `smaug-bpe`) produced unusable output
in our tests, even with its documented raw prompt; use `mradermacher/Jellyfish-8B-GGUF`
(`Jellyfish-8B.Q4_K_M.gguf`, 4.92 GB) and check its metadata on the Hub first. As a last resort,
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
whatever the notebook served, so the report names it. Real names leave the machine this way: say so
in the report's ethics part.

**Hosted-provider privacy checklist** (before the first hosted call): in the OpenRouter privacy
settings turn off "allow training" and turn on Zero Data Retention; put `OPENROUTER_API_KEY` in
`.env` (never committed). Hosted calls also send real names to the provider: mention it in the
report's ethics part.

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
pairs are sent to the model only when `rq2.include_unsure` is true. A reply that did not fit the context window
gets verdict `overflow`: it is left out of every metric and counted in `n_overflow` (`n_pairs` =
scored rows). The pairs the labeller marked `unsure` get their own exploratory table: the share of
each verdict per source and k, and whether a pair's verdict changes with k. They have no ground
truth, so these verdicts are never scored as right or wrong. Rerun about 30 pairs 3 times per hosted model
to measure stability.

## Analysis plan (agreed 2026-12-18)

Label all 190 pairs.
- **Main result:** k=2 versus k=0 on the pairs chosen without family information: source 1
  (shared citation), 2 (TF-IDF, names differ) and 5 (random same surname), 110 pairs.
- **Reported separately, "pairs chosen with family information":** source 3 (the old method),
  4 (different parents) and 6 (only TF-IDF with family finds it).
- **Source 6 keeps its own question:** TF-IDF needed the family to retrieve these pairs; does the
  LLM need the family (k=2) to verify them, or can it decide from the records alone (k=0)?
- The pooled result over all 190 pairs is secondary.
- Break results down by `name_relation` and by "family decided it" (the labeller's term). The
  second is the labeller's rough judgement, made with the whole tree visible, so that breakdown is
  exploratory and carries no headline claim.

**Scope of claims.** The 190 pairs are a purposive sample: each source over-represents some kinds
of pair. RQ2 results therefore describe these pairs, broken down precisely. They are not an
estimate of how well an LLM verifies duplicates in general, and the pooled numbers are not
representative of the database. This is a limitation and is stated as one.

**Per-pair retrieval profile** (`acadian-er rq2-profile`, built and tested; run after the RQ1
rerun, since it uses the RQ1 checkpoints). For each labelled pair, record which RQ1 matchers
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
`rq2-synthetic`), `ollama`, or `openai_compat` (`base_url`, `model`, `api_key_env`; OpenRouter is
`https://openrouter.ai/api/v1`; a vLLM or llama.cpp server on a cluster is
`http://<host>:<port>/v1`).

```bash
# 1) propose ~190 pairs from the six sources (quotas in rq2.candidate_sources); about 1 min
acadian-er rq2-candidates --config configs/rq2_ollama.yaml   # -> data/rq2/candidates_to_label.jsonl (refuses to overwrite)
# 2) hand-label in the browser, http://127.0.0.1:8765
uv run python labeller/serve.py --config configs/rq2_ollama.yaml [--port 8765]   # -> data/rq2/labelled_pairs.jsonl
# 3) recompute name tags after a change to the name comparison; writes *.retagged.jsonl, frozen files untouched
acadian-er rq2-retag --config configs/rq2_ollama.yaml
# 4) verify with the LLM at every k in rq2.ks
acadian-er rq2 --config configs/rq2_ollama.yaml              # or rq2_ollama_jellyfish.yaml, rq2_openai_compat.yaml
# development only: ground-truth synthetic pairs, to test prompts and backends; never report these numbers
acadian-er rq2-synthetic --config configs/dev_synthetic.yaml
```

To continue an interrupted `rq2` run, set `rq2.resume: true` (or add it to the config). Records already in
`responses.jsonl` are reused without a model call when their prompt is unchanged and they are not an error or overflow; the rest are run.

The log of `rq2-candidates` prints per source the quota, target, pairs available, proposed (drawn,
including duplicates), kept (new) and same-tree. Run `rq2-synthetic` with each backend before the
first real run.

| Output (`results/<name>/rq2/`) | Content |
| --- | --- |
| `responses.jsonl` | per pair and k: pair metadata (source, name relation, …; never in the prompt), verdict, cited evidence, unsupported citations, raw reply, prompt hash |
| `summary.csv`, `report.md` | the metrics above, per k, with `n_overflow`; the report also holds the tables below |
| `summary_by_group.csv` | per k for `headline`, `family_informed`, `all` (Analysis plan) |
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
- **Quantisation and context.** The local models are 4-bit quantised and have an 8k context, so the
  longest k=2 prompts are truncated or skipped for them.
- **Prompt hint.** The `[name_comparison]` fact gives every k the same name help; it is computed
  from the own names only, so it does not leak family information, but it does tell the model that a
  variant is the same name.
- **Real names leave the machine** for the hosted model and the Kaggle notebook.
- **Same definition of attribute-only as RQ1** (the person's own facts), so the two answers are
  comparable.
