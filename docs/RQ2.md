# RQ2: verification

> Given a candidate pair, does an LLM answer match / not_match / insufficient better, and cite
> its evidence more faithfully, with the family neighbourhood (k=2) than with the two records
> alone (k=0)?

This file is the single home for the RQ2 design, pair sources, protocol, models, prompt,
analysis plan and how to run it. RQ1 is in [RQ1.md](RQ1.md); status is in
[PROGRESS.md](PROGRESS.md). Two labelled batches exist: batch 1, 190 pairs (55 match, 97 not_match,
38 unsure; six sources, below) and batch 2, 200 pairs (133 match, 63 not_match, 4 unsure; family-blind
sources, [ADR 0019](DECISIONS.md#0019)). See "Results" for the scored runs.

## Batch 1: six sources, 190 pairs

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
  labelling). Keys and use: [../labeller/README.md](../labeller/README.md). Notes of the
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

| Model | Where | k | Notes |
|---|---|---|---|
| gpt-4.1-mini via OpenRouter | hosted | 0, 1, 2, 3 | 0.40 / 1.60 $ per 1M tokens, JSON mode and seed supported; about $1.30 for k=0..3 over the 190 batch-1 pairs, US$2.96 in total over both batches |
| Llama-3.1-8B-Instruct, Q4_K_M | local, Ollama | 0, 1, 2 | the run was stopped at 163 replies and is not scored; larger `num_ctx` possible |
| Llama-3.1-8B-Instruct, Q4_K_M (Ollama library build) | remote GPU notebook, replayed | 0, 1, 2 | cross-check of the local Llama run where they overlap |
| Jellyfish-8B (data-wrangling Llama-3 fine-tune, CC BY-NC 4.0), Q4_K_M | remote GPU notebook, replayed | 0, 1, 2 | capped at an 8k context; the local config `configs/rq2_ollama_jellyfish.yaml` is the same model served by Ollama |

Which runs are scored is in "Results"; what is still to run is in [PROGRESS.md](PROGRESS.md).
The 570 prompts per notebook run on batch 1 are 190 pairs at k=0, 1 and 2. The report states which run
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
flags a prompt that fills the window as an overflow. Ollama can also cut a prompt longer than
`num_ctx` to about half the window and answer anyway, without the instructions at the start, so the
reply has no verdict (4,098 tokens read at `num_ctx` 8192; the 8 cut k=2 prompts were about 8,250 to
10,500 tokens). A prompt is therefore also an overflow when the tokens read are fewer than 0.2 per
character of the prompt (`rq2/backends.py` `truncated`; the same rule in `remote/run_ollama.py`).
Measured on the 570 notebook prompts, whole prompts read at least 0.25 tokens per character and the
cut ones 0.13 to 0.17. Llama 3.1 supports long contexts, so its 8 cut prompts were rerun at
`num_ctx` 16384 in a separate notebook and merged into its replies; for prompts that already fit,
the window size does not change what the model reads. Jellyfish-8B (8k native) keeps them as overflow.

Model facts: the RichardErkhov Jellyfish GGUF (pre-tokenizer `smaug-bpe`) produced unusable output
in our tests, even with its documented raw prompt; the notebook run uses `mradermacher/Jellyfish-8B-GGUF`
(`Jellyfish-8B.Q4_K_M.gguf`, 4.92 GB). As a last resort,
convert the official safetensors (16 GB) with llama.cpp. `ollama pull hf.co/…` can fail with
"EOF" on some Ollama versions; download the file and use the Modelfile instead.

### Running a model on a remote GPU notebook (any hosted notebook service)

Export the exact prompts, run them in sharded notebooks, merge the replies, and score them locally.
`scripts/remote_runs.py` does the bookkeeping (run folder `data/rq2/remote/runs/<run>/`, gitignored).
It never pushes anything: `plan` and `resume` print the `kaggle` commands for you to run.

```bash
uv run python scripts/rq2_export_prompts.py --config configs/rq2_ollama_jellyfish_replay.yaml   # -> data/rq2/remote/prompts.jsonl
uv run python scripts/remote_runs.py plan --prompts data/rq2/remote/prompts.jsonl --shards 3 --name jf-run \
    --model-tag jellyfish-8b --hf-repo mradermacher/Jellyfish-8B-GGUF --hf-file Jellyfish-8B.Q4_K_M.gguf \
    --modelfile data/rq2/remote/Jellyfish-8B.Modelfile [--done earlier_replies.jsonl ...]
# run the printed `kaggle datasets create ...` and `kaggle kernels push ...` commands (needs your Kaggle login)
uv run python scripts/remote_runs.py status jf-run          # kernel status, last known progress, prompts left
nohup uv run python scripts/remote_runs.py watch jf-run --every 600 > watch.log 2>&1 &   # fetch finished shards
uv run python scripts/remote_runs.py fetch jf-run           # one-off fetch (each fetch goes to its own v<N> folder)
uv run python scripts/remote_runs.py merge jf-run --out data/rq2/remote/jellyfish_replies.jsonl
uv run python scripts/remote_runs.py resume jf-run          # next round for missing/errored prompts; prints push commands
acadian-er rq2 --config configs/rq2_ollama_jellyfish_replay.yaml
```

Layout of a run folder: `manifest.json` (settings, shards with their prompt keys, rounds), `dataset/`
(prompts, `run_ollama.py`, Modelfile, `seed/` earlier replies), `kernels/<slug>/` (generated
`kernel-metadata.json` and `script.py`), `fetched/<slug>/v<N>/` (downloaded outputs). The notebook
stops by itself after `--max-minutes` and keeps its output; a cancelled notebook may still lose its output,
so keep the time budget below the session limit. `merge` keeps one record per (pair, k, prompt hash),
prefers a non-error record, and prints the share of `length`/`invalid` replies (garbage). `resume`
retries missing or errored prompts for at most `--max-error-rounds` rounds. The Kaggle owner is read
at runtime (`KAGGLE_USERNAME` or `kaggle config view`).

The runner sends the same request as `OllamaBackend` and can be re-run to resume. The `replay`
backend looks each reply up by the hash of the prompt and goes through the normal scoring; a
prompt without a reply aborts the run, and a flagged overflow is counted as one. The model build is
whatever the notebook served, so the report names it. Real names leave the machine this way (the
prompts hold them): keep the uploaded prompts and notebook runs private and delete them once the
replies are downloaded.

**Hosted-provider privacy checklist** (before the first hosted call): in the provider's privacy
settings turn off training on prompts and turn on its data-safety setting; put `OPENROUTER_API_KEY`
in `.env` (never committed). Hosted calls send real names to the provider (ADR 0023).

## Results

Every number below is copied by script from the pooled
runs' `summary_by_group.csv` and `paired_k_comparison.csv`; the batch-1 rows of a pooled run equal
the batch-1 run's own tables.

| Model / route | k | Pairs | Run (results/…) | Config (`configs/`) | Status |
|---|---|---|---|---|---|
| gpt-4.1-mini, hosted | 0–3 | batch 1 (190) | `rq2_openai_compat` | `rq2_openai_compat.yaml` (`resume: true`) | complete: 760 calls (retagged name tags) |
| gpt-4.1-mini, hosted | 0–3 | batch 2 (200) | `rq2_batch2` | `rq2_batch2.yaml` (`resume: true`: rescores the pre-run replies with the real labels) | complete |
| gpt-4.1-mini, hosted | 0–3 | pooled | `rq2_pooled` | `rq2_pooled.yaml` (both batches via `rq2.extra_labels_paths`) | complete (replies reused, 0 calls) |
| Llama-3.1-8B, notebook | 0–2 | batch 1 | `rq2_llama_kaggle` | `rq2_llama_replay.yaml` | complete (8 long k=2 prompts rerun at 16k) |
| Llama-3.1-8B, notebook | 0–2 | batch 2 | `rq2_b2_llama_kaggle` | `rq2_batch2_llama_replay.yaml` | complete (`num_ctx` 16384) |
| Llama-3.1-8B, notebook | 0–2 | pooled | `rq2_pooled_llama_kaggle` | `rq2_pooled_llama_replay.yaml` | complete |
| Llama-3.1-8B, local | 0–2 | batch 1 | `rq2_ollama` | `rq2_ollama.yaml` | stopped, cross-check only, not scored |
| Jellyfish-8B, notebook | 0–2 | batch 1 | `rq2_jellyfish_kaggle` | `rq2_ollama_jellyfish_replay.yaml` | complete: 12 timeouts scored invalid, 8 long k=2 prompts overflow the 8k window |
| Jellyfish-8B, notebook | 0–2 | batch 2, pooled | not run | `rq2_batch2_jellyfish_replay.yaml`, `rq2_pooled_jellyfish_replay.yaml` | not run (stopped, see below; no further runs) |

Groups (fixed before any run, see Analysis plan): `headline` = batch-1 family-blind sources 1, 2, 5;
`family_informed` = batch-1 sources 3, 4, 6; `batch2` = all batch-2 pairs (family-blind sources,
ADR 0019); `pooled_main` = headline + batch2. Unsure pairs are run but never scored.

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
| Jellyfish-8B, notebook | headline | 83 (23) ‡ | 0.759 (0.629 / 0.957) | 0.636 (0.488 / 0.913) | 0.560 (0.396 / 0.955) | — |
| Jellyfish-8B, notebook | family_informed | 69 (32) ‡ | 0.681 (0.516 / 1.000) | 0.681 (0.516 / 1.000) | 0.585 (0.436 / 0.889) | — |

† one prompt (p0329, k=2) overflows Llama's 16k window: counted in `n_overflow`, in no metric.
‡ batch 1 only (run `rq2_jellyfish_kaggle`); 7 of these pairs' k=2 prompts overflow the 8k window
(2 headline, 5 family_informed), and 12 replies timed out (no reply, scored invalid).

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
| Jellyfish-8B, notebook | headline | f1 | 0.750 | 0.560 | -0.190 | -0.307 to -0.087 | 81 |
| Jellyfish-8B, notebook | headline | accuracy_on_decided | 0.827 | 0.579 | -0.248 | -0.369 to -0.139 | 81 |
| Jellyfish-8B, notebook | family_informed | f1 | 0.643 | 0.585 | -0.057 | -0.139 to 0.010 | 64 |
| Jellyfish-8B, notebook | family_informed | accuracy_on_decided | 0.531 | 0.475 | -0.057 | -0.160 to 0.042 | 64 |

The batch-2 paired rows for Llama use 195 pairs (the overflow pair has no k=2 row), so their k=0
value differs slightly from the table above; the same holds for the Jellyfish rows (pairs with an
overflowing k=2 prompt are left out).

**Citation faithfulness by k** (share of cited facts that exist in the context with the cited
value / share of replies whose citations are all faithful):

| model | group | k=0 | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|
| gpt-4.1-mini, hosted | headline | 0.990 / 0.952 | 0.998 / 0.988 | 0.993 / 0.952 | 0.994 / 0.952 |
| gpt-4.1-mini, hosted | pooled_main | 0.996 / 0.971 | 0.997 / 0.975 | 0.994 / 0.946 | 0.991 / 0.907 |
| Llama-3.1-8B, notebook | headline | 0.991 / 0.952 | 0.960 / 0.880 | 0.984 / 0.940 | — |
| Llama-3.1-8B, notebook | pooled_main | 0.985 / 0.925 | 0.966 / 0.907 | 0.984 / 0.942 | — |
| Jellyfish-8B, notebook | headline | 0.040 / 0.145 | 0.093 / 0.096 | 0.292 / 0.259 | — |

The parser reads citations written as `{"A.name": "value"}` (fact id as the key) since 2026-12-18;
before, about a third of gpt-4.1-mini's replies (252 of 760 in batch 1, 251 of 800 in batch 2) wrote
their citations this way and were counted as citing nothing. All runs were rescored from their stored
replies (no new calls): no verdict changed, only the hosted faithfulness columns (for example headline
k=0 citation faithfulness .962 before, .990 after). A resumed run now re-parses stored replies, so a
parser change always reaches the tables.

Reading: for the hosted model the gain from family comes at k=1 (spouses and parents) and k=2..3 add
nothing; on batch 2 alone the k=2 minus k=0 interval touches zero, on the pooled main group it is
small but above zero. Llama finds nearly every match (recall near 1) but says match too readily
(lower precision), and its k effect is not distinguishable from zero. Jellyfish-8B gets worse with
family context: at k=0 it is close to Llama (headline F1 .759), but with more context it says match
more often (precision .629 at k=0, .396 at k=2; paired k=2 minus k=0 F1 −0.190, interval below zero). The full tables (every metric,
sources, name relation, family_decisive, unsure pairs) are in each run's `report.md`. Scope of
claims: these pairs are a purposive sample (see Analysis plan), so the numbers describe them and are
not an estimate of LLM verification in general.

**Jellyfish-8B failure.** Its verdicts can be scored, but its citations mostly cannot: of the
3,564 cited items in its batch-1 replies, 2,166 are placeholders such as `{"id": [false]}` with no
value, 1,021 quote a real fact under a number instead of a fact id (741 of them the fact's line
position, counted from 0), and 135 use a proper fact id. Per reply, 148 of 570 cite at least one real
fact (by id, or by number with its value), 326 hold only placeholders and 96 cite nothing. The
scoring stays strict (the prompt asks for fact ids), so its faithfulness is near zero; the
line-number citations are a format failure on top of a mostly empty evidence list. It also sometimes
generates without stopping (the longest batch-1 reply is 8,797 characters, median 291), which made
its batch-1 run take about 4.5 hours with 12 timeouts. The batch-2 runs were stopped for that reason
and not repeated: Jellyfish is reported on batch 1 only. The remote runner now caps the output length
and checks each reply for runaway or empty output (see "Running a model on a remote GPU notebook").

Batch-2 hosted replies were collected in two sittings: 346 in a pre-run while labelling was still
blind (all pairs marked unsure so every pair ran), and 454 after a provider credit outage (HTTP
402) was fixed, with the same config and seeds. Since commit 749d582 such backend failures are
stored with `backend_error` and asked again on resume.

### Label re-review (sensitivity check)

To check that model "errors" are not mostly label errors, 175 decided pairs were re-labelled blind
(`scripts/rq2_relabel_set.py`, `configs/rq2_relabel.yaml`): the 93 where gpt-4.1-mini or Llama gave
the other verdict at some k, plus 82 random controls with the same batch and label mix, shuffled
under fresh ids with no earlier label or model output shown. `scripts/rq2_relabel_analysis.py`
compares the answers with the original labels (the original files are not changed, and the headline
stays on them).

The re-review used the labelling page with the colour marking of corresponding names and facts
(commit 502719d), which the original labelling did not have.

| group | pairs | label changed | rate |
|---|---|---|---|
| disputed by a model | 93 | 2 | 0.022 |
| controls | 82 | 2 | 0.024 |

The disputed pairs changed no more often than the controls, so the models' disagreements are not
concentrated on mislabelled pairs. The four changes: two match to not_match (one disputed, one
control), one not_match to match (control), one match to unsure (disputed, a likely same person with
a JAN/JUN month error and a missing middle name). Substituting the re-reviewed labels moves no F1
by more than 0.003 (headline: no change at any k for any model; pooled_main: gpt-4.1-mini k=0
0.957 to 0.960, Llama -0.001 at each k). Per-model tables: `results/rq2_relabel/`.

The "family decided it" tick differed on 64 of the 175 pairs (31 controls, 33 disputed), in both
directions. It is a judgement that is hard to repeat, so the tick is not used to define any group
(groups are by pair source) and should not be read as a reliable per-pair attribute.

### Per-pair retrieval profile (both batches)

`acadian-er rq2-profile --config configs/rq2_profile.yaml` (7.5 min, no model calls; outputs in
`results/rq1_webtrees/rq2/`: `profile.csv`, `profile_summary.csv`, and `min_correct_k.csv` for
gpt-4.1-mini and Llama). 188 true matches, top-3 rule: 177 found by a family-blind matcher, 1 only
by a family-aware one, 10 by neither (9 not in the candidate list at all). Of 160 non-matches, 49 are
found without family and 82 are not in the candidate list.

Smallest k at which the verdict is right, true matches only (gpt-4.1-mini):

| retrieval | k=0 | k=1 | never |
|---|---|---|---|
| family-blind finds it (177) | 169 | 7 | 1 |
| not found without family (11) | 7 | 1 | 3 |

Llama on the same matches: among the 177, 176 right at k=0 and 1 at k=2; among the 11, 9 at k=0,
1 at k=2 and 1 never. Verification mostly does not need the family even where retrieval does.

### Family overlap in the true matches, and how fast k grows

`scripts/family_context.py` (14 s; counts only, in `results/family_context/`). Of the 188 labelled
true matches: 172 have both parents in both records, 8 have both in one record and none in the other, 6 have one record with a single parent and the other both, 1 has only the mother in both and 1 has no parent in either. None holds the father's line in one record and only the mother's in the other (checked on parent sex). The two records share at least one relative at k=1
(parent, spouse or child with a matching name, graded comparison with variants, given and family name
both required) in 182 pairs (parent 168, spouse 151, child 31); 187 if one shared name part suffices.
Caveat: the matches were found through the pair sources and the labeller sees both families, so
this is a lower bound on how different real duplicates' families can be, not an estimate for the
database.

People within k links, 20,000 random linked people (median / 90th percentile): k=1 2 / 7, k=2
10 / 23, k=3 25 / 68. With 8 or more siblings (23% of them): 3 / 9, 18 / 33, 51 / 98.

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
pairs are sent to the model only when `rq2.include_unsure` is true (every RQ2 config sets it; [ADR 0018](DECISIONS.md#0018)). A reply that did not fit the context window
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
prints a warning with the number of such records. The hosted batch-1 run had no invalid replies and
predates the retry rule, so it is unaffected.

Rerunning about 30 pairs 3 times per hosted model
to measure stability is planned, not done.

## Analysis plan (agreed 2026-12-18)

All 190 pairs are labelled (see "Labelling protocol" for the counts by source).
- **Main result:** k=2 versus k=0 on the pairs chosen without family information: source 1
  (shared citation), 2 (TF-IDF, names differ) and 5 (random same surname): 110 pairs, 83 decided,
  23 matches, so intervals on recall are wide (hence batch 2).
- **Reported separately, "pairs chosen with family information":** source 3 (the old method),
  4 (different parents) and 6 (only TF-IDF with family finds it).
- **Source 6 keeps its own question:** TF-IDF needed the family to retrieve these pairs; does the
  LLM need the family (k=2) to verify them, or can it decide from the records alone (k=0)?
- The pooled result over all 152 decided pairs is secondary. The 38 `unsure` pairs are an
  exploratory extra: they are run (ADR 0018) but never scored.
- The k=2 minus k=0 difference is a paired bootstrap over pairs (complete cases, pairs resampled).
  Per pair the smallest correct k is also recorded (`min_correct_k.csv`).
- Break results down by `name_relation` and by "family decided it" (the labeller's term). The
  second is the labeller's rough judgement, made with the whole tree visible, so that breakdown is
  exploratory and carries no headline claim.

**Batch 2 ([ADR 0019](DECISIONS.md#0019), fixed 2026-12-18 after the first hosted
results and before any batch-2 label).** 200 more pairs, all family-blind, different trees only,
drawn in this order (a shortfall passes to the next source; config `configs/rq2_batch2.yaml`):
- A `b2_shared_citation` (quota 100): source 1's rule (same source title, page, event and date).
- B `b2_same_name_year` (quota 60): same birth year and same name, identical or variant (graded
  level at least `VARIANTE`: no omitted given name, no phonetic-only match, no ambiguous nickname).
  No condition on relatives.
- C `b2_same_marriage_date` (quota 40): same marriage date exact to the day (no `ABT`, `BEF`, `AFT`,
  `BET`, `OR`; day and month present), same sex, same birth year. No condition on spouse or name.
  People are grouped by (date, sex, birth year); a group of more than 4 is dropped whole
  (`rq2.marriage_group_cap`).

Sources 2 and 5 are not reused. No batch-1 pair is proposed again (`rq2.exclude_pairs_from`), nor a
self pair, an ignored tree or a placeholder name. Selection is the batch-1 code (seeded shuffle per
source, `seed: 0`, dedup, shuffled order); ids continue at `p0191` to `p0390`; the candidates go to
a separate frozen file. Pool sizes (dry run, batch 1 excluded): A 229, B 2,239, C 2,999; every
quota is met. Labelled blind like batch 1. Reported with the same metrics, bootstrap and retry rule
for batch 2 alone (`batch2`) and for the pooled main group (`pooled_main`: batch-1 sources 1, 2, 5
and batch-2 A, B, C), always next to the batch-1 `headline` result. The hosted model runs first.

**Scope of claims.** The 190 pairs are a purposive sample: each source over-represents some kinds
of pair. RQ2 results therefore describe these pairs, broken down precisely. They are not an
estimate of how well an LLM verifies duplicates in general, and the pooled numbers are not
representative of the database. This is a limitation and is stated as one.

**Per-pair retrieval profile** (`acadian-er rq2-profile`; needs the RQ1 checkpoints). For each labelled pair, record which RQ1 matchers
retrieve it, and at what rank in RQ1's candidate list, querying with each side of the pair. People in
the same tree stay in the list (the library's `exclure_meme_arbre` option is off by default since
2026-12-18; in RQ1 it never mattered, as every query is a clone in its own clone tree).
Outputs: `profile.csv` (pair x matcher x direction) and `profile_summary.csv` (one row per pair,
`found_without_family` = a family-blind matcher ranks it in the top 3). The matchers are grouped as:
- family-blind (k=0): `criteria_own`, `tfidf`, `tfidf_variants`,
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

Set up the backend first (README, "GPU and local LLM setup"). `rq2.backend.kind` is `fake` (deterministic, offline; tests and
`rq2-synthetic`), `ollama`, `replay` (replies exported from a notebook), or `openai_compat` (`base_url`, `model`, `api_key_env`; OpenRouter is
`https://openrouter.ai/api/v1`; a vLLM or llama.cpp server on a cluster is
`http://<host>:<port>/v1`).

```bash
# 1) propose pairs from the sources (quotas in rq2.candidate_sources); about 1 min
acadian-er rq2-candidates --config configs/rq2_ollama.yaml   # batch 1 -> data/rq2/candidates_to_label.jsonl (refuses to overwrite)
acadian-er rq2-candidates --config configs/rq2_batch2.yaml [--dry-run]   # batch 2 (ADR 0019); --dry-run counts the pools and writes nothing
# 2) hand-label in the browser, http://127.0.0.1:8765 (batch 2: --config configs/rq2_batch2.yaml)
uv run python labeller/serve.py --config configs/rq2_ollama.yaml [--port 8765]   # -> data/rq2/labelled_pairs.jsonl
# 3) recompute name tags after a change to the name comparison; writes *.retagged.jsonl, frozen files untouched
acadian-er rq2-retag --config configs/rq2_ollama.yaml
# 4) verify with the LLM at every k in rq2.ks (configs: table below)
acadian-er rq2 --config configs/rq2_ollama.yaml
uv run --env-file .env acadian-er rq2 --config configs/rq2_openai_compat.yaml   # hosted; the code does not read .env itself
# development only: ground-truth synthetic pairs, to test prompts and backends; never report these numbers
acadian-er rq2-synthetic --config configs/dev_synthetic.yaml
```

### Rescoring the reported results from stored replies (no model calls)

The labels are released in `pairs/` without names or notes; the model replies of every reported run
are not in the repository (they quote real records) and come with the report's data attachment.

```bash
uv run python scripts/pairs_to_labels.py      # pairs/*.csv -> data/rq2/labelled_pairs.retagged.jsonl, batch2_labelled_pairs.jsonl
# place the stored replies: data/rq2/remote/pooled_llama_replies.jsonl, data/rq2/remote/jellyfish_replies.jsonl,
# and the hosted replies as results/rq2_pooled/rq2/responses.jsonl
acadian-er rq2 --config configs/rq2_pooled_llama_replay.yaml      # Llama rows of the report's RQ2 table
acadian-er rq2 --config configs/rq2_ollama_jellyfish_replay.yaml  # Jellyfish rows (batch 1 only)
acadian-er rq2 --config configs/rq2_pooled.yaml                   # hosted rows; resume reuses every stored reply
```
With all hosted replies in place, `rq2_pooled.yaml` makes no API call (resume only sends missing
prompts); without them it would call the hosted model and need an API key.

Which config produced which result is in the "Results" table. "Retagged labels" is
`data/rq2/labelled_pairs.retagged.jsonl`, with name tags recomputed by `rq2-retag`; the notebook
(replay) and Jellyfish configs read it. Two configs are not results: `rq2_batch2_blind_prerun.yaml`
(the batch-2 hosted pre-run before labelling: every pair marked unsure so all are sent) and
`rq2_batch2_export.yaml` (input of `scripts/rq2_export_prompts.py` for batch 2).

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
- **Real names leave the machine** for the hosted model and for the notebook route; see the
  privacy checklist above.
- **Resampling unit.** The bootstrap resamples pairs; pairs are not independent (a match implies
  matches among relatives, "Open design questions" below), so intervals are somewhat optimistic.
- **Same definition of attribute-only as RQ1** (the person's own facts), so the two answers are
  comparable.

## Open design questions

- **How many duplicate pairs does the database hold?** Nothing reports it; the only counts are the
  old method's 29,980 same-name pairs, the sampled RQ2 pairs and RQ1's candidate-list sizes. Cheap
  part: per source, write down the pool it could offer (the `rq2-candidates` log prints "pairs
  available"), its quota and the share judged a match; the sampling is purposive, so this gives a
  scale, not a prevalence. Proper part, if wanted: label a small random sample from one defined pool
  (for example all same-name cross-tree pairs) for a prevalence with a confidence interval.
- **Relative check on pairs (not built).** A proposed pair can be two different people who are kin,
  typically father and son with the same name. This does not prove they differ, so tag it, do not
  drop it. Tags: (a) same tree: graph distance (parent, child, spouse, sibling, grandparent); (b)
  cross tree: either person matches a relative of the other (same or variant name, compatible dates);
  (c) a birth-year gap of about 15+ years between same-name people. Use: flag these pairs and report
  their share per source; exclude them from the headline sources if the labels show they are
  non-matches; filter the RQ1 nameless suggestions (87% of first suggestions share the query's tree).
  The candidate file is frozen, so this is re-tagging, like `rq2-retag`.
- **Matches propagate to relatives (nothing built).** If A and B are the same person, their parents
  are probably the same pair too (spouses and children less surely), so labels are not independent.
  Consequences: count matched people, not pairs, and bootstrap over clusters of connected pairs;
  a match found through the parents' agreement must not be used to check a model shown those same
  parents; at k=2 the gain on a pair can be inherited from a pair already labelled, so report the
  share of pairs whose parents' pair is also in the file; a same-name pair whose parents clearly
  differ is the father/son case, one whose parents also match is not. The RQ1 clone benchmark builds
  the propagation in (the clone's relatives are copies), which is part of why single damages are
  saturated.

## Whole-database pair census

`scripts/pair_census.py` pairs everyone in the snapshot with the variant-aware candidate index (same
tree allowed), counts the old method's seven criteria with variant-aware relative names, and
tabulates pairs by criteria hit, with and without kin tags (same-tree graph distance 1-2, a parent or
child carrying the other's name), plus distinct people and clusters. Only pairs with at least
`--min-criteria` (default 4) are counted exactly: a pair with no own-fact criterion (birth, baptism,
death, burial) can hit at most 3 of 7, so it is skipped unseen. Output: `results/pair_census/`
(`table.md`, `counts.csv`, `pairs_min4.csv`; keys and tags only, no names). The run is finished. "Very
sure" is a threshold picked from the table, not fixed here. Caveats for any number: the criteria are
not independent (a pair with the same relatives' names also agrees on parents and children), the kin
tags are partial (cross-tree kin without a name clash is not caught), and no sample has been checked
by hand; the RQ2 labels are the place to check each threshold's precision.

## Future work

Not part of the report's results.
- **Our pipeline on the whole database:** run the R-GCN and text retrievers, then the LLM verifier,
  over everyone in the snapshot and report how many pairs are picked up and judged possibly real,
  next to the census count. Needs a similarity cutoff, a rule for clusters and a labelled
  representative sample, stratified by stage, to estimate how many picked-up pairs are real.
- **Ideas for a real pairing system.** *Name variants from relatives:* give each person extra graded
  variants built from the father's surname and the spouses' surnames (the database has no
  married-name or alias rows, so a woman under her birth name is not found under her married name);
  keep the original spelling (ADR 0015); this is a library change first. *Show more per candidate:*
  rank how similar the parents, spouses and children are (graded comparison per role) and name the
  likely explanations ("name changed through marriage", "dit name", "variant spelling") as
  suggestions for a reviewer, not evidence.
- **Sources and notes as context** (optional extra condition "k=2 + sources", hosted model only, each
  citation as a short fact such as `[S3] cites "<title>", p. 112, baptism`). Sources and notes
  (343k citations, 114k notes in kept trees) are otherwise left out: they would change a second
  variable next to k, notes are free text the faithfulness check cannot verify (it checks cited fact
  ids), 63% of notes are import logs, and they would lengthen k=2 prompts. Also a shared-citation
  feature for retrieval.
