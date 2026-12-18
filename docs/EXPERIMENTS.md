# Running the experiments

Every command is `acadian-er <stage> --config <yaml>`. A run is fully defined by its
YAML file and `seed`. Outputs go to `results/<name>/`, and every output folder gets
`config.yaml` (the resolved config) and `manifest.json` (git commit, seed, timestamp).
`data/` and `results/` are gitignored.

| Config | Use |
| --- | --- |
| `configs/tiny_test.yaml` | the smoke tests (seconds, CPU) |
| `configs/dev_synthetic.yaml` | development on synthetic data (~42k people, 20 trees) |
| `configs/rq1_webtrees.yaml` | RQ1 on the real snapshot |
| `configs/rq1_webtrees_depth2.yaml` | RQ1 sensitivity run: clones the 2-hop neighbourhood (ADR 0009) |
| `configs/dev_synthetic_depth2.yaml` | synthetic counterpart of the depth-2 run |
| `configs/rq2_ollama.yaml` | RQ2 with a local Ollama model |
| `configs/rq2_openai_compat.yaml` | RQ2 through OpenRouter or a cluster server |

## 0. Data

The Parquet export has to be made from the SQL dump first: see
[Getting the real data](../README.md#getting-the-real-data) in the README.

```bash
# real data: WebTrees tables (data.database) -> Personne snapshot
acadian-er snapshot --config configs/rq1_webtrees.yaml      # -> data/snapshots/webtrees/
# or a synthetic population in the same format
acadian-er synth --config configs/dev_synthetic.yaml --out data/snapshots/synthetic
```

A snapshot folder has `personnes.parquet` (one row per person), `liens.parquet` (typed
links) and `manifeste.json`. Set `data.source: snapshot` and `data.snapshot_dir` to use
one. `data.source: synthetic` generates the population on the fly from `seed`.

`snapshot` reads the tables from `data.database`: `parquet` (default) is the offline
export in `data.parquet_dir` (made by the library's `genealogie-export-sql`), loaded into an
in-memory SQLite database; `mariadb` is a live WebTrees database (read-only, `.env` with
`DB_*`). Both use the library's `charger_personnes` / `charger_groupe`, so they give the
same people. The manifest records the export's source dump and its SHA-256.

## 1. RQ1 — retrieval

```bash
acadian-er benchmark --config configs/dev_synthetic.yaml    # anchors, clones, tiers, candidates
acadian-er train     --config configs/dev_synthetic.yaml    # one R-GCN per k in train.ks
acadian-er evaluate  --config configs/dev_synthetic.yaml    # every method in rq1.methods
# or all three:
acadian-er rq1       --config configs/dev_synthetic.yaml
```

| Output | Content |
| --- | --- |
| `benchmark.out_dir/people/` | snapshot of population + clones |
| `benchmark.out_dir/queries.jsonl` | tier, query, target, candidates, perturbation |
| `benchmark.out_dir/benchmark.json` | anchors, clone trees, settings |
| `results/<name>/rq1/checkpoints/rgcn_k{k}.pt` (+ `.json`) | encoder and loss history |
| `results/<name>/rq1/summary.csv`, `report.md` | Recall@5/@10, MRR, candidate recall per method × tier |
| `results/<name>/rq1/per_query.csv` | the target's rank for every method and query |
| `results/<name>/rq1/ci.csv`, `paired.csv` | 95% bootstrap CIs (MRR, Recall@K) and paired MRR differences |
| `results/<name>/rq1/failures.md` | failure cases (`scripts/rq1_failures.py`) |

Run RQ1 with both `rq1_webtrees.yaml` (immediate family cloned, main result) and
`rq1_webtrees_depth2.yaml` (2-hop neighbourhood cloned, sensitivity analysis) and
report both (ADR 0009). They share the seed, so they use the same anchors.

Choose methods with `rq1.methods`, from `criteria_own`, `criteria_family` (`exact_name` is the
old name of `criteria_family`), `tfidf`, `sentence_transformer` and `rgcn_k0|1|2`. The sentence-transformer model is downloaded from Hugging Face on
first use.

### Confidence intervals and failure cases

`evaluate` also writes `ci.csv`, `paired.csv` and two extra sections in `report.md`. Queries are
resampled with replacement within each tier (and over all tiers for `all`), `rq1.bootstrap_resamples`
times (default 2000; 0 turns the CIs off), RNG seeded from `seed` and the tier. 95% percentile
intervals. The same resampled queries are used for every method, so the differences are paired:
rgcn_k1−k0, k2−k0, k2−k1, tfidf−k2, sentence_transformer−k2, criteria_family−criteria_own, criteria_own−k0, criteria_family−k2 (MRR; `excludes_zero`
says whether the interval excludes 0). A missing target counts as 0 reciprocal rank.

To get them for an existing run without ranking or training again (reads `per_query.csv`):

```bash
uv run acadian-er report --config configs/rq1_webtrees.yaml
uv run python scripts/rq1_failures.py --config configs/rq1_webtrees.yaml [--top 25]
#   -> results/<name>/rq1/failures.md
```
`failures.md` lists per tier the queries where rgcn_k2 ranks the target worse / better than
rgcn_k0 and where every method has rank > 10 (or the target is not among the candidates), with
the perturbation string, candidate-list size and each method's rank, then a summary by
perturbation type. It prints only `tree/xref` and perturbation strings. Gitignored.

### Phonetic name codes: RQ1 part 1, the name step of the old method (ADR 0010)

RQ1 has two parts. Part 1 is this name-search study (how candidates are found by name: exact names, library variant keys, Soundex / Daitch-Mokotoff / FONEM / Double Metaphone). Part 2 is the retrieval table above (`criteria_own`, `criteria_family`, text baselines, R-GCN k=0/1/2); the phonetic encoders are no longer rankers in it.

Two scripts on the real data (the snapshot and `../data/parquet`; each loads the snapshot
at most once, a few minutes, no GPU). Outputs go to `results/` (gitignored).

```bash
# do our Soundex / Daitch-Mokotoff codes equal the ones WebTrees stored?
uv run python scripts/phonetic_fidelity.py --config configs/rq1_webtrees.yaml
#   -> results/phonetic_fidelity/{report.md,summary.csv,mismatches.csv}

# name search by encoder: match rates on real pairs, bucket sizes, spelling pairs
uv run python scripts/name_search_eval.py --config configs/rq1_webtrees.yaml
#   -> results/name_search/{table.md,summary.csv,spelling_pairs.csv,manifest.json}
```

`name_search_eval.py` options: `--min-criteria` (old-method pairs, default 4), `--n-clones`
(tier-1 sample, default 2000), `--bucket-sample` (people for name-level bucket sizes,
default 10000), `--encoders` (`beider_morse` is available but not in the default list: on the
full population it ran for more than 10 minutes without finishing). Seeded by the config's `seed`.

## 2. RQ2 — verification

Before the first real run, set up the GPU and Ollama and run the check (README, "GPU and
local LLM setup"): `uv run python scripts/check_setup.py --config configs/rq2_ollama.yaml`.
The Ollama server must be running (`curl localhost:11434` answers "Ollama is running")
and `rq2.backend.num_ctx` must cover the longest k=2 prompt; the backend raises if a
prompt fills the window instead of letting Ollama truncate it silently.

```bash
# 1) propose pairs from an RQ1 ranker's top results on real data
acadian-er rq2-candidates --config configs/rq2_ollama.yaml   # -> data/rq2/candidates_to_label.jsonl
# 2) hand-label: set "label" to match / not_match / unsure, add labeller and notes,
#    save as data/rq2/labelled_pairs.jsonl (150–200 pairs)
# 3) verify with the LLM, k=0 and k=2
acadian-er rq2 --config configs/rq2_ollama.yaml
```

Labelled pair format (one JSON object per line):
```json
{"pair_id": "p0001", "tree_a": 12, "id_a": "I345", "tree_b": 40, "id_b": "I77",
 "label": "match", "labeller": "RM", "notes": "same parents, baptism 2 days apart",
 "source": "criteria_family top-3"}
```

| Output (`results/<name>/rq2/`) | Content |
| --- | --- |
| `responses.jsonl` | per pair and k: verdict, cited evidence, unsupported citations, raw reply, prompt hash |
| `summary.csv`, `report.md` | precision, recall, F1, decided rate, accuracy on decided, invalid rate, faithfulness, per k |

Backends (`rq2.backend.kind`):
- `fake`: deterministic and offline; used by the tests and `rq2-synthetic`.
- `ollama`: e.g. `ollama pull qwen2.5:7b-instruct`, then point `model` at it.
- `openai_compat`: set `base_url`, `model` and `api_key_env`.
  - OpenRouter: `https://openrouter.ai/api/v1`.
  - A vLLM or llama.cpp server on a cluster: `http://<host>:<port>/v1`.

`acadian-er rq2-synthetic --config configs/dev_synthetic.yaml` runs RQ2 on synthetic
ground-truth pairs, to test prompts and backends before labelling real pairs. Never
report these numbers.

## Reproducibility checklist

- Change settings in a YAML file, not in code. Use a new `name` for each variant you
  want to keep.
- `seed` controls anchors, tiers, training, tie-breaking and the synthetic data.
- Pin the LLM model version in the config, and keep `responses.jsonl` (raw replies).
- `manifest.json` records the git commit. Commit before running an experiment you plan
  to report.
- GPU training is not bit-exact across hardware. Report the device (see HARDWARE.md).
