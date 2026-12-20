# Architecture

A code map: packages, how data moves between stages, where to change what. What the tiers,
methods, pair sources, backends and metrics are is in [RQ1.md](RQ1.md) and [RQ2.md](RQ2.md); this
file does not repeat it.

## Library boundary

General-purpose code (loading, `Personne`, name variants and candidates, dates, neighbourhoods,
cloning, synthetic data, snapshots) lives in the library `genealogie_acadienne`, pinned by commit.
The project imports it directly and never copies it; new general code waits in
`acadian_er/lib_staging/` (rules: [CLAUDE.md](../CLAUDE.md), "Library staging rules"), which may import only the
library and light dependencies (enforced by `tests/lib_staging/test_frontiere.py`).

## Data flow

```mermaid
flowchart LR
  LIB["library: Personne,<br/>snapshot, variants,<br/>candidates, voisinage,<br/>clonage, synthetique"]
  DATA["data.py<br/>load_population"]
  BENCH["benchmark<br/>clones + tiers + candidates"]
  GRAPH["graph<br/>features + typed edges,<br/>k-hop ego batches"]
  MODEL["model<br/>R-GCN, training,<br/>embedding cache"]
  BASE["baselines<br/>rankers"]
  EVAL["evaluation<br/>metrics, bootstrap,<br/>exact search, report"]
  RQ2["rq2<br/>pairs, context, prompt,<br/>backends, parse, metrics"]
  LAB["labeller/<br/>labelling page"]
  EXP["experiments + cli<br/>stages driven by YAML"]

  LIB --> DATA --> BENCH
  BENCH --> GRAPH --> MODEL --> EVAL
  BENCH --> BASE --> EVAL
  DATA --> RQ2
  BASE -->|retrievers used by pair sources| RQ2
  LAB -->|labels| RQ2
  EXP -.drives.-> BENCH & MODEL & EVAL & RQ2
```

Every stage passes `list[Personne]` around, from a snapshot or the synthetic generator (same
objects, so experiments cannot tell which). People are keyed by `(tree_id, person_id)`
(`commun.voisinage.Cle`).

## Modules

| Package / module | What it holds |
| --- | --- |
| `config.py` | YAML to typed dataclasses; unknown keys are errors; `seed_everything` |
| `data.py` | `load_population(cfg)`, `build_snapshot(cfg)` |
| `cli.py` | `acadian-er <stage> --config <yaml>`; the stage list is in its docstring |
| `graph/` | `features.py` (record to vector), `build.py` (`build_graph` -> PyG data + CSR), `ego.py` (`ego_batch`, k-hop subgraphs) |
| `benchmark/` | `build.py` (`build_benchmark`: anchors, clones, queries, candidate lists), `operations.py` (the only code that mutates records), `tiers.py` (tier registry), `mix.py` (combined-damage tiers, `MIX_LEVELS`) |
| `baselines/` | `base.py` (`Ranker` protocol), `criteria.py`, `phonetic.py`, `text_embedding.py` (TF-IDF and sentence transformer), `name_pairs.py` (pair sets for the name-search study) |
| `model/` | `rgcn.py` (encoder), `augment.py`, `train.py`, `embedding_cache.py` (cached real-people embeddings shared by evaluate and the unblocked stages) |
| `evaluation/` | `metrics.py` (rank, Recall@K, MRR), `bootstrap.py` (CIs, paired differences), `exact_search.py` (no-blocking ranking), `report.py` (tables, manifest) |
| `rq2/` | `sources.py` (pair pools and selection, name tags), `context.py` (facts with IDs), `prompt.py`, `backends.py` (`LLMBackend` and its implementations), `parse.py`, `faithfulness.py`, `metrics.py`, `labels.py` (`LabelledPair`, JSONL I/O) |
| `experiments/rq1.py` | `stage_benchmark`, `stage_train`, `stage_evaluate`, `stage_report`, `run_rq1`; `RGCNRanker`, `make_ranker` |
| `experiments/rq1_unblocked.py` | `stage_unblocked` (whole-population search), `stage_nameless` |
| `experiments/rq2.py` | `stage_candidates`, `stage_retag`, `stage_verify`, synthetic pairs for development |
| `experiments/rq2_profile.py` | `stage_profile`: which RQ1 matchers retrieve each labelled pair |
| `labeller/serve.py` | stdlib page that reads the candidate file and writes the labels; hides source, name tag and same-tree flag |
| `scripts/` | helper scripts: setup check, prompt export for notebooks, exports of pair lists and their conversion back to label files, census, name-search study, dataset statistics |
| `remote/run_ollama.py` | runs exported prompts in a remote notebook (replay route, [RQ2.md](RQ2.md)) |

## Outputs

`results/<config.name>/rq1/` and `rq2/` each hold `summary.csv`, `report.md`, the per-item data,
`config.yaml` and `manifest.json` (git commit, library commit and whether the library had
uncommitted changes, seed, timestamp). File lists: "How to run" in [RQ1.md](RQ1.md) and
[RQ2.md](RQ2.md).

## Where to change what

| To change | Edit |
| --- | --- |
| a damage applied to clones | `benchmark/operations.py`; register or combine it in `tiers.py` / `mix.py` |
| the candidate list | the library's `commun.candidats`; options in `BenchmarkConfig` |
| record features or name channels | `graph/features.py` (checkpoints trained with another layout must be retrained) |
| the R-GCN or its training | `model/rgcn.py`, `model/train.py`, `model/augment.py` |
| a new retrieval method | a `Ranker` in `baselines/`, registered in `experiments/rq1.make_ranker` and `config.is_known_method` |
| where pairs for labelling come from | `rq2/sources.py`, quotas in the config |
| the prompt or the facts shown | `rq2/context.py`, `rq2/prompt.py` (every model and k shares them) |
| a new LLM backend | `rq2/backends.py` (the factory at the end picks it by `rq2.backend.kind`) |
| a metric | `evaluation/metrics.py` (RQ1), `rq2/metrics.py` (RQ2) |

Names are compared through the library (ADR 0015); the one phonetic function (FONEM) is project
code (`baselines/phonetic.py`) and is passed into the library's comparison. Design decisions are in
[DECISIONS.md](DECISIONS.md).
