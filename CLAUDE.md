# acadian-entity-resolution — agent guide

CISC 451 (Topics in Data Analytics, Queen's) course project. Duplicate detection
(entity resolution) in an Acadian genealogy database: ~150,000 people across ~60
WebTrees trees (MySQL/MariaDB, `wt_*` tables, GEDCOM-based).

Question: **when does the family-graph structure around a person help, compared
with that person's record alone?**
- **RQ1 (retrieval):** do R-GCN neighbourhood embeddings (k=1–3 hops) rank the true
  duplicate higher than attribute-only methods? Ground truth by cloning + 5 perturbation tiers.
- **RQ2 (verification):** does an LLM given family context (k=1–3) verify a pair better than with k=0?
  Hand-labelled real pairs; precision/recall/F1 + faithfulness of cited evidence.

Designs: `docs/RQ1.md`, `docs/RQ2.md`. Code map: `docs/ARCHITECTURE.md`. Status: `docs/PROGRESS.md`.

## Current state
**Start from `docs/PROGRESS.md`** (done, in progress, next steps, open issues); designs are in
`docs/RQ1.md` and `docs/RQ2.md`, decisions in `docs/decisions/` (latest: ADR 0019, RQ2 batch 2).
Real data is available offline: `../data/parquet/` is a Parquet export of the WebTrees
tables; `acadian-er snapshot` turns it into a `Personne` snapshot (`data/snapshots/webtrees/`,
~140k people); if the export is missing, make it from the SQL dump (README, "Getting the real data").
Development and tests use the synthetic generator (`genealogie_acadienne.commun.synthetique`).
The RQ1 rerun with the name-variant redesign finished on 2026-12-18 (tables in `docs/RQ1.md`); the single-damage tiers are saturated, and the combined-damage tiers m1-m3 (ADR 0017) are run and in `docs/RQ1.md`.
RQ2: both batches labelled (190 + 200 pairs); hosted gpt-4.1-mini and notebook Llama are scored for batch 1, batch 2 and pooled (`docs/RQ2.md` "Results"); Jellyfish is running on Kaggle (`docs/PROGRESS.md`, "Start here").
No hyperparameter tuning: defaults for every method.

## Commands
```bash
uv sync                     # torch cu126 (Pascal GPUs) on Windows and Linux/WSL2 (pyproject [tool.uv])

uv run python scripts/check_setup.py --config configs/rq2_ollama.yaml   # GPU, RAM, data, Ollama: what is missing
uv run pytest                                                   # all tests, CPU, < 1 min
uv run acadian-er rq1 --config configs/dev_synthetic.yaml       # RQ1 end to end on synthetic data
uv run acadian-er rq2-synthetic --config configs/dev_synthetic.yaml
uv run acadian-er snapshot --config configs/rq1_webtrees.yaml   # Parquet export -> Personne snapshot (~45 s, 1.5 GB)
```
GPU/Ollama/WSL2 setup (needs `sudo` in a real terminal for Ollama): README, "GPU and local LLM setup".
Stages: `snapshot synth benchmark train evaluate report rq1 rq1-unblocked rq1-nameless rq2-candidates rq2-retag rq2 rq2-profile rq2-synthetic`
(see "How to run" in `docs/RQ1.md` and `docs/RQ2.md`). Hosted RQ2 runs: `uv run --env-file .env acadian-er rq2 --config configs/rq2_openai_compat.yaml`.
Notebook route: `scripts/rq2_export_prompts.py`, `remote/run_ollama.py`, `replay` configs.

## Rules
- **Never commit data or `.env`.** `data/`, `results/`, `temp/`, checkpoints are gitignored.
- **No real data in tests.** Tests use the synthetic generator or hand-built `Personne`
  objects only; they block the network and unset `DB_*`.
- **Experiments must be reproducible:** seeded (`Config.seed`) and config-driven (YAML in
  `configs/`; unknown keys are errors). Every run writes `config.yaml` + `manifest.json`
  (git commit, library commit and state, seed) next to its results.
- No hyperparameter tuning: defaults for every method (decision 2026-12-18).
- Commits: small, focused, short human titles, minimal bullet bodies. The user is the
  only author: no co-author / attribution trailers.
- **Before working with the real data** (loading, filtering trees, counting, matching, or
  interpreting results), read `docs/DATASET_NOTES.md`: trees to exclude, identifiers that
  don't work, name/date/place quirks. When you find a new quirk of the data, add it there
  (facts about the data only, no project code or results).
- Where we guess about the real data, say so in `docs/DATA_MODEL.md`, not only in code.

## The library: `genealogie_acadienne`
Required dependency (French), the user's own repo, checked out next to this one at
`../genealogie-acadienne`, branch `package-module`; pinned in `pyproject.toml` to a commit.
Use it for:
- DB connection and loading (`DBConfig`, `get_connection`, `charger_personnes`,
  `charger_groupe`) and the `Personne` model;
- exact-name pooling (`trouver_noms_partages`, `trouver_paires`) and pairwise
  comparison (`comparer`, `criteres_concordants`);
- the tools that started here and moved there:
  - `commun.variantes`, `commun.candidats`, `commun.dates`;
  - `commun.voisinage`, `commun.clonage`, `commun.synthetique`;
  - `donnees.instantane` (Parquet snapshots), `donnees.source_parquet` (read the raw
    Parquet export with the same loaders as MariaDB).
- Import it directly. No optional imports, no try/except fallbacks, no copies or
  reimplementations of what it does. We convert `Personne` into graphs/tensors; we never
  define a competing person model.
- If the library is missing something general, propose fixing it **there** (the user
  agreed to edit and push `package-module`), then bump the pin here.

## Library staging rules (`src/acadian_er/lib_staging/`)
Waiting area for new general-purpose code that should later move into
`genealogie_acadienne` (currently empty; the user approves each move, which is a copy
into the library, a push to `package-module`, and a pin bump here):
- one module per concern, **French identifiers** (English docstrings OK), following the
  library's conventions (`Personne`, `charger_*`, DB access through its `run_query`/`t`);
- may import only `genealogie_acadienne`, the standard library and light deps
  (pandas, pyarrow, numpy); **never** the rest of `acadian_er`, torch, PyG or LLM code
  (enforced by `tests/lib_staging/test_frontiere.py`);
- its own tests in `tests/lib_staging/`, with no DB and no project code;
- every module listed in `docs/LIBRARY_STAGING.md` (purpose, destination, what changes on move).
- **When unsure whether something is general or project-specific, ask the user.**

## Where things live
| Path | What |
| --- | --- |
| `src/acadian_er/lib_staging/` | waiting area for library-bound code (empty; see `docs/LIBRARY_STAGING.md`) |
| `src/acadian_er/graph/` | Personne -> features + typed edges (PyG), k-hop ego batches |
| `src/acadian_er/benchmark/` | cloning, perturbation tiers, labelled RQ1 queries |
| `src/acadian_er/baselines/` | criteria (old method: own/family/family_variants), phonetic codes, TF-IDF and sentence-transformer (plain, family, variant rows) |
| `src/acadian_er/model/` | R-GCN encoder, augmentations, contrastive training |
| `src/acadian_er/evaluation/` | Recall@K, MRR, report tables |
| `src/acadian_er/rq2/` | pair sources, contexts, prompt, LLM backends, parsing, faithfulness, metrics, labels |
| `labeller/` | local page for hand-labelling the RQ2 pairs |
| `src/acadian_er/experiments/` | stage functions used by the CLI and smoke tests |
| `configs/` | experiment YAML (`tiny_test` for tests, `dev_synthetic`, real-data configs) |
| `docs/` | `RQ1.md`, `RQ2.md`, `PROGRESS.md`, dataset notes, data model, architecture, hardware, library staging, `decisions/` (ADRs) |
| `investigations/` | one-off analyses of the real data (`irregular_names/`: the survey behind the library's name-parsing rules). Outputs with real names are gitignored; clean up at hand-off |
