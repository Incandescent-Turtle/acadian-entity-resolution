# acadian-entity-resolution — agent guide

CISC 451 (Topics in Data Analytics, Queen's) course project. Duplicate detection
(entity resolution) in an Acadian genealogy database: about 140,000 people in 65 trees
(the snapshot; 69 trees in the raw dump) of WebTrees (MySQL/MariaDB, `wt_*` tables, GEDCOM-based).

Question: **when does the family-graph structure around a person help, compared
with that person's record alone?**
- **RQ1 (retrieval):** do R-GCN neighbourhood embeddings (k=1–3 hops) rank the true
  duplicate higher than attribute-only methods? Ground truth by cloning + perturbation tiers.
- **RQ2 (verification):** does an LLM given family context (k=1–3) verify a pair better than with k=0?
  Hand-labelled real pairs; precision/recall/F1 + faithfulness of cited evidence.

Designs: `docs/RQ1.md`, `docs/RQ2.md`. Code map: `docs/ARCHITECTURE.md`. Status: `docs/PROGRESS.md`.

## Current state
Status and to-do: `docs/PROGRESS.md`. Decisions: `docs/DECISIONS.md`. Real data is read offline from
`../data/parquet/` via `acadian-er snapshot` (README, "Getting the real data"). Development and tests
use the synthetic generator (`genealogie_acadienne.commun.synthetique`).

## Commands
```bash
uv sync                     # torch cu126 (Pascal GPUs) on Windows and Linux/WSL2 (pyproject [tool.uv])
uv run python scripts/check_setup.py --config configs/rq2_ollama.yaml   # GPU, RAM, data, Ollama: what is missing
uv run pytest                                                   # all tests, CPU, < 1 min

# synthetic data (development)
uv run acadian-er rq1 --config configs/dev_synthetic.yaml       # RQ1 end to end
uv run acadian-er rq2-synthetic --config configs/dev_synthetic.yaml

# real data
uv run acadian-er snapshot --config configs/rq1_webtrees.yaml   # Parquet export -> Personne snapshot (~45 s, 1.5 GB)
uv run acadian-er rq1 --config configs/rq1_webtrees.yaml        # about 64 min at depth 1; use nohup for long runs
uv run acadian-er rq2 --config configs/rq2_llama_replay.yaml    # score replies from a notebook run (replay configs)
uv run --env-file .env acadian-er rq2 --config configs/rq2_openai_compat.yaml   # hosted (resume: true reuses paid replies)
uv run python scripts/rq2_export_prompts.py --config configs/rq2_batch2_export.yaml  # prompts for remote/run_ollama.py
uv run python scripts/remote_runs.py plan --prompts data/rq2/remote/prompts.jsonl --shards 3 --name RUN --model-tag T --modelfile F  # notebook run: prints kaggle commands
uv run python scripts/remote_runs.py status|fetch|resume RUN    # watch RUN --every 600 (nohup); merge RUN --out replies.jsonl
```
Stages: `snapshot synth benchmark train evaluate report rq1 rq1-unblocked rq1-nameless rq2-candidates rq2-retag rq2 rq2-profile rq2-synthetic`
(see "How to run" in `docs/RQ1.md` and `docs/RQ2.md`; which config produced which RQ2 result: `docs/RQ2.md`, "Results").
GPU/Ollama/WSL2 setup (needs `sudo` in a real terminal for Ollama): README, "GPU and local LLM setup".

## Rules
- **Never commit data or `.env`.** `data/`, `results/`, `temp/`, checkpoints are gitignored.
- **No real data in tests.** Tests use the synthetic generator or hand-built `Personne`
  objects only; they block the network and unset `DB_*`.
- **Experiments must be reproducible:** seeded (`Config.seed`) and config-driven (YAML in
  `configs/`; unknown keys are errors). Every run writes `config.yaml` + `manifest.json`
  (git commit, library commit and state, seed) next to its results.
- No hyperparameter tuning: defaults for every method (decision in `docs/DECISIONS.md`).
- Commits: small, focused, short human titles, minimal bullet bodies. The user is the
  only author: no co-author / attribution trailers.
- **Before working with the real data** (loading, filtering trees, counting, matching, or
  interpreting results), read `docs/DATASET_NOTES.md`: trees to exclude, identifiers that
  don't work, name/date/place quirks. When you find a new quirk of the data, add it there
  (facts about the data only, no project code or results).
- Where we guess about the real data, say so in `docs/DATASET_NOTES.md`, not only in code.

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
- moves into the library are recorded in `docs/DECISIONS.md#0001`.
- **When unsure whether something is general or project-specific, ask the user.**

## Where things live
Module map: `docs/ARCHITECTURE.md`.

| Path | What |
| --- | --- |
| `src/acadian_er/` | the package (graph, benchmark, baselines, model, evaluation, rq2, experiments, `lib_staging/`) |
| `configs/` | experiment YAML (`tiny_test` for tests, `dev_synthetic`, real-data configs) |
| `scripts/` | helper scripts (setup check, exports, census) |
| `labeller/` | local page for hand-labelling the RQ2 pairs |
| `pairs/` | released pair identifiers and tags (no names) |
| `docs/` | designs (`RQ1.md`, `RQ2.md`), `PROGRESS.md`, `DECISIONS.md`, dataset notes, data model, architecture |
| `investigations/` | one-off analyses of the real data; outputs with real names are gitignored; clean up at hand-off |
