# Acadian entity resolution

Duplicate detection in an Acadian genealogy database (WebTrees, about 140,000 people in 65
family trees). CISC 451 course project (Queen's University).

**When does the family graph around a person help, compared with the person's record alone?**
The same real person often appears in several trees with spelling variants (Comeau/Comeaux,
Marie/Mary), dropped given names, *dit* aliases, and approximate or missing dates and places.
The project asks the question twice.

- **RQ1: retrieval.** Do R-GCN embeddings of the family neighbourhood (k = 0 to 3 hops) rank the
  true duplicate higher than attribute-only and rule-based methods? The real data has no known
  duplicates, so they are made by cloning well-documented people into a dummy tree and perturbing
  the clones in perturbation tiers (single and combined damages); every method ranks the same name-blocked candidate list.
  Design, methods and results: [docs/RQ1.md](docs/RQ1.md).
- **RQ2: verification.** Given a candidate pair, does an LLM decide match / not match /
  insufficient information better, and cite its evidence more faithfully, when it sees the family
  within k hops than when it sees the two records alone? Two batches of real pairs
  (190 and 200) are hand-labelled. Design, models and analysis plan: [docs/RQ2.md](docs/RQ2.md).

The data is a WebTrees database dump, which is not in this repository. The code depends on the
library [`genealogie-acadienne`](https://github.com/Incandescent-Turtle/genealogie-acadienne)
(`package-module` branch) for database access, the `Personne` model, name handling and pairwise
comparison. The command line is `acadian-er`.

## Setup

Python 3.13 (pinned in `.python-version`), managed with [uv](https://docs.astral.sh/uv/).
`uv sync` installs the **CUDA 12.6** PyTorch build on Windows and on Linux/WSL2 (the last
line with kernels for Pascal GPUs, sm_61; `pyproject.toml` pins `torch>=2.14,<2.15` because 2.14 is the
last release with cu126 wheels). On a CPU-only machine the same wheels work for tests (CUDA is just
unavailable) but are a multi-GB download. Without uv, install torch from the cu126 index first
(`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`), then
`pip install -e . --group dev`.

```bash
uv sync                                    # .venv + deps + genealogie-acadienne (pinned commit)
uv run pytest                              # CPU only, under a minute
```

Prefix commands with `uv run` (or activate `.venv`).

`uv sync` fetches the library itself, so a local checkout is not needed to run anything.
To develop against a local checkout instead of the pinned commit (it must be on the
`package-module` branch): `uv add --editable ../genealogie-acadienne`. Don't commit that change: push the library
and bump the pinned commit instead.

The real data is read from the Parquet export in `../data/parquet/` (`data.parquet_dir`).
To read a live WebTrees MariaDB instead, set `data.database: mariadb`, copy `.env.example`
to `.env` and fill in the `DB_*` values. LLM API keys go in `.env` too.

## GPU and local LLM setup (for the real-data runs)

Needed only for training on the real graph and for RQ2 with a local model. Tests and the
synthetic quickstart run on CPU without any of this.

1. **GPU.** NVIDIA driver with CUDA 12.6 support (Windows driver >= 560; on WSL2 the
   Windows driver is used, nothing to install in Linux; `/usr/lib/wsl/lib/nvidia-smi` shows the GPU). `uv sync` does the rest.
2. **Ollama** (local LLM server). The installer needs `sudo`, so run it in a normal
   terminal (`!` in an agent session cannot type the password):
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh     # Linux/WSL2; on Windows use the installer from ollama.com
   ollama serve                                      # only if it is not already running as a service
   ollama pull llama3.1:8b-instruct-q4_K_M          # ~4.9 GB; model named in configs/rq2_ollama.yaml
   ```
   Second local model, Jellyfish-8B (a data-wrangling Llama-3 fine-tune, licence CC BY-NC 4.0).
   Download `Jellyfish-8B.Q4_K_M.gguf` from the `mradermacher/Jellyfish-8B-GGUF` repository on
   Hugging Face into `configs/ollama/` (`*.gguf` is gitignored there). The RichardErkhov GGUF
   (pre-tokenizer `smaug-bpe`) produced unusable output in our tests; do not use it. Then:
   ```bash
   ollama create jellyfish-8b -f configs/ollama/Jellyfish-8B.Modelfile   # used by configs/rq2_ollama_jellyfish.yaml
   ```
   Ollama needs a recent NVIDIA driver (>= 570) to use the GPU; with an older one it falls back to CPU.
3. **Memory.** WSL2 gets about half of the machine's RAM by default. 12 GB or more is
   advised: set `memory=12GB` under `[wsl2]` in `C:\Users\<you>\.wslconfig`, then run
   `wsl --shutdown` from Windows.
4. **Check everything** (starts no run; prints a fix for each problem):
   ```bash
   uv run python scripts/check_setup.py --config configs/rq2_ollama.yaml
   ```
   It also reports the snapshot, the Parquet export and whether the sentence-transformer
   model is cached (it downloads ~470 MB on the first `evaluate`).

## Getting the real data

The data is not in git. You need the database dump, `webtree-testing.sql.zip` (36 MB; ask
the project author). It lives in a `data/` folder **next to** this repository:

```text
parent/
├── acadian-entity-resolution/     this repo
│   └── data/snapshots/webtrees/   step 3: Personne snapshot (gitignored)
└── data/
    ├── webtree-testing.sql.zip    what you were given
    ├── dump/webtree-testing.sql   step 1: extracted dump (~300 MB)
    ├── .mariadb/                  step 2: portable MariaDB (~1.2 GB cache)
    └── parquet/                   step 2: one Parquet file per table + manifeste.json
```

From the repository root, after `uv sync`:

```bash
# 1) extract the dump
unzip ../data/webtree-testing.sql.zip -d ../data/dump

# 2) SQL dump -> Parquet (about 2 min the first time, including the MariaDB download)
uv run genealogie-export-sql ../data/dump/webtree-testing.sql ../data/parquet --cache ../data/.mariadb

# 3) Parquet -> Personne snapshot, which the experiments read
uv run acadian-er snapshot --config configs/rq1_webtrees.yaml

# 4) optional check (about 1 min): the report goes to results/audit/audit.md
uv run python scripts/audit_real_data.py --config configs/rq1_webtrees.yaml

# 5) the report's dataset statistics (Table 1 and Dataset text) -> results/dataset_stats.json
uv run python scripts/dataset_stats.py --config configs/rq1_webtrees.yaml
```

- **No MariaDB install, Docker or admin rights are needed.** `genealogie-export-sql` (from
  the library) uses a MariaDB on the `PATH` if there is one, and otherwise downloads the
  official portable build (Linux x86_64 or Windows x64) and checks its SHA-256. It imports
  the dump into a temporary local-only server, exports the tables, then removes that
  database. On other platforms, install MariaDB or pass `--mariadb <folder>`.
- WebTrees user, session, log and settings tables are not exported. The `.sql` and `.zip`
  still contain them, so don't share those.
- `../data/.mariadb/` can be deleted afterwards; it is downloaded again if needed.
- To redo the export from a newer dump, add `--ecraser` to step 2, then rerun step 3.
- Expected result for the November 2026 dump (`sha256sum` starts `e050c18a6d4b8a90`):
  16 tables, 149,553 rows in `wt_individuals`, and a snapshot of 140,045 people in 65 trees.
- On Windows, extract the zip with Explorer or `Expand-Archive`; the other commands are the same.

## Quickstart (synthetic data)

```bash
acadian-er rq1 --config configs/dev_synthetic.yaml            # benchmark -> train -> evaluate
cat results/dev_synthetic/rq1/report.md
acadian-er rq2-synthetic --config configs/dev_synthetic.yaml  # RQ2 with the fake LLM
cat results/dev_synthetic/rq2/report.md
```

`dev_synthetic` includes the sentence-transformer baseline, which downloads a ~470 MB
model on first use. Remove the `sentence_transformer*` entries from `rq1.methods` to skip it.

## With the real data

First [get the real data](#getting-the-real-data). Then:

```bash
acadian-er snapshot --config configs/rq1_webtrees.yaml        # tables -> data/snapshots/webtrees/
acadian-er rq1 --config configs/rq1_webtrees.yaml             # RQ1: docs/RQ1.md, "How to run"
acadian-er rq2-candidates --config configs/rq2_ollama.yaml    # RQ2: docs/RQ2.md, "How to run"
acadian-er rq2 --config configs/rq2_ollama.yaml               # local model
uv run --env-file .env acadian-er rq2 --config configs/rq2_openai_compat.yaml   # hosted (key in .env, never committed)
# remote notebook: scripts/rq2_export_prompts.py, then a replay config (docs/RQ2.md)
```

Every run is defined by its YAML config and `seed`, and writes `config.yaml` and `manifest.json`
(git commit, library commit, seed) next to its results. `data/` and `results/` are gitignored.

## Documentation

| | |
| --- | --- |
| [docs/RQ1.md](docs/RQ1.md) | RQ1: design, methods, metrics, how to run, results, name-search study, threats |
| [docs/RQ2.md](docs/RQ2.md) | RQ2: the six pair sources, labelling, models, prompt, analysis plan, how to run |
| [docs/PROGRESS.md](docs/PROGRESS.md) | status and to-do |
| [docs/DATASET_NOTES.md](docs/DATASET_NOTES.md) | facts about the data: trees to exclude, identifiers, name, date and place quirks |
| [docs/DATA_MODEL.md](docs/DATA_MODEL.md) | `Personne` to graph and features; the synthetic generator |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | modules, data flow, interfaces |
| [docs/DECISIONS.md](docs/DECISIONS.md) | the design decisions, with context and consequences |
