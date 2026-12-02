# Acadian entity resolution

Duplicate detection in an Acadian genealogy database (WebTrees, ~150,000 people in ~60
family trees). CISC 451 course project (Queen's University).

**When does the family graph around a person help, compared with the person's record alone?**

- **RQ1 — retrieval.** Do R-GCN family-neighbourhood embeddings (1 and 2 hops) rank the
  true duplicate higher than attribute-only methods? Known duplicates are made by cloning
  well-documented people into a dummy tree and perturbing them in five tiers.
- **RQ2 — verification.** Given a candidate pair, does an LLM decide match /
  not-match / not-enough-information better with the 2-hop family than with the two
  records alone, and is the evidence it cites really in its context?

Status: a working, tested scaffold. The real data is available as an offline Parquet
export of the WebTrees tables (`../data/parquet/`, [made from the SQL dump](#getting-the-real-data)); experiments have only run on synthetic
data so far, and nothing has been tuned.

## Setup

Python 3.13 (pinned in `.python-version`), managed with [uv](https://docs.astral.sh/uv/).
`uv sync` picks the PyTorch build per platform: **CUDA 12.6** on Windows (the last line
with kernels for the GTX 1070, Pascal sm_61) and CPU-only on Linux. See
[docs/HARDWARE.md](docs/HARDWARE.md).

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
model on first use. Remove `sentence_transformer` from `rq1.methods` to skip it.

## With the real data

First [get the real data](#getting-the-real-data) (the `snapshot` line below is its step 3).

```bash
acadian-er snapshot --config configs/rq1_webtrees.yaml        # tables -> data/snapshots/webtrees/
acadian-er rq1 --config configs/rq1_webtrees.yaml
acadian-er rq2-candidates --config configs/rq2_ollama.yaml    # pairs to hand-label
acadian-er rq2 --config configs/rq2_ollama.yaml               # or configs/rq2_openai_compat.yaml
```

## Documentation

| | |
| --- | --- |
| [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md) | RQ1 and RQ2, how they connect, threats to validity |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | modules, data flow, interfaces (diagram) |
| [docs/DATA_MODEL.md](docs/DATA_MODEL.md) | `Personne` -> graph and features; assumed vs confirmed |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | how to run each stage, where results go |
| [docs/HARDWARE.md](docs/HARDWARE.md) | PyTorch/CUDA for the GTX 1070, memory and timings |
| [docs/LIBRARY_STAGING.md](docs/LIBRARY_STAGING.md) | code destined for `genealogie_acadienne` |
| [docs/decisions/](docs/decisions/) | short ADRs for the design choices |

Depends on [`genealogie-acadienne`](https://github.com/Incandescent-Turtle/genealogie-acadienne)
(`package-module` branch) for database access, the `Personne` model, exact-name pooling
and pairwise comparison.
