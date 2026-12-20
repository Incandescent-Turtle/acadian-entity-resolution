# RQ1: retrieval

> Do R-GCN neighbourhood embeddings rank the true duplicate higher than attribute-only
> methods, and under which kinds of noise?

This file is the single home for the RQ1 design, methods, metrics, how to run it, and its
results. RQ2 is in [RQ2.md](RQ2.md); status and open work are in [PROGRESS.md](PROGRESS.md).

The RQ1 results below are from the full rerun of 2026-12-18 (name-variant redesign, [ADR 0015](DECISIONS.md#0015), clone depths 1, 2 and 3). The name-search
study further down still predates the redesign and is to be redone.

## Design

**Ground truth by cloning.** The real data has no ground truth for duplicates (`_UID` and
`REFN` do not identify people; see [DATASET_NOTES.md](DATASET_NOTES.md)). So an *anchor*, a
well-documented person (at least `min_fields` filled fields and `min_family` relatives in the
tree; 16,661 people qualify on the real snapshot), is copied with relatives into a dummy tree.
The clone and the original are a known match. The query is the clone, the target is the original.

**Clone depth.** The clone carries the anchor plus relatives up to `clone_depth` hops:
`clone_depth: 1` is the immediate family (parents, spouses, children; the main result);
`clone_depth: 2` copies the whole 2-hop neighbourhood (sensitivity analysis); `clone_depth: 3`
is the fair test for R-GCN k=3. With depth 1 the clone's 2-hop neighbourhood is thinner than the
original's, which works against k=2; deeper clones carry more copied structure and are easier for
every graph method (ADR 0009, 0013). Both runs use the same seed and so the same anchors.

**Perturbation tiers.** Each tier clones the anchors once and applies one perturbation to each
clone. Every tier draws from one shared, seeded anchor order and skips anchors its perturbation
cannot change (for example a t1 anchor with a single given name and no dit) until it has
`n_anchors` (200); tiers that always apply (t0) share the same anchors.

| Tier | Perturbation | What it tests |
| --- | --- | --- |
| t0_clean | none (control) | upper bound; sanity check for every method |
| t1_name | the dit name as another tree records it: as the given name ("Timothée COMEAU dit Tim" becomes "Tim Comeau") when it is a known given-name form or a form of the person's own given name, otherwise as the surname ("dit Laverdure"); without a dit, the first given name dropped; else a given-name variant (Marie to Mary). On the real snapshot, 10,045 dits are read as given names and 4,632 as surnames | name variation |
| t2_dates | each of the anchor's dates removed (p = 0.5) or shifted by 1–5 years; marriage date removed | missing or wrong attributes |
| t3_parent_names | the anchor's parents' names blanked | neighbourhood present but unnamed |
| t4_neighbourhood | most relatives dropped (25% kept) | little graph to use |
| t5_one_line | only the paternal or only the maternal line kept | asymmetric neighbourhood |
| t6_name_removed | the clone's own name blanked (given names, surname, other names; also in its relatives' view of it); dates, places, sex and family kept | what the family alone recovers; only without blocking (below) |
| m1_mild, m2_moderate, m3_severe | several damages at once, on the anchor and on each of its relatives, at three severities (`benchmark/mix.py`, `MIX_LEVELS`). Order: one parental line only (t5), relatives dropped (t4), anchor name (t1) and dates (t2), each surviving relative's name (t1) and dates (t2), parents' names blanked (t3). Per tier, the chance of each step: m1 none / keep all / anchor name .5, dates .5 / relatives .2, .2 / none; m2 .25 / keep half / 1, 1 / .4, .4 / .5; m3 .5 / keep a quarter / 1, 1 / .7, .7 / 1 | where family stops helping: damage to the record and to the family together |

The combined tiers call the single operations of `benchmark/operations.py` (the only code that
mutates records); `mix.py` only decides which to apply, so a damage is defined once. A step that
cannot apply to a person (no dit name, no dates) is skipped: on real anchors the anchor's own name
changed for 165 of 200 clones in m2 and m3 although its chance is 1, and parents' names were
blanked for only 64 to 72 of 200 because relatives were dropped first. The levels are a
sensitivity ladder, not measured rates; the realistic mix comes after RQ2 labelling.

The perturbation tiers generate noise and stay exact on purpose (they do not use the graded name
comparison). Only about 40% of people have two given names, so "dropped first given name" cannot
apply to most anchors; `benchmark.json` records anchors and skips per tier.

**Expectations** (hypotheses): graph methods help most where the attributes are weakened but the
family is intact (t1, t2, t3), and least, or hurt, where the family is removed (t4, t5). k=0
against k=1/2/3 isolates the effect of the neighbourhood: same model, features and training.

**Candidate list (blocking).** Every method ranks the same candidate list per query (ADR 0006);
no method compares a query against the whole database. With `benchmark.variant_candidates: true`
(on in the real configs) the list comes from the library's variant-aware index
(`genealogie_acadienne.commun.candidats`): a person is indexed under original spelling, variant
groups and FONEM code, and a candidate must share a surname and at least one given name through
any of them (dropped given names allowed). Clone trees and people of the opposite known sex are
excluded. `candidate_recall` reports blocking misses: a target missing from the list is a miss
for every method. Before the redesign (exact variant keys) the list had median 17 candidates,
90th percentile 275, maximum 2,033; 19% of people had no candidate at all, and the Milestone 2
list contained the answer 99.5% of the time.

**No blocking (embedding methods only; ADR 0016).** Name blocking caps every method: a duplicate
whose name is badly damaged, or a record with no usable name, never reaches a list. A second setting
therefore ranks each query against the whole population (the real trees, clone trees excluded, the
query never competing with itself) for the embedding methods only (`tfidf*`, `sentence_transformer*`,
`rgcn_k*`); the criteria methods compare rule by rule and need a list. The search is exact (chunked
matrix products, no approximate index), so the rank of the target is exact. It is configured under
`rq1.unblocked` (`enabled`, `methods`, `chunk_size`, `only_tiers`) and written apart from the main
table to `results/<name>/rq1_unblocked/`: per-method and per-tier Recall@K and MRR in both settings
on the same queries, the number of targets blocking misses (`n_blocking_missed`) and how many of
them the unblocked search puts in the top K (`found_when_blocking_missed@K`), with bootstrap intervals
and paired MRR differences (k1, k2, k3 against k0; the family variants of TF-IDF against the plain
ones). Tier `t6_name_removed` is scored only here: under blocking it has no candidates, so every
method scores zero by construction; without blocking, k=0 against k=1..3 measures what the family
alone recovers. The text methods are refit on the whole population in this setting, so their blocked
columns can differ slightly from the main table.

**Embedding cache.** `evaluate`, `rq1-unblocked` and `rq1-nameless` all embed real people with each
R-GCN. A real person's embedding depends only on their own tree (edges never cross trees), the
features and the weights, so it is the same with or without the benchmark's clone trees in the
graph (tested). Real people's embeddings are therefore cached in `rq1/embeddings/rgcn_k{k}.npz` and
shared by the three stages; clones are always embedded fresh. The cache is signed with the encoder
weights, the features config, a hash of the real people and the library commit; any change
recomputes it, and a library with uncommitted changes is never cached.

**Hugging Face notice.** The sentence transformer is loaded by name, so each run asks the Hugging
Face hub whether the cached model is current and prints an "unauthenticated requests" warning. It is
harmless (the model is cached after the first download). Set `HF_HUB_OFFLINE=1` once the model is
cached to skip the check, or `HF_TOKEN` for higher rate limits.

**Real records with a missing name (no ground truth).** `acadian-er rq1-nameless` takes the real
people with no surname or no given names (placeholders are already cleaned by the loader; the
snapshot has none with neither) that have at least `rq1.unblocked.nameless_min_relatives` relatives,
searches each against the whole population with every embedding method, and writes the top
`nameless_top_k` suggestions per method to `rq1_unblocked/nameless_candidates.csv` (real names, so
gitignored). It is a list to review by hand, not a result; there is nothing to score.

**Ties.** Scores often tie (integer criteria counts, name codes). Ties are broken by a CRC32 hash
of (seed, query, candidate), never by list order.

**No tuning.** Every method runs with its default settings; nothing is tuned on any split.
(Milestone 2 promised tuning only on a validation split of anchors disjoint from the test
anchors; that promise is moot.)

## Methods

"Names compared" says how names are matched. The old method is kept exact on purpose: it is the
existing-system baseline. Everything else uses the graded name comparison where names are
compared at all (ADR 0015).

| Method | Information used | Names compared |
| --- | --- | --- |
| `criteria_own` | the old method restricted to the person's own facts (birth, baptism, death, burial); k=0 equivalent (ADR 0011) | exact pool bonus on the normalised full name |
| `criteria_family` | the old method as is (`exact_name` is its former name): the same plus marriage (spouse names), parents and children. Pairs with R-GCN k≥1 | exact |
| `criteria_family_variants` | `criteria_family` with relatives and the pool compared by the graded comparison (identical, variant, subset count as the same); same criteria and score (ADR 0014) | graded |
| `soundex`, `daitch_mokotoff`, `fonem`, `double_metaphone` | name codes only (RQ1 part 1; not in the real configs' `rq1.methods`) | phonetic |
| `tfidf` | own facts: character 2–4-gram TF-IDF of the record written out as text | as written |
| `tfidf_family` | `tfidf` plus ` | parents: A; B | spouses: C | children: D; E` (ADR 0012) | as written |
| `tfidf_variants`, `tfidf_family_variants` | the same, scoring a pair as the best over up to 4 profiles per person: the record as written plus the record with names replaced by each variant group (one profile per group, not per spelling) | graded (profiles) |
| `sentence_transformer`, `sentence_transformer_variants` | own facts: a multilingual sentence model (`paraphrase-multilingual-MiniLM-L12-v2`, about 470 MB, downloaded on first use) on the same text; the variant row uses the same profiles | as written / graded |
| `rgcn_k0` | the R-GCN with zero hops: attribute features only (same model and training as k≥1) | three name channels |
| `rgcn_k1`, `rgcn_k2`, `rgcn_k3` | R-GCN over the 1-, 2- and 3-hop typed family graph (PyG `RGCNConv`, per-centre ego subgraphs, contrastive training; ADR 0003, 0004, 0013) | three name channels |

"Attribute-only" means the person's own facts: no relative's name, no count of relatives
(ADR 0007). The R-GCN's family information reaches the model only through edges.

**R-GCN name channels.** Name features have three channels, each hashed into its own slice of the
given-name and surname blocks: original spelling, variant-group keys, FONEM codes. The model
learns how much to trust each (`features.name_channels`). Checkpoints trained with another
feature layout are incompatible and must be retrained.

**Reproducibility of the R-GCN.** `evaluate` rebuilds features with the *current* library, so a
checkpoint must be evaluated with the library version it was trained with. Run manifests record
the library commit and whether it had uncommitted changes (`library_git_commit`,
`library_uncommitted_changes`); the rerun retrains every k.

## Metrics

Per tier and over all tiers: Recall@5, Recall@10 and MRR, plus candidate recall and the mean
candidate-list size. A missing target counts as 0 reciprocal rank. `evaluate` also writes 95%
percentile bootstrap intervals (queries resampled within each tier and over all tiers,
`rq1.bootstrap_resamples` = 2000, RNG seeded from `seed` and the tier) and paired MRR differences
on the same resampled queries (`excludes_zero` says whether the interval excludes 0): k1−k0,
k2−k0, k2−k1, k3−k0, k2−k3, tfidf−k2, tfidf−tfidf_family, sentence_transformer−k2,
criteria_family−criteria_own, criteria_own−k0, criteria_family−k2, criteria_family_variants−criteria_family.

## How to run

Every command is `acadian-er <stage> --config <yaml>`. A run is defined by its YAML file and
`seed`. Outputs go to `results/<name>/` with `config.yaml` (resolved config) and `manifest.json`
(git commit, library commit and state, seed, timestamp); `data/` and `results/` are gitignored.
The stage list is in CLAUDE.md and the README. Get the real data first (README, "Getting the real data").

| Config | Use |
| --- | --- |
| `configs/tiny_test.yaml` | the smoke tests (seconds, CPU) |
| `configs/dev_synthetic.yaml` | development on synthetic data (~42k people, 20 trees) |
| `configs/dev_synthetic_depth2.yaml` | synthetic counterpart of the depth-2 run |
| `configs/rq1_webtrees.yaml` | RQ1 on the real snapshot, immediate family cloned (main) |
| `configs/rq1_webtrees_depth2.yaml` | sensitivity run: 2-hop clones (ADR 0009) |
| `configs/rq1_webtrees_depth3.yaml` | 3-hop clones, the fair test for R-GCN k=3 (ADR 0013) |

```bash
acadian-er snapshot  --config configs/rq1_webtrees.yaml   # tables -> data/snapshots/webtrees/ (~45 s, 1.5 GB)
acadian-er rq1       --config configs/rq1_webtrees.yaml   # benchmark + train + evaluate (about 64 min at depth 1, see Timing)
# or one stage at a time:
acadian-er benchmark --config configs/dev_synthetic.yaml  # anchors, clones, tiers, candidates
acadian-er train     --config configs/dev_synthetic.yaml  # one R-GCN per k in train.ks
acadian-er evaluate  --config configs/dev_synthetic.yaml  # every method in rq1.methods
acadian-er rq1-unblocked --config configs/rq1_webtrees.yaml  # no blocking: whole-population search (needs the benchmark and checkpoints)
acadian-er report    --config configs/rq1_webtrees.yaml   # rebuild summary, CIs, report.md from per_query.csv
uv run python scripts/rq1_failures.py --config configs/rq1_webtrees.yaml [--top 25]
```

For long runs launch outside an interactive session (`nohup uv run acadian-er rq1 --config … >
results/logs/<name>.log 2>&1 &`); `scripts/run_rq1_all.sh` runs the whole sequence and writes
`results/logs/rq1_all.status`.

**Timing.** Hardware needed: an NVIDIA Pascal-class GPU with 6-8 GB is enough; the bottleneck is the
CPU (augmenting and featurising records in Python), not the GPU, and GPU memory stays under 100 MB on
the development data. The 2026-12-18 full rerun (from `rq1_all.status`; each run trains k=0..3 and
includes the m tiers and the no-blocking search): depth 1 about 64 min, the nameless-record step
(`rq1-nameless`) about 13 min, depth 2 about 64 min, depth 3 about 65 min; about 3.5 hours in all.
Training time per epoch on `dev_synthetic.yaml` (42k people, 168k directed edges, batch 256, 20k anchors
per epoch, 3 epochs): k=0 about 5 s, k=1 about 21 s, k=2 about 61 s. Epoch time depends on
`anchors_per_epoch`, not on graph size.

**Optional: reuse depth-1 checkpoints at depths 2 and 3** (saves about 40 min per run;
`scripts/run_rq1_reuse.sh` covers the add-a-tier case only). Training gets identical inputs at every clone
depth: the training graph is the population without clone trees, the anchor pool is drawn independently
of depth, each tier's skip rule only looks at what a depth-1 clone already holds, and the `train`,
`features` and `text_embedding` blocks of the three configs are identical. Run `benchmark`, copy the
checkpoints, then `evaluate` and `rq1-unblocked`. Guard: `checkpoint_matches` compares the features
config but not the library commit, so reuse only checkpoints trained with the same library commit,
and say in the report that the depths share models.

Methods are chosen with `rq1.methods` (names in the table above). To add a method that needs no
training to an existing run, add it to `rq1.methods` and rerun `evaluate`. To add a k to an
existing run, add it to `train.ks` and `rq1.methods`, run `acadian-er train --only-missing`
(keeps existing checkpoints), then `evaluate`; but because of the library-version issue above,
a rerun after library changes must retrain everything.

`snapshot` reads the tables from `data.database`: `parquet` (default, the offline export in
`data.parquet_dir`, loaded into an in-memory SQLite database) or `mariadb` (a live read-only
WebTrees database, `.env` with `DB_*`). Both use the library's loaders and give the same people.
A snapshot folder holds `personnes.parquet`, `liens.parquet` and `manifeste.json`
(`data.source: snapshot` + `data.snapshot_dir`; `data.source: synthetic` generates the population
from `seed`).

| Output (`results/<name>/rq1/`) | Content |
| --- | --- |
| `summary.csv`, `report.md` | Recall@5/@10, MRR, candidate recall, per method × tier |
| `per_query.csv` | the target's rank for every method and query (has real names in its `perturbation` text, so it is gitignored; a name-free copy is `pairs/rq1_per_query.csv`, written by `scripts/export_rq1_per_query.py`, see [pairs/README.md](../pairs/README.md)) |
| `ci.csv`, `paired.csv` | bootstrap intervals and paired MRR differences |
| `failures.md` | per tier, queries where k=2 ranks worse or better than k=0 and where every method has rank > 10, with perturbation string, list size and each method's rank (prints only `tree/xref`) |
| `checkpoints/rgcn_k{k}.pt` (+ `.json`) | encoder and loss history |
| `benchmark.out_dir/` (`people/`, `queries.jsonl`, `benchmark.json`) | population plus clones, labelled queries, anchors and clone trees |

## Results (clone depth 1, rerun 2026-12-18)

Source: `results/rq1_webtrees/rq1/` (`summary.csv`, `ci.csv`, `paired.csv`, `report.md`), with depths 2
and 3 in `results/rq1_webtrees_depth2/` and `_depth3/`. Snapshot of 140,045 people, project commit
`6174107`, library commit `32c2006`, seed 0, all methods at their defaults, name-variant redesign
included. 200 queries per tier in nine tiers (t0–t5 and the combined m1–m3, run on the same
checkpoints, [ADR 0017](DECISIONS.md#0017)); the "all"
column pools those nine tiers, 1,800 queries (`t6_name_removed` is scored only without blocking).
MRR (recall@5 and recall@10 are in `report.md`).
The runs before the redesign are archived in `results/backups/`.

| method | t0 | t1 name | t2 dates | t3 parents | t4 relatives | t5 one line | m1 mild | m2 moderate | m3 severe | all |
|---|---|---|---|---|---|---|---|---|---|---|
| old method, own facts (`criteria_own`) | .961 | .512 | .837 | .947 | .957 | .946 | .666 | .420 | .415 | .740 |
| old method, with family (`criteria_family`) | .998 | .568 | .997 | .995 | .985 | .995 | .806 | .596 | .530 | .830 |
| old method, with family and variants (`criteria_family_variants`) | .992 | .985 | .973 | .988 | .968 | .980 | .980 | .900 | .781 | .950 |
| TF-IDF | .995 | .985 | .891 | .993 | .939 | .993 | .933 | .778 | .729 | .915 |
| TF-IDF with family (`tfidf_family`) | 1.000 | .995 | 1.000 | 1.000 | .934 | 1.000 | .995 | .945 | .776 | .961 |
| TF-IDF with family and variants | 1.000 | .995 | 1.000 | 1.000 | .932 | 1.000 | .995 | .937 | .768 | .958 |
| sentence transformer | .998 | .966 | .907 | .995 | .908 | .995 | .930 | .795 | .731 | .914 |
| R-GCN k=0 | .990 | .648 | .787 | .990 | .940 | .990 | .707 | .500 | .487 | .782 |
| R-GCN k=1 | .998 | .661 | .833 | .992 | .923 | .988 | .756 | .503 | .448 | .789 |
| R-GCN k=2 | .998 | .745 | .870 | .993 | .890 | .998 | .785 | .513 | .422 | .802 |
| R-GCN k=3 | 1.000 | .765 | .871 | .998 | .858 | .998 | .790 | .530 | .431 | .804 |

Paired MRR differences, 95% bootstrap CI (* = excludes 0), clone depth 1:

| a − b | t1 name | t2 dates | t4 relatives | m1 | m2 | m3 | all |
|---|---|---|---|---|---|---|---|
| R-GCN k1 − k0 | +.013 | +.046* | −.018 | +.048* | +.003 | −.039* | +.007 |
| R-GCN k2 − k0 | +.097* | +.084* | −.050* | +.077* | +.014 | −.065* | +.019* |
| R-GCN k2 − k1 | +.084* | +.038* | −.032* | +.029* | +.011 | −.025 | +.013* |
| R-GCN k3 − k0 | +.117* | +.084* | −.083* | +.082* | +.030 | −.056* | +.022* |
| R-GCN k2 − k3 | −.020 | −.001 | +.033* | −.005 | −.017 | −.009 | −.003 |
| old method family − own | +.056* | +.160* | +.028* | +.140* | +.176* | +.115* | +.090* |
| old method family and variants − family | +.417* | −.024* | −.017* | +.174* | +.304* | +.250* | +.120* |
| TF-IDF with family − TF-IDF | +.010* | +.109* | −.005 | +.062* | +.166* | +.047* | +.046* |
| TF-IDF − R-GCN k2 | +.240* | +.020 | +.049* | +.148* | +.265* | +.307* | +.113* |

**No-blocking run** (`rq1_unblocked/`; every clone is ranked against all 140,045 people, no
name-based candidate list, and a seventh tier `t6_name_removed` blanks the surname and given names).
MRR, all ten tiers (t0–t6 and m1–m3, 2,000 queries): TF-IDF with variants .894, TF-IDF with family
and variants .905, sentence transformer with variants .812, R-GCN k=0 .691, k=1 .698, k=2 .711, k=3
.711. On
`t6_name_removed` alone: TF-IDF .938 (with variants .936), with family 1.000 (also with variants),
sentence transformer .399 (with variants .439), every R-GCN at or below .02. Blocking misses the true duplicate for 204 of the
2,000 queries (200 of them in t6, by construction). The R-GCN cannot find a record without a name
because its features are mostly name keys; the text methods can, because relatives' names and dates
are in the text.

What the tables say:
- Family helps the R-GCN on names and dates (k=2 − k=0: +.097 and +.084), but a damaged
  neighbourhood (t4) makes it worse (−.050; k=3 −.083 against k=0). Two hops beat one on t1, t2.
  A third hop adds nothing measurable overall (k=3 .804, k=2 .802; k2 − k3 on all tiers −.003, interval includes 0).
- Family helps the old method on every tier (+.090 overall, +.160 on dates). Variant-aware name
  comparison fixes its collapse on name noise (t1 .568 to .985) and reaches recall@10 .990
  overall (TF-IDF with family .991); on t2 to t5 it is a little below the exact family version.
- The text baselines remain best or tied overall (TF-IDF with family .961, old method with family
  and variants .950, R-GCN k=3 .804). Relatives' names in the TF-IDF text close the date gap (t2
  .891 to 1.000) and are neutral when the neighbourhood is damaged (t4). The R-GCN trails them on
  names by .24 MRR.
- Clone depth does not change the conclusions on t0 to t5: depth 2 and depth 3 agree with depth 1
  within .025 MRR on every method and tier (the combined tiers were run at depth 1 only) (largest: R-GCN k=2 on t4, .890 at depth 1 and .865 at depth 2).

**Single damages: the benchmark is saturated, and the misses are few.** On t0, t3 and t5 every
method is at MRR .946 or above, and the best methods are at or near 1.0 on most tiers. Queries
ranked below 10 (depth 1, t0 to t5, of 1,200; target in the list): R-GCN k=0 50, old method own
facts 42, k=3 34, k=2 38, k=1 31, old method with family 27, TF-IDF 14, sentence transformer 14,
TF-IDF with family 3, old method with family and variants 0. No query is missed by every method.
Causes: each clone gets one mild damage at a time, the rest of the record and its copied relatives
stay identical to the original, and the old candidate list keeps about 290 same-name people per
query.

**Combined damage (m1 to m3; ADR 0017).** The three tiers separate the methods where the single
damages did not. With blocking, MRR falls from m1 to m3 for every method: TF-IDF with family .995,
.945, .776; old method with family and variants .980, .900, .781; R-GCN k=2 .785, .513, .422. At m3
no method is above .781. The R-GCN's gain from family is +.077 (k2 − k0) at m1, +.014 at m2 (the
interval includes 0) and −.065 at m3; the family text methods keep a lead over TF-IDF without
family at m1 and m2 (−.062 and −.166 for TF-IDF − TF-IDF with family) and a smaller one at m3
(−.047). Queries ranked below 10 over the 600 m queries (target in the list): R-GCN k=0 134, old
method own facts 132, k=3 123, k=1 119, k=2 115, old method with family 79, TF-IDF 34, sentence
transformer 26, old method with family and variants 14, TF-IDF with family 10; one m3 query is below
10 for all thirteen methods, and one target per m tier is absent from the candidate list. Without
blocking the family text methods lose more than the plain ones at m3 (MRR .448 for TF-IDF with
family and variants against .629 for TF-IDF with variants, .762 and .716 with blocking). So the
benchmark is no longer saturated at m2 and m3, and the conclusion about when family helps now also
rests on m1 to m3 as well as t1, t2, t4 and t6. The m levels are a sensitivity ladder, not measured
rates (see the tier table).

Failure cases per tier are in `failures.md` (gitignored), not yet re-read after the rerun.

**Nameless records** (`rq1_unblocked/nameless_candidates.csv`, no ground truth). 1,605 real
records with a missing surname or given names were searched against all 140,045 people, 10
suggestions per method (160,500 rows). Every query gets 10 candidates, and the top TF-IDF-with-
family-and-variants score is at least .5 for 1,601 of the 1,605 (median .78, 378 at .9 or more), so
the score does not separate good from poor suggestions. The methods disagree: TF-IDF with family
picks the same first suggestion as TF-IDF with family and variants for 95% of queries, but
the R-GCNs and the sentence transformer agree with it for only 12%. For 87% of the queries (1,397)
the first TF-IDF suggestion is in the query's own tree, so it is usually a relative or a repeated
mention there, not a cross-tree duplicate. Only 171 queries get the same first suggestion from all
four family methods (TF-IDF with family and variants, TF-IDF with family, R-GCN k=2 and k=3), and 212
from at least three. Treat these as leads to check by hand, not as matches; to make them useful,
restrict candidates to other trees and review a sample.

## Name-search study (RQ1 part 1; ADR 0010)

RQ1 has two parts. Part 1 is a preliminary study of the name step of the old method: how well do
exact names, the library's variant keys, Soundex, Daitch-Mokotoff, FONEM, Double Metaphone (and,
as an extra encoder only, Beider-Morse; too slow on the full population) and the new graded
comparison find the same person's other record by name? Part 2 is the retrieval table above;
the phonetic encoders are not scored as rankers in it (`rq1_webtrees*.yaml` leave them out;
`tiny_test.yaml` still runs them). The phonetic codes come from `abydos`, computed from the
library's normalised names, never from the stored `n_soundex_*` columns.

```bash
uv run python scripts/phonetic_fidelity.py --config configs/rq1_webtrees.yaml
#   do our Soundex / Daitch-Mokotoff codes equal the ones WebTrees stored? -> results/phonetic_fidelity/
uv run python scripts/name_search_eval.py --config configs/rq1_webtrees.yaml
#   match rates on real pairs, bucket sizes, spelling pairs -> results/name_search/ and results/name_search_unbiased/
```
`name_search_eval.py` options: `--min-criteria` (old-method pairs, default 4), `--n-clones`
(tier-1 sample, default 2000), `--bucket-sample` (default 10000), `--encoders`. Each script loads
the snapshot once (a few minutes, no GPU).

Findings (before the redesign; the graded comparison is added as an encoder and the study is to be
rerun, on the labelled RQ2 matches and on purified sets):
- Our Soundex reproduces the stored WebTrees codes (100% given name, 99.99% surname). Daitch-
  Mokotoff only shares at least one code (98–99.8%): the WebTrees table differs for initial C/J.
- The first pair set, structurally matched real pairs (n=704: same sex, birth year and
  *identical* father's and mother's names), is name-selected and biased: it favours trees that
  write names consistently (59% identical own names). Share of pairs where surname and given-name
  keys both match: 92.2% exact, 93.0% library keys, 93.3% FONEM, 94.2–94.3% Soundex / DM / Double
  Metaphone.
- Two sets chosen without any name (`acadian_er.baselines.name_pairs`): shared citation (same source
  title, PAGE, event and full date, different trees; n=160; 31.2% identical own names) and same
  marriage (same full marriage date, same sex and birth year of the paired person, spouses' birth
  years agree when both known; n=1,576; 36.2% identical):

  | encoder | shared citation | same marriage |
  |---|---|---|
  | exact | 71.9% | 81.3% |
  | library keys | 76.9% | 84.0% |
  | Soundex | 80.0% | 85.3% |
  | Daitch-Mokotoff | 80.6% | 85.1% |
  | FONEM | 74.4% | 82.4% |
  | Double Metaphone | 80.6% | 85.0% |

  On these sets the library keys and the phonetic codes find clearly more than exact names (shared
  citations: 72% exact names, 77% library keys, 80–81% Soundex / DM / Double Metaphone; marriages:
  81%, 84%, 85%), so the finding on the name-selected set above, that no encoder finds many more,
  holds only for that set.

  For relatives (father / mother / spouse, both sides present), same marriage: exact 76.8 / 72.8 /
  79.4%, library keys 80.2 / 77.3 / 83.2%, Soundex 82.9 / 81.5 / 84.4%, FONEM 78.3 / 75.4 / 81.1%;
  shared citation: exact 73.0 / 77.6 / 79.4%, library keys 75.7 / 78.2 / 83.2%, Soundex 79.6 /
  82.3 / 83.2% (n = 147–152 parents, 131 spouses; other encoders in `table.md`).
  Construction counts, same marriage: 21,071 marriage-date collisions in groups of at most 4, of
  which 15,387 dropped because a birth year is unknown, 3,976 because the birth years differ and 99
  because the spouses' birth years differ (34,806 more skipped in larger groups); shared citation:
  406 pairs, 330 with a full date, 31 dropped for different sex, 10 in groups over the cap. Search
  noise (other people sharing the key, median): 27 exact, 29 FONEM, 36 library keys, 50 Soundex /
  Double Metaphone, 57 DM.
- **Caveat: these name-independent sets are not clean.** They are unlabelled, and dates and pages
  can collide by chance. A blind judgement of 40 sampled pairs per set (a Haiku judge, recounted by
  script) found 7 of 40 shared-citation pairs and 6 of 40 same-marriage pairs to be different people,
  3 unsure. Those pairs are ones no encoder matches, so they lower every encoder's recall alike. On
  the 64 pairs judged same or likely same: exact 92%, library variants 98%, FONEM 94%, Soundex 97%
  (small sample; the judge also saw the names). So the raw gain of the keys over exact names on the
  sets above is 3–9 points, but about 2–6 points on the pairs judged true, with variants best.
  Purify the sets (e.g. also require a matching birth place or spouse birth year) or use the RQ2
  labelled matches before relying on them.
- Surnames shared by 3+ people: beyond what the variant table merges, FONEM merges 57 spelling
  pairs against 1,715–2,443 for Soundex, DM and Double Metaphone (comeau/cowan, comeau/heon). A blind
  check of 40 extra merges per encoder (Haiku judge, recounted): judged different surnames for
  Soundex 34/40, DM 36/40, Double Metaphone 36/40, FONEM 11/40 (20 variants, 9 unsure). The judge
  misses Acadian anglicised forms (Geddry/Guidry, Amiro/Amirault), so "different" is if anything too
  high. Of the spellings the table merges but an encoder misses, most were judged real variants
  (21–27 of 38–40 per encoder). Claim: FONEM is far more precise for Acadian surnames, and the
  variant table catches real variants that phonetic codes miss.
- Old-method pairs (`person_comparisons`) all have identical names by construction, so they are
  useless for evaluating name codes (a sanity check only). Tier-1 clone results are partly circular
  (noise drawn from the same variant table).
- Limits of phonetic codes: they compare sounds in one language and do not link Marie/Maria,
  Élisabeth/Isabelle, Jacques/James or Guillaume/William; Soundex and DM do not merge Comeau/Comeaux
  (C500 vs C520); FONEM keeps a final T (Boudreau/Boudrot stay apart). Phonetic scoring (ADR 0010)
  gives a surname match 1 plus the Jaccard overlap of given-name code sets.
- Different parents are never used as evidence of different people here; the caveat about what
  they do mean is in [DATASET_NOTES.md](DATASET_NOTES.md).

## Threats to validity

- **Clones are not real duplicates.** A clone is a copy of the same record plus controlled noise.
  Real duplicates differ in ways we do not model (different sources, transcription errors,
  conflicting facts, partial merges). The tiers are stress tests, not a sample of real variation.
  RQ2 on real labelled pairs partly addresses this.
- **Single damages are mild; the combined tiers are guesses.** Each of t1 to t6 applies one kind
  of damage, and the sizes are guesses. On those tiers most methods are at the ceiling and no query
  is missed by every method. The combined tiers m1 to m3 (ADR 0017) add several damages at once at
  three severities and do produce misses (see Results), but their levels are a sensitivity ladder,
  not measured rates; the planned "realistic mix" at rates measured on the labelled real matches
  comes after RQ2 labelling.
- **Augmentation–tier overlap.** The R-GCN is trained with record noise (dropped given name,
  dropped or shifted dates, name variants, dropped links) that overlaps t1, t2 and t4 and can favour
  it there. The augmentations leave out dit-name swaps, blanked parent names and line removal
  (t3, t5). The attribute baselines get no training (ADR 0004).
- **Clone neighbourhood depth.** See Design; mitigated by the depth-1, 2 and 3 runs.
- **Candidate generation bounds recall.** One shared list means a blocking miss is everyone's miss;
  reported as candidate recall but it can hide differences.
  It also leaves out, for every method, a duplicate recorded under a different part of the same
  given name ("Marie" in one tree, "Louise" in the other); see Possible avenues.
- **Anchor selection bias.** Anchors are well-documented by construction (score ≥ 4 while the
  median person has 3), so results may not transfer to sparse records, the common case.
- **The old method is not attribute-only.** `criteria_family` compares spouses', parents' and
  children's names; `criteria_own` is its k=0 ablation (ADR 0011).
- **Leakage between clone and original.** The original stays in the graph and the clone's relatives
  are copies of the original's relatives; a method could match relatives rather than the person.
  That is the intended signal; tiers 3–5 control how much survives.
- **Circular name noise.** Tier-1 noise and the variant-aware methods draw on the same variant
  table; the graded comparison reduces but does not remove this.
- **Name-search sets are noisy** (see the caveat above).
- **Library name table and checkpoints.** The k=1/k=2 R-GCN results once shifted (−.0025 on t2: one
  query, rank 1 to 2, at both clone depths) because "elise" was added to the library's name table
  after the k=0..2 checkpoints were trained; `evaluate` rebuilds features with the current library,
  so the old checkpoints saw different features, and the k=3 versus k=2 comparison was not like for
  like. Fix: run manifests record the library commit, and the rerun retrained every checkpoint.
- **Real data only.** Synthetic results were a pipeline check and are not reported.
- **Synthetic generator.** Tests and development use `commun.synthetique`; its assumptions are in
  [DATA_MODEL.md](DATA_MODEL.md).

## Possible avenues (not implemented)

Ideas raised on 2026-12-19, after the results were in. They were not built or run; nothing in the
report or in [Results](#results-clone-depth-1-rerun-2026-12-18) depends on them.

- **Compare relatives role by role, with soft scores.** The R-GCN probably struggles because it
  averages each person's relatives into one vector: a missing or damaged relative shifts the whole
  embedding, relatives are never lined up by role (father with father), and a relative absent from one
  tree looks like disagreement, not like "unknown". This matches where it loses (t4, m3). The existing
  criteria method avoids these problems but scores names as yes/no. A middle way:
  - own similarity: TF-IDF on the person's own record, as in `tfidf_own`;
  - relatives (one link): father with father, mother with mother, spouses and children paired by best
    match; each relative scored as the mean of the parts available on both sides: name by the graded
    comparison (1 if identical, variant or subset of given names, else 0) and birth year (1 if within
    2 years, else 0);
  - a role missing on either side is skipped, so absence counts as unknown;
  - score = ½ × own + ½ × mean of the available relative scores, or own alone if no role is shared.

  It would run on the same 1,800 queries and candidate lists with the same paired intervals, against
  `tfidf_family`, the criteria method with family and variants, and the R-GCN at k=2. Most tiers are
  at the ceiling already, so only t4, m2 and m3 leave room for a difference. Because the idea came
  after seeing the results, fix every setting in writing before the first run and do not tune it.
  Check first whether the library's variant groups cover a dit name standing in for a given name.
- **Learned embeddings of relatives compared one by one.** The same structure, with each relative
  embedded separately and compared role by role, instead of TF-IDF and the graded comparison. Our
  result says the R-GCN did not help; it says nothing about learned models of this kind.
- **Different parts of the same given name in two trees.** "Marie Louise Comeau" can be recorded as
  "Marie Comeau" in one tree and "Louise Comeau" in another. The graded comparison already handles one
  tree having the full name (t1). When each tree has a different part, only the surname is shared, so
  the relatives would have to decide. The candidate list requires a shared given name, so no method
  gets a chance on these pairs (see Threats to validity). Testing it needs a new damage (a given name
  replaced by another of the person's own given names), run without the candidate list.
