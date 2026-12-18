# RQ1: retrieval

> Do R-GCN neighbourhood embeddings rank the true duplicate higher than attribute-only
> methods, and under which kinds of noise?

This file is the single home for the RQ1 design, methods, metrics, how to run it, and its
results. RQ2 is in [RQ2.md](RQ2.md); status and open work are in [PROGRESS.md](PROGRESS.md).

**Every number in this file comes from runs made before the name-variant redesign**
(ADR [0015](decisions/0015-graded-name-comparison.md)). The redesign is implemented and tested
but not yet run; all of RQ1 (every method, R-GCN k=0..3, clone depths 1, 2 and 3) will be rerun
and the tables replaced.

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
| `exact_name` | alias of `criteria_family` for old configs | exact |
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
Stages: `snapshot synth benchmark train evaluate report rq1 rq1-unblocked rq2-candidates rq2-retag rq2 rq2-synthetic`.
Get the real data first (README, "Getting the real data").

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
acadian-er rq1       --config configs/rq1_webtrees.yaml   # benchmark + train + evaluate (~14 min on a 6 GB GPU)
# or one stage at a time:
acadian-er benchmark --config configs/dev_synthetic.yaml  # anchors, clones, tiers, candidates
acadian-er train     --config configs/dev_synthetic.yaml  # one R-GCN per k in train.ks
acadian-er evaluate  --config configs/dev_synthetic.yaml  # every method in rq1.methods
acadian-er rq1-unblocked --config configs/rq1_webtrees.yaml  # no blocking: whole-population search (needs the benchmark and checkpoints)
acadian-er report    --config configs/rq1_webtrees.yaml   # rebuild summary, CIs, report.md from per_query.csv
uv run python scripts/rq1_failures.py --config configs/rq1_webtrees.yaml [--top 25]
```

For long runs launch outside an interactive session (`nohup uv run acadian-er rq1 --config … >
results/logs/<name>.log 2>&1 &`). Depth 3 with k=3 is slow (CPU-bound neighbourhood building);
time it rather than guess.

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
| `per_query.csv` | the target's rank for every method and query |
| `ci.csv`, `paired.csv` | bootstrap intervals and paired MRR differences |
| `failures.md` | per tier, queries where k=2 ranks worse or better than k=0 and where every method has rank > 10, with perturbation string, list size and each method's rank (prints only `tree/xref`) |
| `checkpoints/rgcn_k{k}.pt` (+ `.json`) | encoder and loss history |
| `benchmark.out_dir/` (`people/`, `queries.jsonl`, `benchmark.json`) | population plus clones, labelled queries, anchors and clone trees |

## Results (clone depth 1, before the name-variant redesign)

Source: `results/rq1_webtrees/rq1/summary.csv` and `paired.csv` (and `results/rq1_webtrees_depth2/`
for depth 2), made on the snapshot of 140,045 people with the library as of 2026-12-17/18.
200 queries per tier; MRR. The earlier run without `tfidf_family` is kept in
`results/rq1_webtrees_before_tfidf_family`.

| method | t0 | t1 name | t2 dates | t3 parents | t4 relatives | t5 one line | all |
|---|---|---|---|---|---|---|---|
| old method, own facts (`criteria_own`) | .961 | .515 | .837 | .947 | .957 | .946 | .860 |
| old method, with family (`criteria_family`) | .998 | .568 | .997 | .995 | .985 | .995 | .923 |
| TF-IDF | .995 | .985 | .891 | .993 | .939 | .993 | .966 |
| TF-IDF with family (`tfidf_family`) | 1.000 | .995 | 1.000 | 1.000 | .934 | 1.000 | .988 |
| sentence transformer | .998 | .966 | .907 | .995 | .908 | .995 | .961 |
| R-GCN k=0 | .990 | .671 | .788 | .988 | .936 | .988 | .893 |
| R-GCN k=1 | .998 | .721 | .865 | .993 | .917 | .995 | .915 |
| R-GCN k=2 | 1.000 | .754 | .886 | 1.000 | .868 | .993 | .917 |

Paired MRR differences, 95% bootstrap CI (* = excludes 0):

| a − b | t1 name | t2 dates | t4 relatives | all |
|---|---|---|---|---|
| k1 − k0 | +.050* | +.078* | −.019 | +.021* |
| k2 − k0 | +.083* | +.099* | −.068* | +.024* |
| k2 − k1 | +.034* | +.021* | −.049* | +.002 |
| TF-IDF − k2 | +.231* | +.005 | +.071* | +.049* |
| TF-IDF − TF-IDF with family | −.010* | −.109* | +.005 | −.022* |
| sentence transformer − k2 | +.212* | +.020 | +.040 | +.045* |
| old method family − own | +.053* | +.160* | +.028* | +.062* |
| old method own − k0 | −.156* | +.050* | +.021 | −.033* |
| old method family − k2 | −.187* | +.111* | +.117* | +.006 |

What the tables say:
- Family (k ≥ 1) beats the record alone on name and date noise, significantly; two hops beat
  one only slightly (and not significantly on t1 at depth 2); a damaged neighbourhood (t4) makes
  k=2 worse than k=0. On dates the R-GCN k=2 ties the text methods; on names they beat it clearly.
- Family helps the old method on every tier (family − own +.062 overall, +.160 on dates), as it
  helps the R-GCN. With family the old method ties R-GCN k=2 overall (+.006, not significant),
  loses on names (−.187) and wins on dates and damaged neighbourhoods; its own-facts version is
  below R-GCN k=0 overall (−.033). Lifespan (`periode_estimee`) is in neither version: it uses
  children's birth years, and the library never counts it as a concordant criterion.
- Adding relatives' names to TF-IDF helps on names and especially on dates (t2 .891 to 1.000) and
  is neutral when the neighbourhood is damaged (t4); the all-tier gain is .022 (CI excludes 0);
  depth 2 gives .989 overall and a difference of −.023. The text baselines remain best overall.
- t0, t3, t5 are at the ceiling for most methods; only t1, t2, t4 separate them (a limitation).
- Depth-2 cloning agrees with depth 1 within 0.015 MRR on every method and tier: the conclusions
  do not depend on clone depth.

**R-GCN k=3** (`summary.csv`, `paired.csv`; ADR 0013). MRR, all tiers / t1 / t2 / t4:
clone depth 1: k=2 .916 / .754 / .884 / .868, k=3 .918 / .769 / .898 / .847; clone depth 2:
k=2 .915 / .750 / .886 / .862, k=3 .918 / .766 / .897 / .846. Bootstrap k2 − k3: −.001 (depth 1),
−.004 (depth 2) overall; no tier's interval excludes 0. A third hop adds nothing measurable. The
fair test (clones copied 3 hops deep) was stopped before finishing and is part of the rerun.
The k=1 and k=2 rows moved by one query's rank on t2 (−.0025) when k=3 was added; the cause was a
library change, not the k=3 code (see PROGRESS, "Resolved"), so quote the table above for k=0..2
and treat the k=2 versus k=3 comparison above as not like for like until the rerun.

**Failure cases** (`failures.md`, gitignored):
- t1: the graph helps most when the first given name is dropped (k0 .607 to k2 .721) and when the
  dit is used as the given name (k0 is worst there, k2 helps only partly); with a given-name
  variant every method is at about .99 except the exact-name old method (.83).
- t2: shifting dates hurts little; removing them hurts. With two facts removed: k0 .455, k2 .563,
  TF-IDF .640, old method with family .971 (it scores the same-name pool plus matching criteria,
  which include relatives, so losing dates costs it little).
- t4: k2's losses are almost all queries left with a single relative (k0 .962 vs k2 .822): with
  little family, the 2-hop view pulls in unrelated people.
- Only 1 of 1,200 queries fails for every method, and it is a candidate-generation miss.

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
- **One damage at a time.** Each tier applies one kind of damage, modelled on patterns seen in the
  data but never combined, and the sizes are guesses. Planned: after RQ2 labelling, measure how
  labelled real matches differ and add a "realistic mix" tier at those rates.
- **Augmentation–tier overlap.** The R-GCN is trained with record noise (dropped given name,
  dropped or shifted dates, name variants, dropped links) that overlaps t1, t2 and t4 and can favour
  it there. The augmentations leave out dit-name swaps, blanked parent names and line removal
  (t3, t5). The attribute baselines get no training (ADR 0004).
- **Clone neighbourhood depth.** See Design; mitigated by the depth-1, 2 and 3 runs.
- **Candidate generation bounds recall.** One shared list means a blocking miss is everyone's miss;
  reported as candidate recall but it can hide differences.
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
- **Real data only.** Synthetic results were a pipeline check and are not reported.
- **Synthetic generator.** Tests and development use `commun.synthetique`; its assumptions are in
  [DATA_MODEL.md](DATA_MODEL.md).
