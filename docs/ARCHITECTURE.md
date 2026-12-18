# Architecture

## Data flow

```mermaid
flowchart LR
  subgraph GA["genealogie_acadienne (pinned dependency)"]
    DB[(WebTrees wt_*<br/>MariaDB or<br/>Parquet export)]
    LOAD["charger_personnes<br/>charger_groupe"]
    MODEL["Personne<br/>(Proche, Mariage)"]
    CMP["comparer<br/>criteres_concordants"]
    NOMS["normaliser · alias_dit<br/>tokens_prenoms · trouver_paires"]
    SNAP["donnees.instantane<br/>Parquet snapshots"]
    SYN["commun.synthetique<br/>synthetic population"]
    VAR["commun.variantes<br/>NiveauNom graded comparison"]
    CAND["commun.candidats<br/>relaxed-name blocking"]
    DATES["commun.dates"]
    VOIS["commun.voisinage<br/>typed links, k hops"]
    CLO["commun.clonage"]
    DB --> LOAD --> MODEL
  end

  subgraph LS["acadian_er.lib_staging (waiting area, currently empty)"]
    NEW["future library-bound modules"]
  end

  subgraph ER["acadian_er (project-specific)"]
    GRAPH["graph<br/>features + PyG edges<br/>k-hop ego batches"]
    BENCH["benchmark<br/>clone + tiers t0–t5"]
    BASE["baselines<br/>criteria_own · criteria_family(_variants) · soundex · daitch_mokotoff · fonem · double_metaphone (RQ1 part 1: name-search study) · tfidf(_family)(_variants) · sentence_transformer(_variants)"]
    RGCN["model<br/>R-GCN k=0..3<br/>3 name channels<br/>InfoNCE training"]
    EVAL["evaluation<br/>Recall@K · MRR"]
    RQ2["rq2<br/>sources · context · prompt · backends<br/>parse · faithfulness · labels"]
    LAB["labeller/<br/>local labelling page"]
    EXP["experiments + cli<br/>YAML configs"]
  end

  MODEL --> SNAP
  SYN --> SNAP
  SNAP -->|list of Personne| BENCH
  NOMS --> VAR --> CAND
  CAND --> BENCH
  CLO --> BENCH
  NEW -. moves to .-> GA
  VOIS --> GRAPH
  VOIS --> BENCH
  DATES --> BENCH
  BENCH --> GRAPH --> RGCN
  BENCH --> BASE
  CMP --> BASE
  RGCN --> EVAL
  BASE --> EVAL
  BASE -->|tfidf top-n, old-method pairs| RQ2
  LAB -->|labels| RQ2
  VOIS --> RQ2
  EXP -. drives .-> BENCH & RGCN & EVAL & RQ2
```

General-purpose tools (names, candidates, dates, neighbourhoods, cloning, synthetic
data, snapshots) live in the library; they started in `lib_staging` and moved on
2026-11-20 (see LIBRARY_STAGING.md).

The boundary is one-way:
- `lib_staging` (and the library) import only `genealogie_acadienne` and light
  libraries (pandas, pyarrow, numpy, stdlib). `tests/lib_staging/test_frontiere.py`
  enforces this for `lib_staging`.
- Project code may import anything.

## The common currency: `list[Personne]`

Every stage passes `genealogie_acadienne.Personne` objects around. They come from:
- the database: `charger_groupe`, exported once by `donnees.instantane` into Parquet;
- or the synthetic generator: `commun.synthetique.generer_population`.

Both produce the same objects, so the experiments cannot tell which source they got.
People are keyed by `(tree_id, person_id)` (`commun.voisinage.Cle`). Relatives are
linked through `Proche.person_id` and `Mariage.conjoint_id`, which were added to the
library for this project.

## Modules and interfaces

| Module | Main interface |
| --- | --- |
| library `donnees.instantane` | `ecrire_instantane(personnes, dossier, source)`, `lire_instantane(dossier) -> list[Personne]`, `instantane_depuis_base(conn, dossier)` |
| library `commun.synthetique` | `generer_population(graine, ...) -> PopulationSynthetique(personnes, identites)` |
| library `commun.candidats` | `IndexCandidats(population).candidats(p, arbres_exclus=...) -> list[Cle]` |
| library `commun.voisinage` | `liens_de(p)`, `tous_les_liens(index)`, `voisinage(cle, index, k)`, `proches_par_role(p, index)` |
| library `commun.clonage` | `choisir_bien_documentees(index, n, rng, ...)`, `cloner_famille(depart, index, tree_id, prefixe, profondeur)` |
| library `commun.variantes` / `dates` | keys (`cle_prenom`, `cle_nom_famille`, `cles_prenoms`, `cles_nom`) and the graded comparison (`comparer_cles(a, b, phonetique) -> level NiveauNom`, `meme_nom`); `analyser_date`, `decaler_date`, `ecart_annees` |
| `graph` | `build_graph(people, FeatureConfig) -> FamilyGraph` (PyG `Data(x, edge_index, edge_type)` + CSR; name channels per `features.name_channels`; place features skip generic tokens, `GENERIC_PLACE_TOKENS`); `ego_batch(graph, centres, k) -> EgoBatch` |
| `benchmark` | `build_benchmark(population, cfg) -> Benchmark(people, queries, anchors, clone_trees)`; `Query(tier, query, target, candidates, perturbation)` |
| `baselines` / `experiments.rq1.RGCNRanker` | `Ranker.score(query, candidates) -> np.ndarray` (higher = more likely the same) |
| `model` | `RGCNEncoder(in_dim, num_relations, k, ModelConfig)`; `train_encoder(graph, k, cfg, exclude)`; `embed(enc, graph, keys, cfg)` |
| `evaluation` | `rank_of_target(scores, candidates, target, query, seed)`; `summarise(per_query, ks)` |
| `rq2` | `sources` (the six pair pools, `select_pairs`, `name_relation`, `name_comparison`); `build_context(a, b, index, k) -> PairContext`; `build_prompt(ctx)`; `LLMBackend.complete(system, user) -> str`; `parse_response(text) -> Verdict`; `check_faithfulness(evidence, ctx)`; `verification_metrics(rows)` |
| `experiments` | `stage_benchmark / stage_train / stage_evaluate / run_rq1`; `stage_candidates / stage_retag / stage_verify` |
| `labeller/serve.py` | stdlib page: reads `rq2.candidates_out`, writes `rq2.labels_path`; hides source, tag and same-tree flag |
| `cli` | `acadian-er <stage> --config <yaml>` |

## RQ1 pipeline

1. **Population**: a snapshot or synthetic data (`data.load_population`).
2. **Benchmark** (`benchmark.build_benchmark`): anchors are sampled among well-documented
   people. For each tier, each anchor plus its immediate family is cloned into tree
   `900 + tier`, and that tier's perturbation is applied to the clone. The query is the
   clone and the target is the original. Candidates come from the relaxed-name index
   over the original population and never include clone trees.
3. **Training** (`model.train_encoder`): one encoder per k, trained on the population
   without clones. Benchmark anchors are never used as training anchors.
4. **Ranking**: every method scores the same candidate list for every query. The R-GCN
   embeds queries in the graph that includes the clones, so a clone's neighbourhood is
   its cloned (perturbed) family.
5. **Evaluation**: rank of the target with seeded tie-breaking, then Recall@5,
   Recall@10 and MRR per tier and overall, plus candidate-list recall. Every method ranks the
   same name-blocked list (variant-aware when `benchmark.variant_candidates` is on); none compares
   against the whole database.

## RQ2 pipeline

1. `rq2-candidates`: six pair sources with quotas (`rq2/sources.py`; `docs/RQ2.md`), exported
   as JSONL with `label: null`; the file is then frozen. The labeller writes the labels;
   `rq2-retag` recomputes `name_relation` tags into `*.retagged.jsonl` without regenerating pairs.
2. `rq2`: for each labelled pair and each k in `rq2.ks` (0, 1, 2 local; 0..3 hosted):
   - build a context of facts with IDs, ending with the computed `[name_comparison]` fact;
   - prompt the backend (`fake`, `ollama` or `openai_compat`);
   - parse the reply into a verdict plus cited evidence;
   - check every citation against the context.
   Then compute the metrics.

## Outputs

`results/<config.name>/rq1/` and `results/<config.name>/rq2/` each hold `summary.csv`,
`report.md`, the per-item data (`per_query.csv` or `responses.jsonl`), `config.yaml`
and `manifest.json` (git commit, library commit and whether the library had uncommitted changes,
seed, timestamp). Checkpoints are in `rq1/checkpoints/`.

## Name channels and variant rows

Names are compared in three ways in the project, all through the library (ADR 0015): the exact
normalised name (old method), the graded comparison (candidate list, `criteria_family_variants`,
RQ2 sources and tags, the prompt's computed fact), and name channels in features. The R-GCN
features hold three name channels, each hashed into its own slice of the given-name and surname
blocks: original spelling, variant-group keys, FONEM codes (`features.name_channels`). The text
baselines' `_variants` rows score a pair as the best over up to 4 profiles per person. The
phonetic function (FONEM) is project code (`baselines/phonetic.py`, `abydos`) and is passed into the
library's comparison.
