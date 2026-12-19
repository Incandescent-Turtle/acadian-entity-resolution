# Decisions

One entry per design decision: what was decided, why, and what was rejected. Entries are
not rewritten later. A later entry supersedes an earlier one, and the earlier one says so in
one line. Numbers are kept because code comments and the report cite them ("ADR 0017").
Results and run status are in `RQ1.md`, `RQ2.md` and `PROGRESS.md`, not here.

<a id="0001"></a>
## 0001. Fix `Personne` gaps in the library itself

**Decision.** The library `genealogie_acadienne` (branch `package-module`) is extended where
`Personne` lacks something this project needs. This repo defines no person model of its own and
pins the library commit.

**Why.** `Personne` had no relative IDs (no family graph), no given-name/surname split, no
alternative names, no full dates and no places. The alternative was sidecar tables in this repo;
the library's owner chose to change the library.

**What moved into the library** (all on `package-module`; the pin is in `pyproject.toml`):
- Model gaps (`f860afa`..`93a34cf`): `Proche.person_id`, `Mariage.conjoint_id`; `prenoms`,
  `nom_famille`, `noms_alternatifs`; `dates`, `lieux`, `Mariage.date`/`lieu` from the raw GEDCOM;
  `alias_dit`, `tokens_prenoms`, `trouver_paires` from the `appariement-prenoms` branch.
- Staged modules, moved 2026-11-20 (`c6a8b3f`..`58f6445`): `noms_variantes` -> `commun/variantes.py`;
  `candidats` -> `commun/candidats.py`; `dates` -> `commun/dates.py`; `voisinage` ->
  `commun/voisinage.py`; the generic part of `benchmark/clone.py` -> `commun/clonage.py`;
  `synthetique` -> `commun/synthetique.py`; `instantane` -> `donnees/instantane.py`.
- Later: name cleaning, `NiveauNom`, `paires_meme_citation`, `meme_nom_variante` / `cles_nom` (ADR 0014, 0015).
- Stays here: the perturbation tiers (`acadian_er.benchmark.tiers`), which are specific to the study.

**Staging rule.** General-purpose code may wait in `src/acadian_er/lib_staging/` before moving into the library (a copy plus a pin bump); the rules are in `CLAUDE.md`, "Library staging rules". The area is empty now.

**Notes.** The loader SQL is tested against an SQLite stand-in, not MariaDB; the first real snapshot is the real test.

<a id="0002"></a>
## 0002. PyTorch 2.14 from the CUDA 12.6 index

**Decision.** Pin `torch==2.14.1+cu126` (`pyproject.toml`: `torch>=2.14,<2.15`) and
`torch-geometric==2.8.1`. The project targets Pascal-generation GPUs (sm_61), hence cu126.

**Why.** PyTorch's CUDA 12.8/12.9 builds dropped Maxwell and Pascal, and CUDA 13 builds do not
support them. The cu126 wheels still include sm_50, sm_60 and sm_61. PyTorch has announced that
2.14 is the last release with cu126 wheels. Python 3.13 is required by the library.

**Notes.**
- `uv` takes torch from the cu126 index on Windows and Linux/WSL2 (`[tool.uv]`). Plain PyPI would
  give CPU-only torch on Windows and cu128+ (no Pascal) on Linux. The driver must support CUDA 12.6.
- On Linux the torch NVIDIA runtime wheels are listed explicitly, because uv locks torch's dependencies from the Windows wheel metadata.
- A later PyTorch upgrade means a source build or another GPU. Other machines and CI must use the cu126 index (or CPU wheels) to get the same version.
- Sources: [Maxwell and Pascal removed from CUDA 12.8/12.9 builds](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128),
  [CUDA 12.6 wheels no longer published from 2.15](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432),
  [pytorch/pytorch#157517](https://github.com/pytorch/pytorch/issues/157517) (sm_61 on CUDA 12.8 builds).
- `RGCNConv` needs no `pyg-lib` or `torch-sparse`; it falls back to a per-relation loop (3 relations).

<a id="0003"></a>
## 0003. PyG `RGCNConv` with per-centre k-hop ego subgraphs

**Decision.** Use PyG `RGCNConv` (mean aggregation, root weight, optional basis decomposition),
one layer per hop, over typed edges (parent_of, child_of, spouse_of). Each batch is the disjoint
union of each centre's own k-hop ego subgraph, built in NumPy from a CSR adjacency
(`graph/ego.py`). k=0 is the same model with no convolution.

**Why.** `NeighborLoader` needs `pyg-lib` or `torch-sparse`, whose Windows / Python 3.13 wheels are
unreliable. With shared-neighbourhood batches a centre's receptive field depends on the rest of the
batch. Ego subgraphs make an embedding depend exactly on its k-hop family, which is what RQ1 compares.

**Notes.**
- Neighbours are not sampled: every neighbour within k hops is used (families are small).
- Nodes shared by several centres are computed more than once. Acceptable at family size.

<a id="0004"></a>
## 0004. Self-supervised contrastive training

**Decision.** Symmetric InfoNCE with in-batch negatives. Each anchor gets two views; in each view
every node of the anchor's k-hop ego graph gets an independently augmented record and family links
are dropped at random. Augmentations: drop the first given name, swap a given-name variant, drop
dated facts and shift years, drop places, drop links (p = 0.3). Temperature 0.1, AdamW (lr 1e-3,
weight decay 1e-4), 10 epochs of 20k anchors, batch 256. Benchmark anchors are never training
anchors. One encoder per k, same seed and settings.

**Why.** There are no labelled duplicates for training: the real labels (RQ2) are reserved for
evaluation and the clone benchmark is for testing. No labels are needed, so the same procedure runs
on the real snapshot.

**Rejected.** A supervised loss on synthetic duplicates (learns the generator's noise); link
prediction (learns kinship, not identity); triplet loss with mined negatives (possible later).

**Notes.**
- **Leakage risk:** the augmentations overlap tiers 1, 2 and 4, which may favour the R-GCN there. Dit-name swaps, blanked parents' names (t3) and line removal (t5) are not augmentations. k=0 gets the same training, so the k-comparison is fair; attribute baselines are untrained. Reported as a threat to validity.
- In-batch negatives are mostly easy. Hard negatives (same-name candidates) risk false negatives, since true duplicates exist across trees.

<a id="0005"></a>
## 0005. Two attribute-only text-embedding baselines

**Decision.** Implement both, chosen per config: `tfidf` (char 2-4-gram TF-IDF, `char_wb`, sublinear
TF, accents stripped, over `record_text(p)`; the default and the one tests use) and
`sentence_transformer` (`paraphrase-multilingual-MiniLM-L12-v2`, normalised embeddings). Both rank
by cosine similarity and see only the person's own facts (ADR 0007).

**Why.** RQ1 needs a strong attribute-only baseline. N-grams are cheap and robust to spelling; a
pretrained model may know Marie ~ Mary but is a black box not trained on genealogy.

**Notes.**
- Tests stay offline and deterministic (TF-IDF).
- The sentence model needs a one-time download; its version is set by `text_embedding.st_model`. Pin a revision for final runs.
- TF-IDF is fitted on the evaluation records: transductive but unsupervised, and the same for every query.

<a id="0006"></a>
## 0006. One relaxed-name candidate list; seeded tie-breaking

**Decision.** `genealogie_acadienne.commun.candidats` gives every query one candidate list, shared
by all methods. A candidate shares a surname key (spelling variants and dit aliases) and at least
one canonical given name; clone trees and the opposite known sex are excluded. Inside the list the
exact-name baseline ranks the old exact-name pool first (+100), then concordant criteria. Ties are
broken by a CRC32 hash of (seed, query, candidate), never by list order. A target absent from the
list has rank None: a miss, 0 for MRR; `candidate_recall` is reported separately.

**Why.** Rankers are comparable only on the same candidates. The old exact-name pool would miss
most tier-1 clones by construction. Differences between methods then come from scoring, not blocking.

**Notes.** Superseded in part by 0015: real configs now use the variant-aware list
(`benchmark.variant_candidates`). It is still one list for every method. No-blocking retrieval is 0016.

<a id="0007"></a>
## 0007. "Attribute-only" (k=0) means the person's own facts

**Decision.** The k=0 view (R-GCN features, text baselines' `record_text`, RQ2's k=0 context) uses
only the person's own facts: names (including alternative and dit names), sex, dates and places of
their events, marriage dates and places. It does not use relatives' names, spouse names or the
number of relatives. Family enters only through graph edges (R-GCN) or the 2-hop context (RQ2).

**Why.** `Personne` carries copies of relatives' names and birth years. Using them at k=0 would let
"attribute-only" methods see the family and muddy the k=0 vs k=1/2 contrast.

**Notes.**
- Enforced by `tests/test_graph.py::test_features_ignore_relatives` and `tests/test_baselines_and_metrics.py::test_record_text_is_attribute_only`.
- The old criteria method is run twice to remove its exception (ADR 0011).
- k=0 methods are weaker than "the record as a genealogist sees it"; stated in `RQ1.md` and `RQ2.md`.

<a id="0008"></a>
## 0008. RQ2 evidence by fact ID; OpenAI-compatible backend

**Decision.** Every fact is shown to the model as `[ID] value`, with role-path IDs such as
`A.birth.date`, `B.father.name`, `A.spouse1.mother.death.place`. The reply is JSON: verdict,
evidence `[{id, value}]`, rationale. A citation is faithful if its ID exists and its value matches
the fact after normalisation (containment either way, so "1745" matches "ABT 12 MAR 1745"). Parsing
is tolerant (fences, surrounding text, verdict synonyms); unparseable replies are `invalid`, never
mapped to a verdict. Backends: `fake` (offline, deterministic, optional hallucinated citation),
`ollama` (`/api/chat`, JSON format), `openai_compat` (OpenRouter and vLLM / llama.cpp / TGI, via
`/chat/completions`; key from an env var named in the config). Temperature 0, seed sent where supported.

**Why.** Free-text quotes are hard to verify; IDs make the faithfulness check exact and automatic.
Path-based IDs mean k=0 and k=2 share the IDs of the two records. One OpenAI-compatible backend
covers hosted and cluster servers.

**Notes.** Some servers reject `response_format` or `seed`: set `json_mode: false` or `seed: null`.
Only `httpx`, no provider SDK.

<a id="0009"></a>
## 0009. Clone depth: immediate family and 2 hops side by side (2026-11-20)

**Decision.** Run RQ1 at `clone_depth: 1` (immediate family, as specified; main result,
`configs/rq1_webtrees.yaml`) and at `clone_depth: 2` (full 2-hop neighbourhood copied; sensitivity,
`configs/rq1_webtrees_depth2.yaml`, synthetic `configs/dev_synthetic_depth2.yaml`). Same seed, so
the same anchors. Depth 3 was added by ADR 0013.

**Why.** At k=2 the original's neighbourhood includes grandparents, siblings and in-laws, but the
clone's reaches only what was cloned. Depth 1 probably understates what 2 hops can add; depth 2
shows how much, but its clones carry more copied structure and are easier for graph methods.

**Notes.** Tiers must stay meaningful at depth 2: t4 drops most copied relatives; t5 drops the other
parent and that parent's ancestors (siblings shared with the kept parent stay); t3 blanks parents' names only.

<a id="0010"></a>
## 0010. Phonetic name baselines (Soundex, Daitch-Mokotoff, FONEM, Double Metaphone)

**Decision.** Four baselines selectable in `rq1.methods`: `soundex`, `daitch_mokotoff`, `fonem`,
`double_metaphone` (`baselines/phonetic.py`), codes from `abydos` (GPL-3.0, pure Python, approved).
Codes are computed from the library's normalised names, never read from stored `n_soundex_*`
columns, because clones and perturbed records have none. Name units follow the library's blocking:
surname and each dit alias are surnames; given names are `tokens_prenoms`; a multi-word surname is
one word. Daitch-Mokotoff and Double Metaphone keep all codes as a set. Score = 1 if at least one
surname code is shared, plus the Jaccard overlap of given-name code sets (0 to 2). Candidates and ties
as in 0006. Soundex uses abydos `var="special"` to reproduce WebTrees' codes
(`scripts/phonetic_fidelity.py`). Beider-Morse is only an extra encoder in the name-search study.

**Why.** WebTrees finds similar names with Soundex and Daitch-Mokotoff; a name-code baseline asks how
far the person's own name gets you, and how good the site's name search is on mostly French names.

**Role (update 2026-12-17).** The encoders are RQ1 part 1: an analysis of how the old method finds
candidates by name (`scripts/name_search_eval.py`). They are no longer scored as rankers in the part 2
retrieval table and are removed from `rq1.methods` in `rq1_webtrees*.yaml`; the code stays and
`tiny_test.yaml` still runs them.

**Name-independent pair sets (update 2026-12-18).** `structural_pairs` selects same-person pairs by
identical parents' names, which favours trees that write names consistently, so it is labelled
"structural_exact_parents (name-selected, biased)". Two sets chosen without any name were added
(`acadian_er.baselines.name_pairs`): `shared_citation` (cross-tree records citing the same source
title, PAGE, event and full date) and `same_marriage` (cross-tree couples with the same full marriage
date; same sex and birth year; spouses' birth years agree when known). Group sizes are capped at 4.
Every encoder is also applied to father's, mother's and spouse's names. They are unlabelled and noisy
(`DATASET_NOTES.md`).

**Limits.**
- Codes compare sounds in one language: no Marie/Maria, Élisabeth/Isabelle, Jacques/James; the library's variant table does.
- Soundex and Daitch-Mokotoff do not merge Comeau/Comeaux; FONEM is French but keeps a final T (Boudreau/Boudrot).
- Attribute-only (ADR 0007).
- Real duplicates found by the old method cannot evaluate name codes: that method compares only identical normalised names.

**Notes.** One more runtime dependency (`abydos`, GPL-3.0): check against the project's licence.

<a id="0011"></a>
## 0011. The old method twice: `criteria_own` and `criteria_family`

**Decision.**
- `criteria_family`: the old method as-is (exact-name pool, then concordant criteria from `comparer`). It was `exact_name` before 2026-12-17; the alias was removed on 2026-12-18.
- `criteria_own`: same pool bonus (`POOL_BONUS` for an identical normalised name), but criteria count only own facts: `naissance`, `bapteme`, `deces`, `sepulture`. Library metric functions are called directly, filtered by name; no logic is copied. Left out: `mariage`, `ascendants`, `descendants` (relatives' names) and `periode_estimee` (uses marriages and children's birth years).
- Bootstrap pairs: criteria_family - criteria_own, criteria_own - rgcn_k0, criteria_family - rgcn_k2.

**Why.** The old method uses relatives' names, so it was the one exception to ADR 0007. RQ1 contrasts
R-GCN k=0 with k=1/2; the old method needs the same contrast.

**Notes.** ADR 0007 now has no exception (`tests/test_baselines_and_metrics.py::test_criteria_own_ignores_relatives_criteria_family_does_not`).
`criteria_own` has four criteria and ties often; ties follow 0006.

<a id="0012"></a>
## 0012. `tfidf_family`: the same text method with and without family

**Decision.**
- RQ1 baseline `tfidf_family`: identical to `tfidf` (same settings and candidate lists), but the text is `record_text(p)` plus ` | parents: A; B | spouses: C | children: D; E`, from the names on `Personne.parents`, `conjoints`, `enfants`, in that fixed order; empty groups are left out. `tfidf` stays own-facts only. Bootstrap pair `tfidf - tfidf_family` (MRR).
- RQ2 source 6 `tfidf_family_only` (quota 20, last in the order): for the same seeded query sample as `tfidf_names_differ`, pairs in the top `top_n` of `tfidf_family` but not of plain `tfidf`. Same rules as other sources.

**Why.** Every other method had a with/without-family contrast except the strongest baseline. RQ2
also needs candidates the own-facts ranker would not propose.

**Notes.** Added 2026-12-17 after the first RQ1 runs; evaluate was rerun on the existing benchmark and checkpoints, so other methods' ranks are unchanged. Source 6 is reported apart in RQ2 (a family-aware ranker proposes pairs whose families already agree, which favours k=2; see 0022).

<a id="0013"></a>
## 0013. R-GCN k=3 and depth-3 clones (2026-12-17)

**Decision.** `train.ks` is `[0, 1, 2, 3]` and `rq1.methods` includes `rgcn_k3` in the real and
synthetic RQ1 configs. Existing runs get only `rgcn_k3` trained (`acadian-er train --only-missing`)
and `evaluate` is rerun. New `configs/rq1_webtrees_depth3.yaml` (`clone_depth: 3`) is a full run, so
k=3 is also tested on clones that carry the whole 3-hop neighbourhood. Bootstrap pairs `rgcn_k3 - rgcn_k0`
and `rgcn_k2 - rgcn_k3` are appended, so existing rows do not change.

**Why.** RQ1 asks when connections stop helping, so it should cover k=0..3. A depth-1 or depth-2
clone has a truncated neighbourhood at k=3, so those k=3 numbers are a lower bound (ADR 0009).

**Notes.**
- Same seeds, so depth 3 picks the same anchors; other methods differ from depth 1 only because the clones differ. Depth-3 clones are easier for graph methods.
- The k=3 R-GCN is RQ1 only. The RQ2 k values are in 0021 (this entry first said RQ2 stays at k=0 and 2; superseded in part by 0021).
- Run manifests record the library commit, because a library name-table change once shifted k=1/k=2 results (`RQ1.md`, "Threats to validity").

<a id="0014"></a>
## 0014. `criteria_family_variants`: the old criteria method with name variants (2026-12-18)

**Decision.**
- The library gets `cles_nom` and `meme_nom_variante` (moved from RQ2 code): a shared surname key AND one side's given-name keys contained in the other's; empty given names never match. "Marie Louise" ~ "Louise" ~ "Mary Louise", not "Marie Anne". This rule is now the `SOUS_ENSEMBLE` level of 0015. Only agreement is counted; different parents are not proof of a different person.
- `comparer`, `comparer_mariage`, `comparer_ascendants`, `comparer_descendants` take `variantes: bool = False`; the default is byte-for-byte the old behaviour.
- New method `criteria_family_variants`: `criteria_family` with `variantes=True` for relatives, and the pool bonus when the candidate's name is a variant of the query's. It counts identical, variant and subset levels, never phonetic or partial. Same criteria, score formula and candidate list. Bootstrap pair `criteria_family_variants - criteria_family`.
- `criteria_family` and `criteria_own` are unchanged.

**Why.** The old method compares relatives' names as exact strings (its own TODO says so), but trees
spell the same relative differently ("J. Ernest Arseneau" / "Ernest Arseneau").

**Notes.** Only the name test changes, which isolates what better name matching is worth inside the
old design. Variant matching can add false agreements (common given names, short surnames); not tuned.

<a id="0015"></a>
## 0015. Graded name comparison everywhere except the old method (2026-12-18)

**Decision.** The library gets a graded comparison `NiveauNom` (`commun/variantes.py`) that always
keeps the original spelling. Levels, strongest first:

| Level | Meaning |
| --- | --- |
| `IDENTIQUE` | same spelling after normalisation; always a match |
| `VARIANTE` | both names in one variant group or one spelling key (Elise ~ Élisabeth); reordered given names count |
| `VARIANTE_AMBIGUE` | matched only through a nickname listed in several groups (Harry) |
| `SOUS_ENSEMBLE` | one side dropped given names or an initial (Marie Louise ~ Louise) |
| `PHONETIQUE` | same phonetic code; the function is passed in by the project (FONEM, ADR 0010) |
| `PARTIEL` | some given names shared, each side has one the other lacks |
| `AUCUN` | none |

Given names and surnames are compared separately; dit names count as alternative names. **No
chaining of groups, ever**: a nickname shared by two base names is listed in both groups, and groups
are never merged (a test enforces it). A name is never replaced by a single canonical form.

Where it is used: the RQ1 candidate list (`benchmark.variant_candidates`); `criteria_family_variants`
(0014); the `_variants` rows of TF-IDF and the sentence model (best score over up to 4 profiles per
person); the R-GCN (three name channels: original, variant, FONEM; old checkpoints are incompatible);
RQ2 sources 4 and 5, the `name_relation` tag and `rq2-retag`; one computed `[name_comparison]` fact in
the RQ2 prompt (own names only, identical for every k); the name-search study; a variant-aware
same-tree homonym check in the library.

Exact on purpose: `criteria_own` and `criteria_family` (the old method), RQ2 source 2's "names differ"
filter (it collects differently written names), the RQ2 faithfulness check, and the RQ1 perturbation
tiers (they generate noise).

**Why.** The single-key functions lose the original spelling (Elise and Isabelle both become
`elisabeth`), and the variant table had gaps (Harry only in Henri; Geddry/Guidry; Amiro/Amirault;
FONEM finds Vignault/Vigneau). Gaps are filled from checks and labelling notes (`variant: x = y`), user-approved.

**Notes.**
- Earlier results are "before the redesign", kept in `results/*_before_*`. The rerun covers all methods, k=0..3 and depths 1-3.
- Variant matching can add false agreements; not tuned. Tier-1 noise and the variant-aware methods use the same table, so some circularity remains.

<a id="0016"></a>
## 0016. No-blocking retrieval and the name-removed tier (2026-12-18)

**Decision.**
- A second RQ1 setting for the embedding methods only (`tfidf*`, `sentence_transformer*`, `rgcn_k*`): each query is ranked against the whole population (real trees; clone trees excluded; never itself). The main table stays blocked.
- Exact search, no new dependency: chunked matrix products (dense on GPU when available, sparse TF-IDF with scipy, variant rows by best profile pair per person). The rank is counting higher scores plus seeded-hash tie-breaks (`evaluation/exact_search.py`), the same rule as the blocked setting.
- Tier `t6_name_removed`: the clone's given names, surname, other names and name-derived fields are blanked (also in its relatives' view of it); dates, places, sex and family stay. Under blocking every method scores zero on it, so the main table leaves it out (`rq1.unblocked.only_tiers`). k=0 against k=1..3 on this tier is the purest test of what the family alone recovers.
- Outputs go to `results/<name>/rq1_unblocked/`. Each query carries both ranks (whole population and blocked), so the settings compare on the same queries.

**Why.** A duplicate with a badly damaged or missing name never enters a blocked list and caps every method. The criteria methods compare rule by rule and need a list; embeddings do not.

**Rejected.** FAISS: exact search over ~140k vectors is cheap, approximate search adds an error source, and the target's rank must be exact.

**Notes.** Text methods are refit on the whole population here, so their blocked columns can differ slightly from the main table. R-GCN embeddings of real people are cached per k (`RQ1.md`, "Design", embedding cache). Real nameless records are not run (open, optional).

<a id="0017"></a>
## 0017. Combined-damage tiers and checkpoint reuse (2026-12-17)

**Decision.**
- Three combined tiers `m1_mild`, `m2_moderate`, `m3_severe`: single damages applied together to the anchor and each surviving relative (one parental line only, relatives dropped, name altered, dates removed or shifted, parents' names blanked), with a per-step chance rising from m1 to m3 (`benchmark/mix.py`, `MIX_LEVELS`; table in `RQ1.md`). The levels are a sensitivity ladder, not measured rates; a mix at rates measured on the labelled RQ2 matches stays planned.
- One definition per damage: all record changes live in `benchmark/operations.py`; `mix.py` chooses which to call; `tiers.py` is the name registry.
- The tiers are added to the three real configs and run on the existing R-GCN checkpoints (`scripts/run_rq1_reuse.sh`: `benchmark`, `evaluate`, `rq1-unblocked`; no retraining), depth 1 first.

**Why.** The first rerun showed a saturated benchmark: single mild damage to the anchor with intact relatives cannot show when the family fails. Real duplicates differ in several ways at once.

**Notes.**
- Reuse is valid only while the training inputs are unchanged: features, train and text-embedding blocks, library commit, excluded anchors. Training leaves out every tier's anchors; the 600 anchors of the new tiers were already among the excluded ones (checked against `benchmark.json`). If a new tier draws anchors that were not excluded, retrain.
- The seeded benchmark rebuild reproduces the seven older tiers exactly.
- The m tiers are scored with and without blocking. An anchor name or relative that cannot be damaged (no dit, no dates) is skipped, so stated chances are upper bounds (`RQ1.md`).

<a id="0018"></a>
## 0018. RQ2: the unsure extra, group reporting, replay and resume (2026-12-18)

**Decision.**
- **Unsure pairs are an exploratory extra.** Run only when `rq2.include_unsure` is true (all three RQ2 configs); own tables (`summary_unsure.csv`, `unsure_by_k.csv`); no ground truth, never scored.
- **Results by pre-agreed groups:** headline (sources 1, 2, 5), family-informed (3, 4, 6), all decided pairs; k=2 minus k=0 as a paired bootstrap over pairs (complete cases, pairs resampled). Per-source, name-relation and "family decided it" tables are exploratory. A prompt that fills the context window gets status `overflow`, is left out of metrics and counted in `n_overflow`.
- **Notebook replies are replayed through normal scoring.** Prompts are exported (`scripts/rq2_export_prompts.py`), run by `remote/run_ollama.py`, and the `replay` backend looks each reply up by prompt hash, so parsing, faithfulness and metrics are the same code as any backend. Each notebook run is its own result directory.
- **`rq2.resume`** reuses replies by prompt hash (errors and overflow are retried); replies are flushed after every call.
- **Broken replies are retried with secondary seeds** (decided before any local-model precision or
  recall was computed): up to twice, seeds 1 and 2 (base 0), looking only at whether the reply is
  usable; overflow is never retried. A reply still invalid is scored as `invalid`: a missed match
  for recall, not a false match. Details: `RQ2.md`, "Metrics".
- **Silent truncation counts as overflow.** Ollama may cut a prompt longer than `num_ctx` to about
  half the window and answer without the instructions, so a prompt is an overflow when the tokens
  read fill the window or are below 0.2 per character (measurements and rule: `RQ2.md`, "Conditions
  and models"). Llama 3.1 supports long contexts, so its cut prompts were rerun at `num_ctx` 16384
  and merged; Jellyfish-8B (8k native) keeps them as overflow.

**Notes.**
- Real names leave the machine for the hosted model and the notebook route (0023).
- A local and a notebook run of the same model are a cross-check, not an exact replication (builds, precision, hardware).
- The bootstrap treats pairs as independent, which they are not quite (a match implies matches among relatives), so intervals are somewhat optimistic.

<a id="0019"></a>
## 0019. RQ2 batch 2: 200 more family-blind pairs (2026-12-18)

**Decision.** Fixed and committed before any batch-2 pair was labelled: 200 more pairs from three
family-blind sources, different trees only (A shared citation, B same name and birth year, C same
exact marriage date, sex and birth year), none already in batch 1, labelled blind like batch 1.
Sources, quotas, rules, exclusions and pool sizes are in `RQ2.md`, "Analysis plan"; config
`configs/rq2_batch2.yaml`. Sources 2 and 5 are not reused. The analysis is pre-stated: the same
metrics, paired bootstrap and retry rule as batch 1 (0018), reported for batch 2 alone (`batch2`)
and the pooled main group (`pooled_main`), with the batch-1 `headline` result always shown. The
hosted model runs first. Batch-2 identifiers and labels go in `pairs/` (no names).

**Why.** Batch 1 (190 pairs, labelled and run on the hosted model) leaves the main group (sources 1, 2 and 5) with 83 decided pairs, of which only 23 are matches, and its hard negatives all come from source 1. The k=2 minus k=0 interval on recall is therefore wide (0.000 to 0.208). The decision followed the first hosted results, hence the fixing and the three-way reporting.

**Notes.**
- The pooled result is not independent of the decision to collect it; showing batch 1, batch 2 and pooled is the guard.
- B and C bring hard negatives source 1 lacks (namesakes born the same year; people married the same day). The pooled mix differs from batch 1: a different purposive sample, not a larger copy.
- A shared marriage date, citation or name suggests but does not prove the same person (`DATASET_NOTES.md`).

<a id="0020"></a>
## 0020. No hyperparameter tuning (2026-12-18)

**Decision.** Every method runs with its default settings; nothing is tuned on any split.

**Why / note.** Milestone 2 promised tuning only on a validation split of anchors disjoint from the
test anchors; that promise is moot and the report says so (`RQ1.md`, "Design", no tuning; `PROGRESS.md`).

<a id="0021"></a>
## 0021. RQ2 k values by model (2026-12-18)

**Decision.** Local and notebook models run k=0, 1, 2. The hosted model runs k=0, 1, 2, 3.

**Why.** Milestone 2 promised k=0 versus k=2. k=1 was added to get a k=0/1/2 curve like RQ1's. k=3 is
hosted-only because its prompts outgrow an 8k context (`RQ2.md` gives the measured prompt lengths).
Supersedes in part 0013, which kept RQ2 at k=0 and 2. The k=3 R-GCN is still RQ1 only.

<a id="0022"></a>
## 0022. RQ2 headline sources (2026-12-18)

**Decision.** The headline k=2 versus k=0 comparison uses the family-blind sources 1, 2 and 5. Sources 3, 4
and 6, which use family information on purpose, are reported separately.

**Why.** A family-aware ranker proposes pairs whose families already agree, which favours k=2. The
family-blind sources keep the comparison fair (`RQ2.md`, "Analysis plan"). Batch 2 follows the same logic (0019).

<a id="0023"></a>
## 0023. The hosted model is sent real names (2026-12-18)

**Decision.** The hosted RQ2 runs (OpenRouter) send the model real names and other facts from the
database, as do the notebook runs. No pseudonymisation is applied.

**Note.** Stated as a threat to validity in `RQ2.md` ("Threats to validity"; hosted-provider privacy checklist under "Running a model on a remote GPU notebook"). The API key goes in `.env` and is never committed.

## Index

| # | Title | Status |
| --- | --- | --- |
| 0001 | Fix `Personne` gaps in the library itself | Current |
| 0002 | PyTorch 2.14 from the CUDA 12.6 index | Current |
| 0003 | PyG `RGCNConv` with per-centre k-hop ego subgraphs | Current |
| 0004 | Self-supervised contrastive training | Current |
| 0005 | Two attribute-only text-embedding baselines | Current |
| 0006 | One relaxed-name candidate list; seeded tie-breaking | Superseded in part by 0015 |
| 0007 | "Attribute-only" (k=0) means the person's own facts | Current |
| 0008 | RQ2 evidence by fact ID; OpenAI-compatible backend | Current |
| 0009 | Clone depth: immediate family and 2 hops | Current (depth 3 added by 0013) |
| 0010 | Phonetic name baselines | Current |
| 0011 | The old method twice: `criteria_own` and `criteria_family` | Current |
| 0012 | `tfidf_family` | Current |
| 0013 | R-GCN k=3 and depth-3 clones | Superseded in part by 0021 |
| 0014 | `criteria_family_variants` | Current |
| 0015 | Graded name comparison | Current |
| 0016 | No-blocking retrieval and the name-removed tier | Current |
| 0017 | Combined-damage tiers and checkpoint reuse | Current |
| 0018 | RQ2: unsure extra, groups, replay, resume | Current |
| 0019 | RQ2 batch 2 | Current |
| 0020 | No hyperparameter tuning | Current |
| 0021 | RQ2 k values by model | Current |
| 0022 | RQ2 headline sources | Current |
| 0023 | The hosted model is sent real names | Current |
