# Decision log

Short architecture decision records. Each one gives the context, the decision and its
consequences. Status is *accepted* unless marked otherwise.

| # | Decision |
| --- | --- |
| [0001](0001-extend-the-library-model.md) | Fix `Personne` gaps in `genealogie_acadienne` itself; no competing model |
| [0002](0002-pytorch-cu126-for-pascal.md) | Pin PyTorch 2.14 from the CUDA 12.6 index for the GTX 1070 |
| [0003](0003-pyg-rgcn-with-ego-subgraphs.md) | PyG `RGCNConv`, with per-centre k-hop ego subgraphs as mini-batches |
| [0004](0004-contrastive-training.md) | Self-supervised contrastive training (InfoNCE on augmented views) |
| [0005](0005-text-embedding-baselines.md) | Two attribute-only text baselines: TF-IDF and a sentence-transformer |
| [0006](0006-shared-candidates-and-ties.md) | One relaxed-name candidate list for all methods; seeded tie-breaking |
| [0007](0007-attribute-only-means-own-facts.md) | "Attribute-only" (k=0) means the person's own facts, no relative's name |
| [0008](0008-rq2-fact-ids-and-backends.md) | RQ2: fact IDs for evidence, faithfulness by ID + value, OpenAI-compatible backend |
| [0009](0009-clone-immediate-family.md) | Clone depth: run immediate family (main) and 2 hops (sensitivity) side by side |
| [0010](0010-phonetic-name-baselines.md) | Phonetic name baselines (Soundex, Daitch-Mokotoff, FONEM, Double Metaphone) via `abydos` |
| [0011](0011-criteria-own-and-family.md) | The old criteria method twice: `criteria_own` (k=0) and `criteria_family` |
| [0012](0012-tfidf-family.md) | `tfidf_family` (TF-IDF with relatives' names) and RQ2 source 6 `tfidf_family_only` |
| [0013](0013-k3-and-depth3-clones.md) | R-GCN k=3 (RQ1 covers k=0..3) and a depth-3 clone run |
| [0014](0014-criteria-family-variants.md) | `criteria_family_variants`: the old method with graded name comparison for relatives and the pool |
| [0015](0015-graded-name-comparison.md) | Graded name comparison (`NiveauNom`) everywhere except the old method |
| [0016](0016-no-blocking-and-name-removed.md) | No-blocking retrieval for the embedding methods (exact, whole population) and the name-removed tier |
| [0017](0017-combined-damage-tiers-and-checkpoint-reuse.md) | Combined-damage tiers m1-m3 (anchor and relatives together) and re-evaluation on existing checkpoints |
| [0018](0018-rq2-unsure-run-replay-and-groups.md) | RQ2: unsure pairs run as an unscored extra, results by pre-agreed groups with a paired bootstrap, notebook replies replayed, resume by prompt hash |
| [0019](0019-rq2-batch-2.md) | RQ2 batch 2: 200 more family-blind pairs (sources A, B, C), fixed before labelling; batch 2 alone and pooled with batch 1 |
