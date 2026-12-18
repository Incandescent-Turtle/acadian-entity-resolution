"""Build, save and load the labelled RQ1 benchmark.

One seeded, ordered pool of eligible anchors is drawn once: its first `n_anchors`
entries are the plain seeded selection (sorted), the rest follow in seeded random order.
For each tier t, the pool is walked in order and the first `n_anchors` anchors whose
perturbation can actually change them are cloned into tree `clone_tree_base + t`
(a tier function returning None means "not applicable": that clone is discarded and
the anchor skipped for that tier only). Tiers that always apply (e.g. t0) thus
share anchors; a tier that skips some takes later pool anchors instead. Each anchor's
perturbation RNG and clone id prefix are keyed by its position in the pool, so they do
not depend on how many anchors were skipped. A query is recorded:
(clone key -> original key, relaxed-name candidate list). All methods rank the
same candidate list. Candidates never include clone trees.

The benchmark is stored as a snapshot (`genealogie_acadienne.donnees.instantane`)
of population + clones, plus
`queries.jsonl` and the config used.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from genealogie_acadienne import Personne
from genealogie_acadienne.commun.candidats import IndexCandidats
from genealogie_acadienne.commun.clonage import choisir_bien_documentees, cloner_famille
from genealogie_acadienne.commun.voisinage import Cle, construire_adjacence, indexer
from genealogie_acadienne.donnees.instantane import ecrire_instantane, lire_instantane

from ..config import Config
from ..baselines.phonetic import fonem_code
from .tiers import TIERS


@dataclass
class Query:
    tier: str
    query: Cle
    target: Cle
    candidates: list[Cle]
    perturbation: str

    @property
    def target_in_candidates(self) -> bool:
        return self.target in self.candidates


@dataclass
class Benchmark:
    people: list[Personne]          # population + all clones
    queries: list[Query]
    anchors: list[Cle]              # the pool prefix (first n_anchors): t0's anchors
    clone_trees: list[int]
    tier_anchors: dict[str, list[Cle]] = field(default_factory=dict)
    tier_skipped: dict[str, int] = field(default_factory=dict)   # pool anchors skipped per tier


def build_benchmark(population: list[Personne], cfg: Config, log=print) -> Benchmark:
    bc = cfg.benchmark
    rng = random.Random(cfg.seed)
    index = indexer(population)
    adjacency = construire_adjacence(index)
    sel = (index, bc.min_fields, bc.min_family)
    head = choisir_bien_documentees(sel[0], bc.n_anchors, rng, sel[1], sel[2])
    extra_n = max(0, int(bc.n_anchors * (bc.pool_factor - 1)))
    rest = choisir_bien_documentees(sel[0], extra_n, rng, sel[1], sel[2], exclure=set(head))
    rng.shuffle(rest)
    pool = head + rest
    anchors = head
    log(f"{len(anchors)} anchors selected from {len(index)} people (pool of {len(pool)})")

    clones: list[Personne] = []
    pending: list[tuple[str, Cle, Cle, str]] = []
    clone_trees = []
    tier_anchors: dict[str, list[Cle]] = {}
    tier_skipped: dict[str, int] = {}
    for t, tier in enumerate(bc.tiers):
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r} (choose from {sorted(TIERS)})")
        tree_id = bc.clone_tree_base + t
        clone_trees.append(tree_id)
        used: list[Cle] = []
        skipped = 0
        for n, anchor in enumerate(pool):
            if len(used) >= bc.n_anchors:
                break
            family, clone_key = cloner_famille(anchor, index, tree_id, prefixe=f"C{n}_",
                                               profondeur=bc.clone_depth, adjacence=adjacency)
            family = {k_new: p for p in family.values() for k_new in [(p.tree_id, p.person_id)]}
            tier_rng = random.Random(f"{cfg.seed}:{tier}:{n}")
            what = TIERS[tier](family, clone_key, tier_rng, bc)
            if what is None:
                skipped += 1
                continue
            clones.extend(family.values())
            pending.append((tier, clone_key, anchor, what))
            used.append(anchor)
        tier_anchors[tier], tier_skipped[tier] = used, skipped
        log(f"{tier}: {len(used)} anchors, {skipped} pool anchors skipped (not perturbable)")
        if len(used) < bc.n_anchors:
            log(f"WARNING {tier}: only {len(used)} of {bc.n_anchors} anchors reached "
                f"(pool of {len(pool)} exhausted)")

    # the one candidate list shared by every method (ADR 0006); variant-aware when configured:
    # people are indexed under their original spelling, variant groups and FONEM code
    candidates_index = IndexCandidats(population, variantes=bc.variant_candidates,
                                      phonetique=fonem_code if bc.variant_candidates else None)
    by_key = indexer(clones)
    queries = [
        Query(tier, q, target,
              candidates_index.candidats(by_key[q], arbres_exclus=clone_trees), what)
        for tier, q, target, what in pending
    ]
    covered = sum(q.target_in_candidates for q in queries)
    log(f"{len(queries)} queries; target in candidate list for {covered}/{len(queries)}")
    return Benchmark(population + clones, queries, anchors, clone_trees, tier_anchors, tier_skipped)


def save_benchmark(bench: Benchmark, out_dir: str | Path, cfg: Config) -> Path:
    out = Path(out_dir)
    ecrire_instantane(bench.people, out / "people", source=f"benchmark ({cfg.data.source})",
                      graine=cfg.seed, arbres_clones=bench.clone_trees)
    with open(out / "queries.jsonl", "w", encoding="utf-8") as f:
        for q in bench.queries:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
    meta = {"anchors": bench.anchors, "tier_anchors": bench.tier_anchors,
            "tier_skipped": bench.tier_skipped, "clone_trees": bench.clone_trees,
            "benchmark": asdict(cfg.benchmark), "seed": cfg.seed, "data_source": cfg.data.source}
    (out / "benchmark.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _key(x) -> Cle:
    return int(x[0]), str(x[1])


def load_benchmark(out_dir: str | Path) -> Benchmark:
    out = Path(out_dir)
    meta = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
    queries = []
    for line in (out / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        queries.append(Query(d["tier"], _key(d["query"]), _key(d["target"]),
                             [_key(c) for c in d["candidates"]], d["perturbation"]))
    return Benchmark(lire_instantane(out / "people"), queries,
                     [_key(a) for a in meta["anchors"]], meta["clone_trees"],
                     {t: [_key(a) for a in xs] for t, xs in meta.get("tier_anchors", {}).items()},
                     meta.get("tier_skipped", {}))
