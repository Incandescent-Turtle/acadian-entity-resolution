"""RQ1 without name blocking (ADR 0016): the embedding methods search the whole population.

Every query (a clone) is scored against every person of the real trees (clone trees excluded;
the query never competes with itself), exact top-K by chunked matrix products (on the GPU when
there is one). The rank of the true original is exact. Alongside it the blocked rank (the
main table's setting: the same ranker over the shared candidate list) is kept, so the two settings
compare on the same queries. Outputs go to `results/<name>/rq1_unblocked/`, apart from the main table:
  summary.csv, per_query.csv, ci.csv, paired.csv, report.md, config.yaml, manifest.json
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from genealogie_acadienne.commun.voisinage import Cle

from ..benchmark import Benchmark, load_benchmark
from ..config import Config, is_embedding_method, seed_everything
from ..evaluation import bootstrap_tables, rank_in_row, rank_of_target, summarise_unblocked
from ..evaluation.report import markdown_table, write_manifest
from ..data import load_population
from ..model.train import TrainedEncoder
from ..graph import build_graph
from .rq1 import make_ranker


def unblocked_dir(cfg: Config) -> Path:
    return cfg.run_dir / "rq1_unblocked"


def unblocked_methods(cfg: Config) -> list[str]:
    chosen = cfg.rq1.unblocked.methods or [m for m in cfg.rq1.methods if is_embedding_method(m)]
    return [m for m in chosen if is_embedding_method(m)]


def population_keys(bench: Benchmark) -> list[Cle]:
    """Everyone a query may match: the real trees (clone trees excluded), in a fixed order."""
    clones = set(bench.clone_trees)
    return sorted((p.tree_id, p.person_id) for p in bench.people if p.tree_id not in clones)


def rank_queries(ranker, bench: Benchmark, pop: list[Cle], seed: int, chunk_size: int) -> list[dict]:
    """Per query: the whole-population rank and the blocked rank under `ranker`."""
    pos = {k: i for i, k in enumerate(pop)}
    prepared = ranker.prepare(pop)
    rows = []
    queries = bench.queries
    for start in range(0, len(queries), chunk_size):
        chunk = queries[start:start + chunk_size]
        scores = ranker.score_all([q.query for q in chunk], prepared)
        for q, row in zip(chunk, scores):
            excluded = np.zeros(len(pop), dtype=bool)
            if q.query in pos:
                excluded[pos[q.query]] = True
            rank_blocked = (rank_of_target(ranker.score(q.query, q.candidates), q.candidates,
                                           q.target, q.query, seed) if q.candidates else None)
            rows.append({"method": ranker.name, "tier": q.tier,
                         "query_tree": q.query[0], "query_id": q.query[1],
                         "target_tree": q.target[0], "target_id": q.target[1],
                         "n_population": len(pop) - int(excluded.sum()),
                         "rank": rank_in_row(row, pop, pos[q.target], q.query, seed, excluded),
                         "rank_blocked": rank_blocked,
                         "blocking_missed": not q.target_in_candidates,
                         "perturbation": q.perturbation})
    return rows


def stage_unblocked(cfg: Config, bench: Benchmark | None = None,
                    encoders: dict[int, TrainedEncoder] | None = None, log=print) -> pd.DataFrame:
    seed_everything(cfg.seed)
    bench = bench or load_benchmark(cfg.benchmark.out_dir)
    methods = unblocked_methods(cfg)
    if not methods:
        raise ValueError("no embedding method to run without blocking (rq1.methods / rq1.unblocked.methods)")
    pop = population_keys(bench)
    needed = sorted(set(pop) | {q.query for q in bench.queries})
    log(f"no blocking: {len(bench.queries)} queries against {len(pop)} people, methods {methods}")
    graph = build_graph(bench.people, cfg.features) if any(m.startswith("rgcn") for m in methods) else None
    rows = []
    for method in methods:
        ranker = make_ranker(method, cfg, bench.people, needed, encoders, graph)
        rows += rank_queries(ranker, bench, pop, cfg.seed, cfg.rq1.unblocked.chunk_size)
        log(f"  done: {method}")
    per_query = pd.DataFrame(rows)
    per_query["rank_blocked"] = per_query["rank_blocked"].astype("Float64")
    summary = summarise_unblocked(per_query, cfg.rq1.recall_ks)
    out = unblocked_dir(cfg)
    write_manifest(cfg, out, stage="rq1-unblocked", n_queries=len(bench.queries), n_population=len(pop))
    ci = None
    if cfg.rq1.bootstrap_resamples > 0:
        ci = bootstrap_tables(per_query.drop(columns=["rank_blocked"]), cfg.rq1.recall_ks,
                              cfg.rq1.bootstrap_resamples, cfg.seed, comparisons=UNBLOCKED_COMPARISONS)
        ci[0].to_csv(out / "ci.csv", index=False)
        ci[1].to_csv(out / "paired.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    per_query.to_csv(out / "per_query.csv", index=False)
    parts = [f"# RQ1 without name blocking — {cfg.name}", "",
             f"Each query is ranked against {len(pop)} people. `blocked_*` columns: the same method over "
             "the shared candidate list (the main table's setting).", ""]
    for tier, g in summary.groupby("tier", sort=False):
        parts += [f"## {tier}", "", markdown_table(g.drop(columns=["tier"])), ""]
    if ci is not None and len(ci[1]):
        p = ci[1]
        p = p.assign(**{"mrr_diff [95% CI]": [f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]" for e, lo, hi in
                                              zip(p["mrr_diff"], p["lo"], p["hi"])]})
        parts += ["## Paired MRR differences (a - b)", "",
                  markdown_table(p[["a", "b", "tier", "mrr_diff [95% CI]", "excludes_zero"]]), ""]
    (out / "report.md").write_text("\n".join(parts), encoding="utf-8")
    log(f"report written to {out / 'report.md'}")
    return summary


# k=1..3 against k=0 isolates what the family adds (the name-removed tier above all)
UNBLOCKED_COMPARISONS = [("rgcn_k1", "rgcn_k0"), ("rgcn_k2", "rgcn_k0"), ("rgcn_k3", "rgcn_k0"),
                         ("rgcn_k2", "rgcn_k1"), ("tfidf_family", "tfidf"),
                         ("tfidf_family_variants", "tfidf_variants"), ("rgcn_k2", "tfidf_family")]


def nameless_queries(people: list, min_relatives: int = 1) -> list:
    """Real records with no surname or no given names (placeholders already cleaned by the loader),
    that have at least `min_relatives` relatives to work with."""
    return [p for p in people
            if (not (p.nom_famille or "").strip() or not (p.prenoms or "").strip())
            and len(p.parents) + len(p.enfants) + len(p.conjoints) >= min_relatives]


def stage_nameless(cfg: Config, people: list | None = None,
                   encoders: dict[int, TrainedEncoder] | None = None, log=print) -> pd.DataFrame:
    """Candidate matches for real records missing a surname or given names: each is searched
    against the whole population by every embedding method, top `nameless_top_k` kept.
    No ground truth: the output is a list to review by hand, not a result."""
    seed_everything(cfg.seed)
    people = people if people is not None else load_population(cfg)
    uc = cfg.rq1.unblocked
    queries = nameless_queries(people, uc.nameless_min_relatives)
    methods = unblocked_methods(cfg)
    pop = sorted((p.tree_id, p.person_id) for p in people)
    by_key = {(p.tree_id, p.person_id): p for p in people}
    qkeys = [(p.tree_id, p.person_id) for p in queries]
    log(f"{len(qkeys)} records missing a surname or given names, searched against {len(pop)} people")
    graph = build_graph(people, cfg.features) if any(m.startswith("rgcn") for m in methods) else None
    rows = []
    for method in methods:
        ranker = make_ranker(method, cfg, people, pop, encoders, graph)
        prepared = ranker.prepare(pop)
        self_pos = {k: i for i, k in enumerate(pop)}
        for start in range(0, len(qkeys), uc.chunk_size):
            chunk = qkeys[start:start + uc.chunk_size]
            scores = ranker.score_all(chunk, prepared).astype(np.float64)
            for q, row in zip(chunk, scores):
                row[self_pos[q]] = -np.inf
                top = np.argpartition(-row, min(uc.nameless_top_k, len(row) - 1))[:uc.nameless_top_k]
                for rank, i in enumerate(sorted(top, key=lambda i: (-row[i], pop[i])), start=1):
                    rows.append({"method": ranker.name, "query_tree": q[0], "query_id": q[1],
                                 "query_name": by_key[q].nom_complet, "rank": rank,
                                 "candidate_tree": pop[i][0], "candidate_id": pop[i][1],
                                 "candidate_name": by_key[pop[i]].nom_complet, "score": float(row[i])})
        log(f"  done: {method}")
    out = pd.DataFrame(rows)
    d = unblocked_dir(cfg)
    write_manifest(cfg, d, stage="rq1-nameless", n_queries=len(qkeys), n_population=len(pop))
    out.to_csv(d / "nameless_candidates.csv", index=False)     # real names: results/ is gitignored
    log(f"candidates written to {d / 'nameless_candidates.csv'}")
    return out
