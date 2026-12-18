"""No-blocking retrieval (ADR 0016) and the name-removed tier, on synthetic data."""

import random
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from genealogie_acadienne.commun.clonage import choisir_bien_documentees, cloner_famille
from genealogie_acadienne.commun.voisinage import construire_adjacence, indexer

from acadian_er.baselines import EmbeddingRanker, TfidfEncoder, VariantEmbeddingRanker
from acadian_er.benchmark import TIERS
from acadian_er.config import load_config
from acadian_er.evaluation import rank_in_row, rank_of_target, summarise_unblocked
from acadian_er.experiments.rq1 import run_rq1
from acadian_er.experiments.rq1_unblocked import population_keys, rank_queries, unblocked_methods


class HashEncoder:
    """Dense, deterministic stand-in for a sentence model (no download)."""
    name = "fake_dense"

    def encode(self, texts):
        out = np.stack([np.random.default_rng(zlib.crc32(t.encode())).normal(size=16) for t in texts])
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_name_removed_tier_blanks_only_the_name(population, tiny_cfg):
    index = indexer(population)
    anchors = choisir_bien_documentees(index, 5, random.Random(0), 3, 3)
    for anchor in anchors:
        fam, key = cloner_famille(anchor, index, 900, "C0_", 1, construire_adjacence(index))
        family = {(p.tree_id, p.person_id): p for p in fam.values()}
        original = index[anchor]
        what = TIERS["t6_name_removed"](family, key, random.Random(1), tiny_cfg.benchmark)
        assert what == "own name removed"
        p = family[key]
        assert (p.nom_complet, p.nom_norm, p.prenoms, p.nom_famille) == ("", "", "", "")
        assert p.noms_alternatifs == [] and p.prenoms_ascendants == ()
        assert p.faits == original.faits and p.lieux == original.lieux and p.sexe == original.sexe
        assert len(p.parents) == len(original.parents) and len(p.enfants) == len(original.enfants)
        for q in family.values():                        # relatives no longer carry the name either
            for x in q.parents + q.enfants + q.conjoints:
                if x["person_id"] == key[1]:
                    assert not x["nom"]
        relatives = [q for k, q in family.items() if k != key and q.nom_complet]
        assert relatives                                  # the family keeps its names


def test_tier_not_applicable_without_name(population, tiny_cfg):
    index = indexer(population)
    anchor = choisir_bien_documentees(index, 1, random.Random(0), 3, 3)[0]
    fam, key = cloner_famille(anchor, index, 900, "C0_", 1, construire_adjacence(index))
    family = {(p.tree_id, p.person_id): p for p in fam.values()}
    TIERS["t6_name_removed"](family, key, random.Random(1), tiny_cfg.benchmark)
    assert TIERS["t6_name_removed"](family, key, random.Random(1), tiny_cfg.benchmark) is None


def test_rank_in_row_matches_the_blocked_rank_with_ties():
    keys = [(1, str(i)) for i in range(40)]
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 4, size=40).astype(float)          # many ties
    query = (9, "q")
    for target in (0, 7, 39):
        excluded = np.zeros(40, dtype=bool)
        excluded[5] = True
        keep = [i for i in range(40) if i != 5]
        expected = rank_of_target(scores[keep], [keys[i] for i in keep], keys[target], query, seed=3)
        assert rank_in_row(scores, keys, target, query, 3, excluded) == expected
    assert rank_in_row(np.array([0.1, 0.9, 0.5]), keys[:3], 2, query) == 2


@pytest.mark.parametrize("make", [
    lambda people, keys: EmbeddingRanker(TfidfEncoder(), people, keys),
    lambda people, keys: VariantEmbeddingRanker(TfidfEncoder(), people, keys),
    lambda people, keys: EmbeddingRanker(HashEncoder(), people, keys, name="dense"),
    lambda people, keys: VariantEmbeddingRanker(HashEncoder(), people, keys, name="dense_variants"),
])
def test_score_all_agrees_with_score(population, make):
    index = indexer(population)
    keys = sorted(index)[:60]
    ranker = make(index, keys)
    queries, targets = keys[:5], keys[5:50]
    got = ranker.score_all(queries, ranker.prepare(targets))
    assert got.shape == (5, len(targets))
    for i, q in enumerate(queries):
        np.testing.assert_allclose(got[i], ranker.score(q, targets), atol=1e-5)


@pytest.fixture
def unblocked_cfg(tmp_path):
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "tiny_test.yaml", overrides={
        "results_dir": str(tmp_path / "results"),
        "benchmark": {"out_dir": str(tmp_path / "bench"),
                      "tiers": ["t0_clean", "t1_name", "t6_name_removed"]},
        "train": {"ks": [0, 1]},
        "rq1": {"methods": ["criteria_family", "tfidf", "tfidf_family_variants", "rgcn_k0", "rgcn_k1"],
                "bootstrap_resamples": 50,
                "unblocked": {"enabled": True}},
    })


def test_unblocked_end_to_end(unblocked_cfg):
    cfg = unblocked_cfg
    main = run_rq1(cfg, log=lambda *a: None)
    # the main table never shows the name-removed tier
    assert set(main["tier"]) == {"t0_clean", "t1_name", "all"}
    assert unblocked_methods(cfg) == ["tfidf", "tfidf_family_variants", "rgcn_k0", "rgcn_k1"]
    out = cfg.run_dir / "rq1_unblocked"
    for f in ("summary.csv", "per_query.csv", "report.md", "ci.csv", "paired.csv",
              "config.yaml", "manifest.json"):
        assert (out / f).exists()
    pq = pd.read_csv(out / "per_query.csv")
    summary = pd.read_csv(out / "summary.csv")
    assert set(pq["tier"]) == {"t0_clean", "t1_name", "t6_name_removed"}
    assert set(pq["method"]) == set(unblocked_methods(cfg))
    assert pq["rank"].between(1, pq["n_population"]).all()
    # no name: blocking finds nothing, the open search still ranks the original
    nameless = pq[pq["tier"] == "t6_name_removed"]
    assert nameless["blocking_missed"].all() and nameless["rank_blocked"].isna().all()
    assert summary.set_index(["method", "tier"]).loc[("tfidf", "t6_name_removed"),
                                                     "blocked_mrr"] == 0
    # searching a superset of the candidate list can only rank the target lower or equal
    both = pq.dropna(subset=["rank_blocked"])
    assert (both["rank"] >= both["rank_blocked"]).all()
    # an unperturbed clone is found by name from the whole population
    clean = summary.set_index(["method", "tier"]).loc[("tfidf", "t0_clean")]
    assert clean["recall@10"] >= 0.9


def test_search_never_returns_the_query_or_clones(unblocked_cfg):
    from acadian_er.benchmark import build_benchmark
    from acadian_er.data import load_population

    bench = build_benchmark(load_population(unblocked_cfg), unblocked_cfg, log=lambda *a: None)
    pop = population_keys(bench)
    assert not set(pop) & {q.query for q in bench.queries}
    assert not any(k[0] in bench.clone_trees for k in pop)
    index = indexer(bench.people)
    needed = sorted(set(pop) | {q.query for q in bench.queries})
    ranker = EmbeddingRanker(TfidfEncoder(), index, needed)
    rows = rank_queries(ranker, bench, pop, 0, 4)
    assert len(rows) == len(bench.queries) and all(r["n_population"] == len(pop) for r in rows)


def test_summarise_unblocked_counts_recovered_targets():
    rows = pd.DataFrame({"method": ["m"] * 3, "tier": ["t"] * 3, "rank": [1, 20, 3],
                         "rank_blocked": [1, None, None], "blocking_missed": [False, True, True]})
    s = summarise_unblocked(rows, [5, 10]).set_index("tier").loc["t"]
    assert s["n_blocking_missed"] == 2 and s["found_when_blocking_missed@5"] == 1
    assert s["found_when_blocking_missed@10"] == 1
    assert s["recall@5"] == pytest.approx(2 / 3) and s["blocked_recall@5"] == pytest.approx(1 / 3)


def test_nameless_candidates(unblocked_cfg, population):
    import copy

    from acadian_er.experiments.rq1_unblocked import nameless_queries, stage_nameless

    people = copy.deepcopy(population)
    rich = [p for p in people if len(p.parents) + len(p.enfants) + len(p.conjoints) >= 2][:3]
    for p in rich:
        p.nom_famille = ""
    assert {(q.tree_id, q.person_id) for q in nameless_queries(people)} >= {
        (p.tree_id, p.person_id) for p in rich}
    cfg = unblocked_cfg
    cfg.rq1.methods = ["tfidf"]
    cfg.rq1.unblocked.nameless_top_k = 5
    cfg.rq1.unblocked.nameless_min_relatives = 2
    out = stage_nameless(cfg, people=people, log=lambda *a: None)
    assert set(out["method"]) == {"tfidf"} and out.groupby(["query_tree", "query_id"]).size().eq(5).all()
    assert not (out["query_id"].eq(out["candidate_id"]) & out["query_tree"].eq(out["candidate_tree"])).any()
    assert out.groupby(["query_tree", "query_id"])["score"].apply(lambda s: s.is_monotonic_decreasing).all()
    assert (cfg.run_dir / "rq1_unblocked" / "nameless_candidates.csv").exists()


def test_real_embeddings_do_not_depend_on_clones_and_are_cached(unblocked_cfg, monkeypatch):
    from acadian_er.benchmark import load_benchmark
    from acadian_er.graph import build_graph
    from acadian_er.model import embedding_cache as ec
    from acadian_er.model.train import embed, load_encoder

    cfg = unblocked_cfg
    run_rq1(cfg, log=lambda *a: None)
    bench = load_benchmark(cfg.benchmark.out_dir)
    enc = load_encoder(cfg.run_dir / "rq1" / "checkpoints" / "rgcn_k1.pt", cfg)
    clones = set(bench.clone_trees)
    real = [p for p in bench.people if p.tree_id not in clones]
    keys = sorted((p.tree_id, p.person_id) for p in real)[:80]
    with_clones = embed(enc, build_graph(bench.people, cfg.features), keys, cfg)
    without = embed(enc, build_graph(real, cfg.features), keys, cfg)
    np.testing.assert_allclose(with_clones, without, atol=1e-5)

    # the cache: library state is faked as clean (the test run may be on an editable checkout)
    monkeypatch.setattr(ec, "library_git_state",
                        lambda: {"library_git_commit": "abc", "library_uncommitted_changes": False})
    path = cfg.run_dir / "cache_test" / "k1.npz"
    graph = build_graph(bench.people, cfg.features)
    calls = []
    real_embed = ec.embed
    monkeypatch.setattr(ec, "embed", lambda *a, **k: calls.append(len(a[2])) or real_embed(*a, **k))
    clone_key = next(k for k in sorted((p.tree_id, p.person_id) for p in bench.people) if k[0] in clones)
    first = ec.embed_cached(enc, graph, keys + [clone_key], cfg, bench.people, path, log=lambda *a: None)
    again = ec.embed_cached(enc, graph, keys + [clone_key], cfg, bench.people, path, log=lambda *a: None)
    assert calls == [80, 1, 1]               # second call: clone embedded fresh, real people cached
    np.testing.assert_allclose(first, again, atol=1e-6)
    np.testing.assert_allclose(first[:80], with_clones, atol=1e-5)
    # a changed real person invalidates the cache
    calls.clear()
    real[0].nom_complet = real[0].nom_complet + " X"
    ec.embed_cached(enc, graph, keys, cfg, bench.people, path, log=lambda *a: None)
    assert calls == [80]
    # an uncommitted library is never cached
    monkeypatch.setattr(ec, "library_git_state",
                        lambda: {"library_git_commit": "abc", "library_uncommitted_changes": True})
    calls.clear()
    ec.embed_cached(enc, graph, keys, cfg, bench.people, path, log=lambda *a: None)
    ec.embed_cached(enc, graph, keys, cfg, bench.people, path, log=lambda *a: None)
    assert calls == [80, 80]


def test_nameless_uses_the_embedding_cache(unblocked_cfg, monkeypatch):
    from acadian_er.benchmark import load_benchmark
    from acadian_er.experiments.rq1_unblocked import stage_nameless, stage_unblocked
    from acadian_er.model import embedding_cache as ec

    cfg = unblocked_cfg
    run_rq1(cfg, log=lambda *a: None)
    monkeypatch.setattr(ec, "library_git_state",
                        lambda: {"library_git_commit": "abc", "library_uncommitted_changes": False})
    cfg.rq1.methods = ["rgcn_k1"]
    cfg.rq1.unblocked.nameless_min_relatives = 1
    bench = load_benchmark(cfg.benchmark.out_dir)
    real = [p for p in bench.people if p.tree_id not in set(bench.clone_trees)]
    for p in real[:5]:
        p.nom_famille = ""
    calls = []
    real_embed = ec.embed
    monkeypatch.setattr(ec, "embed", lambda *a, **k: calls.append(len(a[2])) or real_embed(*a, **k))
    stage_unblocked(cfg, bench, log=lambda *a: None)           # fills the cache with every real person
    first = len(calls)
    stage_nameless(cfg, people=real, log=lambda *a: None)      # same real people: nothing to embed
    assert len(calls) == first                                 # no embedding call for real people
