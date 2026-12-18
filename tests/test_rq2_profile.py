"""RQ2 retrieval profile and the min_correct_k scoring helper (synthetic data only)."""

import pandas as pd
import pytest

from genealogie_acadienne.commun.candidats import IndexCandidats
from genealogie_acadienne.commun.voisinage import indexer

from acadian_er.evaluation import rank_of_target
from acadian_er.experiments.rq1 import make_ranker, run_rq1
from acadian_er.experiments.rq2 import synthetic_labelled_pairs
from acadian_er.experiments.rq2_profile import (FAMILY_AWARE, FAMILY_BLIND, matcher_group,
                                                stage_profile)
from acadian_er.rq2 import LabelledPair, found_vs_min_k, min_correct_k

QUIET = lambda *a, **k: None  # noqa: E731
METHODS = ["criteria_own", "criteria_family", "soundex", "tfidf", "tfidf_family"]


@pytest.fixture
def cfg(tiny_cfg):
    tiny_cfg.rq2.profile_methods = METHODS
    return tiny_cfg


@pytest.fixture
def pairs_and_people(cfg):
    people, pairs = synthetic_labelled_pairs(cfg, n=10)
    return people, pairs


def test_groups():
    assert {m: matcher_group(m) for m in
            ["exact_name", "criteria_own", "tfidf_variants", "sentence_transformer", "rgcn_k0",
             "criteria_family_variants", "tfidf_family", "rgcn_k1", "rgcn_k3"]} == {
        "exact_name": FAMILY_BLIND, "criteria_own": FAMILY_BLIND, "tfidf_variants": FAMILY_BLIND,
        "sentence_transformer": FAMILY_BLIND, "rgcn_k0": FAMILY_BLIND,
        "criteria_family_variants": FAMILY_AWARE, "tfidf_family": FAMILY_AWARE,
        "rgcn_k1": FAMILY_AWARE, "rgcn_k3": FAMILY_AWARE}


def test_profile_matches_rq1_ranking(cfg, pairs_and_people):
    people, pairs = pairs_and_people
    profile, summary = stage_profile(cfg, people=people, pairs=pairs, log=QUIET)
    index = indexer(people)
    cand_index = IndexCandidats(people)
    assert len(profile) == len(pairs) * len(METHODS) * 2 and len(summary) == len(pairs)
    for method in ("criteria_family", "soundex"):
        sub = profile[profile["matcher"] == method]
        for p in pairs:
            for direction, (q, t) in (("a_to_b", (p.a, p.b)), ("b_to_a", (p.b, p.a))):
                cands = cand_index.candidats(index[q], exclure_meme_arbre=False)
                needed = sorted(set(cands) | {q})
                ranker = make_ranker(method, cfg, people, needed)
                want = (rank_of_target(ranker.score(q, cands), cands, t, q, cfg.seed)
                        if t in cands else None)
                got = sub[(sub.pair_id == p.pair_id) & (sub.direction == direction)]["rank"].iloc[0]
                assert (pd.isna(got) and want is None) or int(got) == want
    # the summary's best ranks agree with the long table, per group
    row = summary.iloc[0]
    g = profile[profile.pair_id == row.pair_id]
    for grp, col in ((FAMILY_BLIND, "best_family_blind_rank"), (FAMILY_AWARE, "best_family_aware_rank")):
        ranks = g[g.group == grp]["rank"].dropna()
        assert (pd.isna(row[col]) and ranks.empty) or row[col] == ranks.min()
    out = cfg.run_dir / "rq2"
    assert (out / "profile.csv").exists() and (out / "profile_summary.csv").exists()


def test_blocking_miss_is_none(cfg, population):
    tree = population[0].tree_id
    a, b = [p for p in population if p.tree_id == tree][:2]           # same tree: never candidates
    pair = LabelledPair("x1", a.tree_id, a.person_id, b.tree_id, b.person_id, label="match", source="s")
    profile, summary = stage_profile(cfg, people=population, pairs=[pair], log=QUIET)
    assert profile["rank"].isna().all() and profile["blocking_miss"].all()
    assert not profile["top1"].any() and not profile["top3"].any()
    r = summary.iloc[0]
    assert pd.isna(r.best_family_blind_rank) and not r.found_without_family
    assert not r.only_with_family and r.blocking_miss_both_directions


def test_found_flags(cfg, population):
    """A record against its own clone-like duplicate: identical names rank first for every method."""
    index = indexer(population)
    a = next(p for p in population if p.parents)
    cands = IndexCandidats(population).candidats(a)
    assert cands
    pair = LabelledPair("x2", a.tree_id, a.person_id, cands[0][0], cands[0][1], label="match", source="s")
    cfg.rq2.profile_top_n = 10_000
    _, summary = stage_profile(cfg, people=population, pairs=[pair], log=QUIET)
    r = summary.iloc[0]
    assert r.found_without_family and not r.only_with_family
    cfg.rq2.profile_top_n = 0                                          # nothing can be within top 0
    _, summary = stage_profile(cfg, people=population, pairs=[pair], log=QUIET)
    r = summary.iloc[0]
    assert not r.found_without_family and not r.only_with_family and index


def test_rgcn_checkpoints_skipped_then_used_and_refused(cfg, pairs_and_people, capsys):
    people, pairs = pairs_and_people
    cfg.rq2.profile_methods = ["criteria_own", "rgcn_k0", "rgcn_k1"]
    logs = []
    profile, _ = stage_profile(cfg, people=people, pairs=pairs, log=logs.append)
    assert set(profile["matcher"]) == {"criteria_own"}
    assert any("SKIP rgcn_k0" in str(m) for m in logs)
    cfg.rq1.methods = ["criteria_own", "rgcn_k0", "rgcn_k1"]
    cfg.train.ks = [0, 1]
    run_rq1(cfg, log=QUIET)                                            # trains tiny checkpoints
    profile, _ = stage_profile(cfg, people=people, pairs=pairs, log=QUIET)
    assert {"rgcn_k0", "rgcn_k1"} <= set(profile["matcher"])
    assert set(profile[profile.matcher == "rgcn_k1"]["group"]) == {FAMILY_AWARE}
    cfg.features.name_channels = ["orig"]                              # different features: refuse
    with pytest.raises(SystemExit):
        stage_profile(cfg, people=people, pairs=pairs, log=QUIET)


def _rec(pid, k, verdict, gold):
    return {"pair_id": pid, "k": k, "gold": gold, "verdict": verdict}


def test_min_correct_k():
    recs = [_rec("a", 0, "match", "match"), _rec("a", 2, "match", "match"),            # k=0
            _rec("b", 0, "insufficient", "match"), _rec("b", 2, "match", "match"),    # k=2
            _rec("c", 0, "insufficient", "not_match"), _rec("c", 2, "invalid", "not_match"),  # none
            _rec("d", 0, "match", "not_match"), _rec("d", 2, "not_match", "not_match"),       # k=2
            _rec("e", 0, "match", "unsure"), _rec("e", 2, "match", "unsure")]                 # excluded
    out = min_correct_k({"m1": recs}).set_index("pair_id")["min_correct_k"]
    assert list(out.index) == ["a", "b", "c", "d"]
    assert out["a"] == 0 and out["b"] == 2 and pd.isna(out["c"]) and out["d"] == 2


def test_crosstab_shape():
    recs = {"m1": [_rec("a", 0, "match", "match"), _rec("a", 2, "match", "match"),
                   _rec("b", 0, "insufficient", "match"), _rec("b", 2, "match", "match"),
                   _rec("c", 0, "insufficient", "match"), _rec("c", 2, "insufficient", "match")],
            "m2": [_rec("a", 0, "match", "match"), _rec("b", 0, "match", "match")]}
    summ = pd.DataFrame({"pair_id": ["a", "b", "c"], "found_without_family": [True, False, False],
                         "source": ["s1", "s1", "s2"]})
    mk = min_correct_k(recs)
    t = found_vs_min_k(mk, summ, by="model")
    assert list(t.columns) == ["model", "found_without_family", "0", "2", "none"]
    row = t[(t.model == "m1") & (~t.found_without_family)].iloc[0]
    assert (row["0"], row["2"], row["none"]) == (0, 1, 1)
    assert t[(t.model == "m1") & t.found_without_family].iloc[0]["0"] == 1
    assert len(t) == 4                                                 # m1 x {T,F}, m2 x {T,F}
    by_source = found_vs_min_k(mk, summ, by="source")
    assert set(by_source["source"]) == {"s1", "s2"}
