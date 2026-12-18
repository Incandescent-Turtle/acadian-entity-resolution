import random

import pytest

from genealogie_acadienne.commun.clonage import choisir_bien_documentees, cloner_famille
from genealogie_acadienne.commun.voisinage import construire_adjacence, indexer, proches_par_role

from acadian_er.benchmark import TIERS, build_benchmark, load_benchmark, save_benchmark


@pytest.fixture
def setup(population, tiny_cfg):
    index = indexer(population)
    anchors = choisir_bien_documentees(index, 10, random.Random(0), 3, 3)
    return index, anchors, tiny_cfg.benchmark


def _clone(index, anchor, tree=900):
    fam, key = cloner_famille(anchor, index, tree, "C0_", 1, construire_adjacence(index))
    return {(p.tree_id, p.person_id): p for p in fam.values()}, key


def test_clone_is_self_contained(setup):
    index, anchors, _ = setup
    family, key = _clone(index, anchors[0])
    assert key == (900, "C0_0")
    for p in family.values():
        assert p.tree_id == 900
        for x in p.parents + p.enfants + p.conjoints:
            assert (900, x["person_id"]) in family
        for m in p.mariages:
            assert (900, m["conjoint_id"]) in family
    original = index[anchors[0]]
    assert family[key].nom_complet == original.nom_complet
    assert index[anchors[0]].tree_id != 900          # original untouched


def test_tiers(setup):
    index, anchors, bc = setup
    for anchor in anchors:
        for name, tier in TIERS.items():
            family, key = _clone(index, anchor)
            before = dict(family)
            what = tier(family, key, random.Random(1), bc)
            assert key in family and (what is None or isinstance(what, str))
            a = family[key]
            if name == "t3_parent_names":
                roles = proches_par_role(a, indexer(family.values()))
                assert all(not q.nom_complet for q in roles["pere"] + roles["mere"])
                assert all(not x["nom"] for x in a.parents)
            if name == "t4_neighbourhood":
                assert len(family) - 1 <= int((len(before) - 1) * bc.keep_fraction)
            if name == "t5_one_line" and what and "kept" in what:
                roles = proches_par_role(a, indexer(family.values()))
                assert bool(roles["pere"]) != bool(roles["mere"])
            for p in family.values():     # references stay consistent after every tier
                for x in p.parents + p.enfants + p.conjoints:
                    assert (900, x["person_id"]) in family


def test_build_save_load(population, tiny_cfg, tmp_path):
    bench = build_benchmark(population, tiny_cfg, log=lambda *a: None)
    assert len(bench.queries) == sum(len(a) for a in bench.tier_anchors.values())
    assert all(q.perturbation for q in bench.queries)
    assert all(q.query[0] in bench.clone_trees for q in bench.queries)
    assert all(c[0] not in bench.clone_trees for q in bench.queries for c in q.candidates)
    assert sum(q.target_in_candidates for q in bench.queries) / len(bench.queries) > 0.8
    save_benchmark(bench, tmp_path / "b", tiny_cfg)
    again = load_benchmark(tmp_path / "b")
    assert again.queries == bench.queries and len(again.people) == len(bench.people)
    # same seed -> same benchmark
    assert build_benchmark(population, tiny_cfg, log=lambda *a: None).queries == bench.queries


def test_depth_two_clones_stay_consistent(population, tiny_cfg):
    import dataclasses

    cfg = dataclasses.replace(tiny_cfg, benchmark=dataclasses.replace(tiny_cfg.benchmark, clone_depth=2))
    deep = build_benchmark(population, cfg, log=lambda *a: None)
    shallow = build_benchmark(population, tiny_cfg, log=lambda *a: None)
    assert deep.anchors == shallow.anchors                     # same seed -> same anchors
    assert len(deep.people) > len(shallow.people)              # more relatives copied
    by_key = {(p.tree_id, p.person_id): p for p in deep.people}
    for p in deep.people:
        for x in p.parents + p.enfants + p.conjoints:
            assert (p.tree_id, x["person_id"]) in by_key


def _person(full, given, surname):
    from genealogie_acadienne import Personne, normaliser
    return Personne(tree_id=1, person_id="I1", nom_complet=full, nom_norm=normaliser(full),
                    sexe="M", faits={}, prenoms=given, nom_famille=surname)


@pytest.mark.parametrize("full, given, surname, name, what", [
    # nickname dit: another tree knows the person only by it
    ("Zéphirin FOUGERE dit Zeph", "Zéphirin", "FOUGERE", "Zeph FOUGERE", "used as given name"),
    # dit that is a known given name (Henri group) also becomes the given name
    ("Anatole FOUGERE dit Harry", "Anatole", "FOUGERE", "Harry FOUGERE", "used as given name"),
    # dit that is not a given name: classic surname dit
    ("Anatole FOUGERE dit Bellerive", "Anatole", "FOUGERE", "Anatole Bellerive", "used as surname"),
    # no dit: fall back to dropping the first given name
    ("Anatole Zéphirin FOUGERE", "Anatole Zéphirin", "FOUGERE", "Zéphirin FOUGERE", "dropped first"),
])
def test_t1_name_dit(full, given, surname, name, what, tiny_cfg):
    p = _person(full, given, surname)
    family = {(1, "I1"): p}
    desc = TIERS["t1_name"](family, (1, "I1"), random.Random(0), tiny_cfg.benchmark)
    assert what in desc
    assert p.nom_complet == name


def test_not_applicable_is_none(tiny_cfg):
    bc = tiny_cfg.benchmark
    p = _person("Anatole FOUGERE", "Anatole", "FOUGERE")      # one given name, no dit
    assert TIERS["t1_name"]({(1, "I1"): p}, (1, "I1"), random.Random(0), bc) is None
    assert p.nom_complet == "Anatole FOUGERE"
    for name in ("t2_dates", "t3_parent_names", "t4_neighbourhood", "t5_one_line"):
        q = _person("Anatole FOUGERE", "Anatole", "FOUGERE")
        assert TIERS[name]({(1, "I1"): q}, (1, "I1"), random.Random(0), bc) is None
    assert TIERS["t0_clean"]({(1, "I1"): p}, (1, "I1"), random.Random(0), bc) == "none"


def test_perturbable_anchors_only(population, tiny_cfg, monkeypatch):
    from acadian_er.benchmark import build as bmod

    # make the first pool anchors unperturbable for t1 by refusing them
    calls = {}
    real = bmod.TIERS["t1_name"]

    def picky(family, key, rng, cfg):
        calls[key] = calls.get(key, 0) + 1
        n = int(key[1].split("_")[0][1:])           # pool position from clone id "C{n}_0"
        return None if n in (0, 1) else real(family, key, rng, cfg)

    monkeypatch.setitem(bmod.TIERS, "t1_name", picky)
    bench = build_benchmark(population, tiny_cfg, log=lambda *a: None)
    n = tiny_cfg.benchmark.n_anchors
    pool_head = bench.anchors
    assert bench.tier_anchors["t0_clean"] == pool_head and len(pool_head) == n
    t1 = bench.tier_anchors["t1_name"]
    assert pool_head[0] not in t1 and pool_head[1] not in t1
    assert t1[:n - 2] == pool_head[2:] and len(t1) == n       # replaced from the pool tail
    assert bench.tier_skipped["t1_name"] == 2
    t1_trees = {q.query[0] for q in bench.queries if q.tier == "t1_name"}
    clones_t1 = [p for p in bench.people if p.tree_id in t1_trees]
    assert len(clones_t1) == len({(p.tree_id, p.person_id) for p in clones_t1})   # no skipped clones kept
    assert all(q.perturbation for q in bench.queries)


def test_mixed_tiers_damage_anchor_and_relatives(setup):
    index, anchors, bc = setup
    changed_relative = False
    for anchor in anchors:
        sizes, names = {}, {}
        for name in ("m1_mild", "m3_severe"):
            family, key = _clone(index, anchor)
            original = {k: p.nom_complet for k, p in family.items()}
            what = TIERS[name](family, key, random.Random(2), bc)
            sizes[name] = len(family)
            names[name] = what
            assert what is None or isinstance(what, str)
            if what and any(original[k] != family[k].nom_complet for k in family if k != key):
                changed_relative = True
        assert sizes["m3_severe"] <= sizes["m1_mild"]      # severe drops at least as many relatives
        assert index[anchor].tree_id != 900                # original untouched
    assert changed_relative                                # relatives' names really are damaged
