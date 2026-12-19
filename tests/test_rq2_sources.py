from pathlib import Path
"""The six RQ2 pair sources, quotas, rollover and dedup: hand-built people only."""

import random

import pandas as pd

from acadian_er.config import CandidateSource
from acadian_er.experiments.rq2 import stage_candidates
from acadian_er.rq2 import sources as S
from genealogie_acadienne import Personne
from genealogie_acadienne.commun.voisinage import indexer


def P(tree, xid, prenoms, nom, naissance=None, parents=(), sexe="U"):
    full = f"{prenoms} {nom}"
    return Personne(
        tree_id=tree, person_id=xid, nom_complet=full, nom_norm=full.lower(), sexe=sexe,
        faits={"BIRT": naissance} if naissance else {}, prenoms=prenoms, nom_famille=nom,
        parents=[{"nom": x, "nom_norm": x.lower(), "naissance": None} for x in parents])


def people():
    return [
        P(1, "I1", "Jean", "Comeau", 1750, ["Paul Comeau", "Anne Doucet"]),
        P(2, "I1", "Jean", "Comeau", 1750, ["Luc Pitre", "Rose Babin"]),       # diff parents
        P(3, "I1", "Jean", "Comeau", 1750, ["Paul Comeau", "Anne Doucet"]),    # same parents as tree 1
        P(1, "I2", "Jean", "Comeau", 1750, ["Marc Hache", "Eve Roy"]),         # same tree as I1
        P(1, "I3", "Marie", "Doucet", 1760),
        P(2, "I3", "Marie", "Doucette", 1760),
        P(3, "I3", "Mary", "Doucet", 1760),
        P(1, "I4", "", "", 1700),                                                # placeholder
        P(2, "I4", "", "", 1700, ["A B"]),
        P(2, "I5", "Pierre", "Comeau", 1755),
    ]


def test_same_name_year_diff_parents():
    pairs = S.pool_same_name_year_diff_parents(people())
    assert ((1, "I1"), (2, "I1")) in pairs and ((1, "I1"), (1, "I2")) in pairs   # same tree allowed
    assert ((1, "I1"), (3, "I1")) not in pairs          # parents share a name
    assert all(a != b for a, b in pairs)
    assert not any("I4" in k for p in pairs for _, k in p)  # placeholders skipped
    assert ((1, "I3"), (2, "I3")) not in pairs          # no parents known


def test_random_same_surname():
    pool = S.pool_random_same_surname(people(), random.Random(0), 20)
    assert pool and all(a != b for a, b in pool)
    by = {(p.tree_id, p.person_id): S.surname_key(p) for p in people()}
    assert all(by[a] == by[b] for a, b in pool)
    assert pool == S.pool_random_same_surname(people(), random.Random(0), 20)


def test_old_method_filter_and_keys():
    idx = indexer(people())
    df = pd.DataFrame({"tree_id_a": [1, 1, 1, 9], "person_id_a": ["I1", "I1", "I1", "I1"],
                       "tree_id_b": [2, 3, 1, 2], "person_id_b": ["I1", "I1", "I1", "I1"],
                       "n_criteria": [4, 3, 5, 6]})
    # (1,I1)-(2,I1) kept; n=3 dropped; self pair dropped; tree 9 not in population
    assert S.pool_old_method(idx, df, 4) == [((1, "I1"), (2, "I1"))]


def test_shared_citation_drops_unknown_people_and_self():
    idx = indexer(people())
    df = pd.DataFrame({"tree_id_a": [1, 1, 1], "record_id_a": ["I1", "I1", "I1"],
                       "tree_id_b": [2, 1, 5], "record_id_b": ["I1", "I1", "I1"]})
    assert S.pool_shared_citation(idx, df) == [((1, "I1"), (2, "I1"))]


def test_tfidf_names_differ_keeps_only_different_names_no_self():
    pool = S.pool_tfidf_names_differ(people(), random.Random(0), 100, 3)
    idx = indexer(people())
    assert pool
    for a, b in pool:
        assert a != b and idx[a].nom_norm != idx[b].nom_norm
        assert idx[a].prenoms and idx[b].prenoms
    assert pool == S.pool_tfidf_names_differ(people(), random.Random(0), 100, 3)


def _family_people():
    """Query q and two candidates with the same own facts; only c2's parents match q's, so
    plain tfidf cannot separate them (names, sex, birth year equal) and tfidf_family can."""
    mk = lambda tree, xid, par: P(tree, xid, "Jean", "Comeau", 1750, par, "M")  # noqa: E731
    return [mk(1, "q", ["Paul Comeau", "Anne Doucet"]),
            mk(2, "c1", ["Xavier Zzyzx", "Quentin Qwerty"]),      # sorts first: wins plain ties
            mk(3, "c2", ["Paul Comeau", "Anne Doucet"])]


def test_tfidf_family_only_has_pairs_outside_plain_top_n_and_is_seeded():
    ppl = _family_people()
    plain = S.pool_tfidf_names_differ(ppl, random.Random(0), 100, 1)
    only = S.pool_tfidf_family_only(ppl, random.Random(0), 100, 1)
    assert only == S.pool_tfidf_family_only(ppl, random.Random(0), 100, 1)
    assert all(a != b for a, b in only)
    # with top_n=3 every candidate is in both top lists: nothing is family-only
    assert S.pool_tfidf_family_only(ppl, random.Random(0), 100, 3) == []
    assert plain == []        # identical names: tfidf_names_differ keeps nothing
    assert ((1, 'q'), (3, 'c2')) in only      # family promotes the pair with matching parents
    assert ((1, 'q'), (2, 'c1')) not in only


def _pools():
    k = lambda t, i: (t, i)  # noqa: E731
    return {"a": [(k(1, "x"), k(2, "x")), (k(1, "y"), k(1, "z"))],
            "b": [(k(1, "x"), k(2, "x")), (k(1, "q"), k(3, "q")), (k(1, "r"), k(3, "r")),
                  (k(1, "s"), k(3, "s"))],
            "c": []}


def test_rollover_dedup_and_flags():
    srcs = [CandidateSource("a", 5), CandidateSource("b", 1), CandidateSource("c", 1)]
    pairs, stats = S.select_pairs(_pools(), srcs, seed=0)
    assert [(s.target, s.kept) for s in stats] == [(5, 2), (4, 3), (2, 0)]   # a short by 3, b by 1
    assert len(pairs) == 5 and len({(p.a, p.b) for p in pairs}) == 5
    dup = next(p for p in pairs if p.a == (1, "x"))
    assert dup.source == "a" and dup.other_sources == ["b"]
    assert {p.same_tree for p in pairs} == {True, False}
    assert stats[0].same_tree == 1
    assert all(p.label is None for p in pairs)


def test_quota_respected_and_deterministic():
    srcs = [CandidateSource("a", 1), CandidateSource("b", 1)]
    one = S.select_pairs(_pools(), srcs, seed=3)[0]
    assert len(one) == 2
    assert [vars(p) for p in one] == [vars(p) for p in S.select_pairs(_pools(), srcs, seed=3)[0]]
    assert [p.pair_id for p in one] == ["p0001", "p0002"]


def test_stage_candidates_end_to_end(tiny_cfg):
    tiny_cfg.rq2.candidate_sources = [CandidateSource("shared_citation", 3),
                                      CandidateSource("tfidf_names_differ", 5),
                                      CandidateSource("old_method", 3),
                                      CandidateSource("same_name_year_diff_parents", 3),
                                      CandidateSource("random_same_surname", 5)]
    from acadian_er.data import load_population
    ppl = load_population(tiny_cfg)
    a, b = ppl[0], ppl[1]
    cit = pd.DataFrame({"tree_id_a": [a.tree_id], "record_id_a": [a.person_id],
                        "tree_id_b": [b.tree_id], "record_id_b": [b.person_id]})
    old = pd.DataFrame({"tree_id_a": [], "person_id_a": [], "tree_id_b": [], "person_id_b": [],
                        "n_criteria": []})
    out = stage_candidates(tiny_cfg, log=lambda *x: None, people=ppl, citation_pairs=cit, old_pairs=old)
    import pytest
    with pytest.raises(SystemExit, match="FROZEN"):
        stage_candidates(tiny_cfg, log=lambda *x: None, people=ppl, citation_pairs=cit, old_pairs=old)
    Path(tiny_cfg.rq2.candidates_out).unlink()
    again = stage_candidates(tiny_cfg, log=lambda *x: None, people=ppl, citation_pairs=cit, old_pairs=old)
    assert [vars(p) for p in out] == [vars(p) for p in again]
    assert out and all(p.a != p.b for p in out)
    assert any(p.source == "shared_citation" for p in out)


def test_diff_parents_ignores_spelling_variants():
    ppl = [
        P(1, "A", "Jean", "Comeau", 1750, ["J. Ernest Pitre", "Elizabeth Doucet"]),
        P(2, "A", "Jean", "Comeau", 1750, ["Ernest Pitre", "Marie Babin"]),   # father variant
        P(3, "A", "Jean", "Comeau", 1750, ["Luc Hache", "Elise Doucet"]),     # mother variant
        P(4, "A", "Jean", "Comeau", 1750, ["Luc Hache", "Rose Babin"]),       # truly different
    ]
    pairs = S.pool_same_name_year_diff_parents(ppl)
    assert ((1, "A"), (2, "A")) not in pairs
    assert ((1, "A"), (3, "A")) not in pairs
    assert ((1, "A"), (4, "A")) in pairs
    assert ((2, "A"), (4, "A")) in pairs


def test_diff_parents_groups_by_name_variants():
    ppl = [
        P(1, "A", "Marie", "Doucet", 1760, ["Luc Pitre"]),
        P(2, "A", "Mary", "Doucette", 1760, ["Paul Hache"]),      # variant name, other parents
        P(3, "A", "Rose", "Doucet", 1760, ["Paul Hache"]),        # other given name
        P(4, "A", "Marie", "Doucet", 1761, ["Paul Hache"]),       # other year
    ]
    pairs = S.pool_same_name_year_diff_parents(ppl)
    assert pairs == [((1, "A"), (2, "A"))]


def test_surname_key_uses_variants():
    a, b = P(1, "A", "Jean", "Thibodeau"), P(2, "A", "Jean", "Thibodeaux")
    assert S.surname_key(a) == S.surname_key(b)
    ppl = [a, b, P(3, "A", "Luc", "Comeau")]
    pool = S.pool_random_same_surname(ppl, random.Random(0), 5)
    assert pool == [((1, "A"), (2, "A"))]


def test_name_relation():
    a = P(1, "A", "Marie", "Doucet")
    assert S.name_relation(a, P(2, "A", "Marie", "Doucet")) == "identical"
    assert S.name_relation(a, P(2, "B", "Mary", "Doucette")) == "variant"
    assert S.name_relation(a, P(2, "C", "Rose", "Babin")) == "none"
    ml = P(3, "D", "Marie Louise", "Doucet")
    assert S.name_relation(ml, P(4, "E", "Marie Anne", "Doucet")) == "partial"
    assert S.name_relation(ml, P(4, "F", "Marie Anne", "Babin")) == "none"
    assert S.name_relation(ml, P(4, "G", "Louise", "Doucet")) == "subset"
    assert S.name_relation(P(1, "H", "Fred", "Doucet"), P(2, "H", "Alfred", "Doucet")) == "variant_ambiguous"
    assert S.name_relation(P(1, "I", "Jean", "Vignault"), P(2, "I", "Jean", "Vigneau")) in ("variant", "phonetic")


def test_name_relation_phonetic_uses_fonem():
    # not in the variant tables; only the FONEM code can link them
    lv = S.name_relation(P(1, "A", "Jean", "Vignault"), P(2, "A", "Jean", "Vigneau"))
    assert lv in ("variant", "phonetic")
    assert S.LEVEL_TAGS[S.NiveauNom.PHONETIQUE] == "phonetic"


def test_identical_single_token_parents_are_the_same():
    ppl = [P(1, "A", "Jean", "Comeau", 1750, ["Pierre"]),
           P(2, "A", "Jean", "Comeau", 1750, ["Pierre"])]
    assert S.pool_same_name_year_diff_parents(ppl) == []


def test_parent_roles_must_be_comparable():
    def person(tree, xid, parent_id, parent_name, parent_sex):
        p = P(tree, xid, "Jean", "Comeau", 1750, [parent_name])
        p.parents[0]["person_id"] = parent_id
        return p, Personne(tree_id=tree, person_id=parent_id, nom_complet=parent_name,
                           nom_norm=parent_name.lower(), sexe=parent_sex, faits={})
    a, fa = person(1, "A", "F1", "Paul Pitre", "M")        # only a father known
    b, mb = person(2, "A", "M1", "Rose Babin", "F")        # only a mother known
    c, fc = person(3, "A", "F3", "Luc Hache", "M")         # a different father
    pairs = S.pool_same_name_year_diff_parents([a, fa, b, mb, c, fc])
    assert ((1, "A"), (2, "A")) not in pairs       # father vs mother: not comparable
    assert ((1, "A"), (3, "A")) in pairs           # father vs father, different
    assert S.different_parents([("father", S.cles_nom("Paul Pitre"))], [("mother", S.cles_nom("Rose Babin"))]) is False


def test_random_same_surname_requires_variant_surname():
    ppl = [P(1, "A", "Jean", "Doucet"), P(2, "A", "Luc", "Doucette"), P(3, "A", "Marc", "Comeau")]
    assert S.pool_random_same_surname(ppl, random.Random(0), 5) == [((1, "A"), (2, "A"))]


def test_tfidf_names_differ_stays_exact():
    assert "EXACT" in S.pool_tfidf_names_differ.__doc__


def test_name_relation_default_in_old_files(tmp_path):
    from acadian_er.rq2.labels import read_labels
    f = tmp_path / "old.jsonl"
    f.write_text('{"pair_id":"p1","tree_a":1,"id_a":"a","tree_b":2,"id_b":"b"}\n')
    assert read_labels(f)[0].name_relation == ""


def test_subset_rule_in_diff_parents_and_names():
    k = lambda full, nom: S.person_name(P(1, "X", full.replace(" " + nom, ""), nom))  # noqa: E731
    ml = k("Marie Louise Doucet", "Doucet")
    assert S.meme_nom(ml, k("Louise Doucet", "Doucet"))
    assert S.meme_nom(ml, k("Mary Louise Doucette", "Doucette"))
    assert not S.meme_nom(ml, k("Marie Anne Doucet", "Doucet"))
    assert not S.meme_nom(ml, k("Marie Louise Comeau", "Comeau"))


def test_diff_parents_marie_anne_not_same_name():
    ppl = [P(1, "A", "Marie Louise", "Doucet", 1760, ["Luc Pitre"]),
           P(2, "A", "Marie Anne", "Doucet", 1760, ["Paul Hache"]),
           P(3, "A", "Louise", "Doucet", 1760, ["Paul Hache"])]
    assert S.pool_same_name_year_diff_parents(ppl) == [((1, "A"), (3, "A"))]
    assert S.name_relation(ppl[0], ppl[1]) == "partial"   # shares Marie only: tagged, not the same name
    assert S.name_relation(ppl[0], ppl[2]) == "subset"


# --- batch 2 (ADR 0019) ----------------------------------------------------------------

def test_same_name_year_different_trees_variant_or_better():
    pairs = S.pool_same_name_year(people())
    assert ((1, "I1"), (2, "I1")) in pairs and ((1, "I1"), (3, "I1")) in pairs   # no parent filter
    assert ((1, "I1"), (1, "I2")) not in pairs                                   # same tree out
    assert ((1, "I3"), (2, "I3")) in pairs                                       # surname variant
    assert not any("I4" in k for p in pairs for _, k in p)                       # placeholders out
    assert not any(a[0] == b[0] for a, b in pairs)


def test_same_name_year_needs_same_year_and_rejects_subset():
    ps = [P(1, "I1", "Marie", "Doucet", 1760), P(2, "I1", "Marie Anne", "Doucet", 1760),
          P(3, "I1", "Marie", "Doucet", 1761)]
    assert S.pool_same_name_year(ps) == []          # subset (omitted given name) and other year


def M(tree, xid, sexe, naissance, *dates, prenoms="Jean", nom="Comeau"):
    p = P(tree, xid, prenoms, nom, naissance, sexe=sexe)
    p.mariages = [{"annee": None, "conjoint": None, "conjoint_norm": None, "date": d} for d in dates]
    return p


def test_full_marriage_dates_only_exact_day():
    p = M(1, "I1", "M", 1750, "12 MAR 1775", "ABT 3 JUN 1780", "MAR 1781", "1782",
          "BET 1 JAN 1783 AND 2 JAN 1783", None)
    assert S.full_marriage_dates(p) == {(1775, 3, 12)}


def test_same_marriage_date_sex_year_trees_and_cap():
    ps = [M(1, "I1", "M", 1750, "12 MAR 1775", prenoms="Jean"),
          M(2, "I1", "M", 1750, "12 MAR 1775", prenoms="Pierre", nom="Babin"),   # no name condition
          M(1, "I2", "M", 1750, "12 MAR 1775", prenoms="Luc"),                    # same tree as I1
          M(3, "I1", "F", 1750, "12 MAR 1775"),                                   # other sex
          M(4, "I1", "M", 1751, "12 MAR 1775"),                                   # other birth year
          M(5, "I1", "M", 1750, "13 MAR 1775")]                                   # other day
    pairs = S.pool_same_marriage_date(ps, group_cap=4)
    assert pairs == [((1, "I1"), (2, "I1")), ((1, "I2"), (2, "I1"))]
    many = ps[:2] + [M(t, "I9", "M", 1750, "12 MAR 1775") for t in (6, 7, 8)]
    assert S.pool_same_marriage_date(many, group_cap=4) == []                     # group of 5 dropped


def test_exclude_pairs_and_id_start():
    pools = {"b2_shared_citation": [((1, "a"), (2, "b")), ((1, "c"), (2, "d"))]}
    kept = S.exclude_pairs(pools, {((1, "a"), (2, "b"))})
    assert kept["b2_shared_citation"] == [((1, "c"), (2, "d"))]
    pairs, _ = S.select_pairs(kept, [CandidateSource("b2_shared_citation", 5)], 0, id_start=191)
    assert [p.pair_id for p in pairs] == ["p0191"]
