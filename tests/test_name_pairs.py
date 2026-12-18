import pandas as pd
from acadian_er.baselines.name_pairs import citation_pairs, full_date, same_marriage_pairs
from genealogie_acadienne import Personne


def _p(tree, pid, sex, birth, mar=None, spouse=None):
    mariages = [{"annee": 1700, "conjoint": None, "conjoint_norm": None, "conjoint_id": spouse, "date": mar}] if mar else []
    return Personne(tree_id=tree, person_id=pid, nom_complet="x", nom_norm="x", sexe=sex, faits={"BIRT": birth}, mariages=mariages)


def test_full_date():
    assert full_date("12 MAR 1745") and full_date("1 jan 1700")
    assert not full_date("ABT 12 MAR 1745") and not full_date("1745") and not full_date("BET 1 JAN 1700 AND 2 JAN 1700") and not full_date(None)


def test_same_marriage_pairs():
    d = "12 MAR 1745"
    pop = [_p(1, "H", "M", 1720, d, "W"), _p(1, "W", "F", 1722, d, "H"),
           _p(2, "H", "M", 1720, d, "W"), _p(2, "W", "F", 1722, d, "H"),
           _p(3, "H", "M", 1730, d, "W"), _p(3, "W", "F", 1731, d, "H")]
    pairs, info = same_marriage_pairs(pop, max_group=4)
    assert {(a.tree_id, b.tree_id, a.sexe) for a, b, _, _ in pairs} == {(1, 2, "M"), (1, 2, "F")}
    assert info["collisions"] == 6 and info["dropped_birth_differs"] == 4 and info["pairs_used"] == 2
    _, capped = same_marriage_pairs(pop, max_group=2)
    assert capped["pairs_used"] == 0 and capped["collisions_in_groups_over_cap"] == 6


def test_citation_pairs():
    people = {(1, "a"): _p(1, "a", "M", 1700), (2, "b"): _p(2, "b", "M", 1700), (3, "c"): _p(3, "c", "F", 1700)}
    rows = [dict(tree_id_a=1, record_id_a="a", tree_id_b=2, record_id_b="b", fait="BIRT", titre="t", page="p", date="1 JAN 1700"),
            dict(tree_id_a=1, record_id_a="a", tree_id_b=2, record_id_b="b", fait="BAPM", titre="t", page="p", date="1 JAN 1700"),
            dict(tree_id_a=1, record_id_a="a", tree_id_b=3, record_id_b="c", fait="BIRT", titre="t2", page="p", date="1 JAN 1700"),
            dict(tree_id_a=1, record_id_a="a", tree_id_b=2, record_id_b="b", fait="DEAT", titre="t3", page="p", date="ABT 1700")]
    pairs, info = citation_pairs(pd.DataFrame(rows), people)
    assert len(pairs) == 1 and info["dropped_sex_differs"] == 1 and info["rows_with_full_date"] == 3
