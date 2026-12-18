import numpy as np
import pandas as pd

from genealogie_acadienne.commun.voisinage import indexer

from acadian_er.baselines import EmbeddingRanker, CriteriaRanker, TfidfEncoder, record_text
from acadian_er.evaluation import rank_of_target, summarise


def test_record_text_is_attribute_only(population):
    p = next(p for p in population if p.parents and p.faits.get("BIRT"))
    text = record_text(p)
    assert p.nom_complet in text and str(p.faits["BIRT"]) in text
    assert not any(x["nom"] in text for x in p.parents if x["nom"] and x["nom"] != p.nom_complet)


def test_rankers_prefer_identical_record(population):
    people = indexer(population)
    keys = sorted(people)
    q, cands = keys[0], keys[:15]
    for ranker in (CriteriaRanker(people), EmbeddingRanker(TfidfEncoder(), people, cands)):
        scores = ranker.score(q, cands)
        assert scores.shape == (15,) and scores[0] == scores.max()


def test_rank_ties_and_missing():
    cands = [(1, "a"), (1, "b"), (1, "c")]
    assert rank_of_target(np.array([0.9, 0.5, 0.1]), cands, (1, "b"), (9, "q")) == 2
    tied = [rank_of_target(np.array([1.0, 1.0, 1.0]), cands, (1, "b"), (9, "q"), seed=s) for s in range(20)]
    assert set(tied) <= {1, 2, 3} and len(set(tied)) > 1          # ties broken by seed, not order
    assert rank_of_target(np.array([1.0]), [(1, "a")], (1, "z"), (9, "q")) is None


def test_summarise():
    rows = pd.DataFrame({"method": ["m"] * 4, "tier": ["t1", "t1", "t2", "t2"],
                         "rank": pd.array([1, 6, None, 11], dtype="Float64"),
                         "n_candidates": [10, 10, 10, 12]})
    s = summarise(rows, [5, 10]).set_index("tier")
    assert s.loc["t1", "recall@5"] == 0.5 and s.loc["t1", "recall@10"] == 1.0
    assert s.loc["t1", "mrr"] == (1 + 1 / 6) / 2
    assert s.loc["t2", "candidate_recall"] == 0.5 and s.loc["t2", "mrr"] == (1 / 11) / 2
    assert s.loc["all", "n_queries"] == 4


def _person(pid: str, parents: list[str]):
    from genealogie_acadienne import Personne, normaliser
    return Personne(tree_id=1, person_id=pid, nom_complet="Jean Doucet", nom_norm=normaliser("Jean Doucet"),
                    sexe="M", faits={"BIRT": 1700, "DEAT": 1770},
                    parents=[{"nom": n, "nom_norm": normaliser(n), "naissance": None} for n in parents])


def test_criteria_own_ignores_relatives_criteria_family_does_not():
    from acadian_er.baselines import CriteriaRanker
    query = _person("q", ["Pierre Doucet", "Marie Leblanc"])
    same_parents = _person("a", ["Pierre Doucet", "Marie Leblanc"])
    other_parents = _person("b", ["Paul Comeau", "Anne Gaudet"])      # differs only in parents' names
    people = {(1, p.person_id): p for p in (query, same_parents, other_parents)}
    cands = [(1, "a"), (1, "b")]
    own = CriteriaRanker(people, "own").score((1, "q"), cands)
    family = CriteriaRanker(people, "family").score((1, "q"), cands)
    assert own[0] == own[1] == 100.0 + 2          # pool bonus + birth + death
    assert family[0] == family[1] + 1             # the shared parents add one criterion
    assert CriteriaRanker(people, "own").name == "criteria_own"


def test_tfidf_family_text_has_relatives_and_ranking_differs_only_with_family():
    from acadian_er.baselines import record_text_family
    from genealogie_acadienne import Personne, normaliser

    def person(pid, parents, spouses=(), children=()):
        rel = lambda ns: [{"nom": n, "nom_norm": normaliser(n), "naissance": None} for n in ns]  # noqa: E731
        return Personne(tree_id=1, person_id=pid, nom_complet="Jean Doucet", nom_norm=normaliser("Jean Doucet"),
                        sexe="M", faits={"BIRT": 1700}, parents=rel(parents), conjoints=rel(spouses),
                        enfants=rel(children))

    q = person("q", ["Pierre Doucet", "Marie Leblanc"], ["Anne Gaudet"], ["Luc Doucet"])
    text = record_text_family(q)
    assert text.startswith(record_text(q))
    assert "parents: Pierre Doucet; Marie Leblanc | spouses: Anne Gaudet | children: Luc Doucet" in text
    assert record_text_family(person("x", [])) == record_text(person("x", []))
    same = person("a", ["Pierre Doucet", "Marie Leblanc"], ["Anne Gaudet"], ["Luc Doucet"])
    other = person("b", ["Xavier Zzyzx", "Quentin Qwerty"], ["Wanda Wxyz"], ["Ulrich Uvw"])
    people = {(1, p.person_id): p for p in (q, same, other)}
    keys, cands = sorted(people), [(1, "a"), (1, "b")]
    plain = EmbeddingRanker(TfidfEncoder(), people, keys).score((1, "q"), cands)
    fam = EmbeddingRanker(TfidfEncoder(), people, keys, text_fn=record_text_family,
                          name="tfidf_family").score((1, "q"), cands)
    assert plain[0] == plain[1]                  # own facts identical: tfidf cannot separate them
    assert fam[0] > fam[1]
    assert EmbeddingRanker(TfidfEncoder(), people, keys, name="tfidf_family").name == "tfidf_family"


def test_criteria_family_variants_uses_variants_for_relatives_and_pool():
    from acadian_er.baselines import CriteriaRanker
    from genealogie_acadienne import Personne, normaliser

    def person(pid, name, parents):
        return Personne(tree_id=1, person_id=pid, nom_complet=name, nom_norm=normaliser(name), sexe="M",
                        faits={"BIRT": 1700},
                        parents=[{"nom": n, "nom_norm": normaliser(n), "naissance": None} for n in parents])

    query = person("q", "Jean Doucet", ["J. Ernest Arseneau", "Elizabeth Gaudet"])
    variant = person("a", "Jean Doucette", ["Ernest Arseneau", "Elise Gaudet"])   # name + parents are variants
    other = person("b", "Jean Doucet", ["Marie Anne Comeau", "Paul Gaudet"])      # exact name, other parents
    people = {(1, p.person_id): p for p in (query, variant, other)}
    cands = [(1, "a"), (1, "b")]
    old = CriteriaRanker(people, "family").score((1, "q"), cands)
    new = CriteriaRanker(people, "family_variants").score((1, "q"), cands)
    assert CriteriaRanker(people, "family_variants").name == "criteria_family_variants"
    assert list(old) == [1.0, 101.0]               # variant: no pool bonus, parents not counted
    assert list(new) == [102.0, 101.0]             # variant: pool bonus + birth + parents
    # a candidate whose parents differ is not penalised beyond missing the criterion
    assert new[1] == old[1]
