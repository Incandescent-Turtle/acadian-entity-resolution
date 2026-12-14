import pytest

from genealogie_acadienne import Personne, normaliser

from acadian_er.baselines import PHONETIC_ENCODERS, PhoneticRanker
from acadian_er.baselines.phonetic import ENCODERS, name_codes
from acadian_er.experiments.rq1 import make_ranker


def person(pid: str, full: str, given: str, surname: str, sexe: str = "F") -> Personne:
    return Personne(tree_id=1, person_id=pid, nom_complet=full, nom_norm=normaliser(full), sexe=sexe,
                    faits={}, prenoms=given, nom_famille=surname)


def test_soundex_known_codes():
    soundex = ENCODERS["soundex"]
    assert soundex("robert") == {"R163"} and soundex("rupert") == {"R163"}
    assert soundex("doucet") == {"D230"}
    assert soundex("josephphilippe") == {"J211"}        # H separates same-coded letters (as WebTrees)


def test_daitch_mokotoff_gives_alternatives():
    assert ENCODERS["daitch_mokotoff"]("doucet") == {"353000", "343000"}


@pytest.mark.parametrize("a, b", [("comeau", "comeaux"), ("thibodeau", "thibodeaux"),
                                  ("arsenault", "arseneau"), ("leblanc", "le blanc")])
def test_fonem_merges_acadian_spelling_variants(a, b):
    assert ENCODERS["fonem"](a) == ENCODERS["fonem"](b)


def test_known_misses():
    # FONEM keeps a final T (Boudrot is not merged with Boudreau); Soundex keeps the X of Comeaux
    assert not ENCODERS["fonem"]("boudreau") & ENCODERS["fonem"]("boudrot")
    assert not ENCODERS["soundex"]("comeau") & ENCODERS["soundex"]("comeaux")


def test_double_metaphone_uses_both_codes():
    assert len(ENCODERS["double_metaphone"]("thibodeau")) == 2


def test_name_codes_use_dit_alias_as_surname():
    p = person("I1", "Jean Doucet dit Laverdure", "Jean", "Doucet", "M")
    surn, givn = name_codes(p, ENCODERS["soundex"])
    assert {"D230", "L163"} <= surn and "J500" in givn


VARIANTS = {"soundex": ("Landrie", "Landry"), "daitch_mokotoff": ("Landrie", "Landry"),
            "fonem": ("Comeau", "Comeaux"), "double_metaphone": ("Comeau", "Comeaux")}


@pytest.mark.parametrize("method", sorted(PHONETIC_ENCODERS))
def test_ranker_prefers_spelling_variant_and_is_deterministic(method):
    s1, s2 = VARIANTS[method]
    people = {(1, p.person_id): p for p in [
        person("q", f"Marie Louise {s1}", "Marie Louise", s1),
        person("a", f"Marie {s2}", "Marie", s2),                    # surname variant, shared given name
        person("b", "Marie Gaudet", "Marie", "Gaudet"),              # other surname
        person("c", f"Louise {s2}", "Louise", s2),
    ]}
    ranker = make_ranker(method, None, list(people.values()), [])  # type: ignore[arg-type]
    assert isinstance(ranker, PhoneticRanker) and ranker.name == method
    cands = [(1, "a"), (1, "b"), (1, "c")]
    scores = ranker.score((1, "q"), cands)
    assert scores[0] > 1.0 > scores[1] and scores[2] > 1.0         # surname match adds 1; no match: Jaccard only
    assert (scores == ranker.score((1, "q"), cands)).all()


def test_unknown_encoder_is_an_error():
    with pytest.raises(ValueError):
        PhoneticRanker("nope", {})
