"""Baseline: phonetic name codes of a single record (attribute-only, own name only).

Codes are computed here with `abydos` on the library's normalised names (lower case,
no accents), never read from the stored WebTrees columns (cloned or perturbed records
have none). Four encoders, each mapping ONE word to a set of codes:

  soundex            American Soundex, as WebTrees' `n_soundex_*_std` (see ADR 0010)
  daitch_mokotoff    Daitch-Mokotoff (several codes per word)
  fonem              FONEM, a phonetic code made for French names
  double_metaphone   primary and alternate codes

Name units mirror the library's blocking keys (`commun.candidats.cles_blocage`): the
surname and each "dit" alias count as surnames, so "Jean Doucet dit Laverdure" has the
surname codes of Doucet and of Laverdure. A multi-word surname is encoded as one word
(Le Blanc = LeBlanc). Given names are the library's `tokens_prenoms`.

score = 1.0 * [the two share at least one surname code] + Jaccard(given-name codes)

so a surname match always outranks any given-name overlap alone; ties are broken by the
evaluation (ADR 0006).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np

from abydos.phonetic import FONEM, DaitchMokotoff, DoubleMetaphone, Soundex
from genealogie_acadienne import Personne, alias_dit, normaliser, tokens_prenoms
from genealogie_acadienne.commun.variantes import nom_famille_probable
from genealogie_acadienne.commun.voisinage import Cle

Encoder = Callable[[str], frozenset[str]]

_soundex = Soundex(var="special")      # "special": H and W separate same-coded letters, as in WebTrees
_dm = DaitchMokotoff()
_fonem = FONEM()
_metaphone = DoubleMetaphone()


def _clean(codes) -> frozenset[str]:
    return frozenset(c for c in codes if c)


ENCODERS: dict[str, Encoder] = {
    "soundex": lambda w: _clean([_soundex.encode(w)]),
    "daitch_mokotoff": lambda w: _clean(_dm.encode(w)),
    "fonem": lambda w: _clean([_fonem.encode(w)]),
    "double_metaphone": lambda w: _clean(_metaphone.encode(w)),
}


@lru_cache(maxsize=None)
def fonem_code(word: str) -> str:
    """FONEM code of one normalised word ("" when it has none): the `phonetique` argument the
    library's graded name comparison and variant-aware candidate index expect (ADR 0010)."""
    return _fonem.encode(word) or ""


def surname_words(p: Personne) -> list[str]:
    """Normalised surname units: the surname and each dit alias (also under alternative names)."""
    units: list[str] = []
    for nom in [p.nom_complet, *p.noms_alternatifs]:
        famille = nom_famille_probable(nom, p.nom_famille if nom == p.nom_complet else "")
        units += [normaliser(famille), *alias_dit(nom)]
    return [u.replace(" ", "") for u in dict.fromkeys(units) if u]


def given_words(p: Personne) -> list[str]:
    """Normalised given names and dit aliases, as the library blocking uses them."""
    words: set[str] = set()
    for nom in [p.nom_complet, *p.noms_alternatifs]:
        famille = nom_famille_probable(nom, p.nom_famille if nom == p.nom_complet else "")
        words |= tokens_prenoms(nom, famille)
    return sorted(words)


def name_codes(p: Personne, encode: Encoder) -> tuple[frozenset[str], frozenset[str]]:
    """(surname codes, given-name codes) of a person."""
    surn = frozenset().union(*(encode(w) for w in surname_words(p)))
    givn = frozenset().union(*(encode(w) for w in given_words(p)))
    return surn, givn


def phonetic_score(a: tuple[frozenset[str], frozenset[str]], b: tuple[frozenset[str], frozenset[str]]) -> float:
    surname = float(bool(a[0] & b[0]))
    union = a[1] | b[1]
    return surname + (len(a[1] & b[1]) / len(union) if union else 0.0)


class PhoneticRanker:
    def __init__(self, encoder: str, people: dict[Cle, Personne]):
        if encoder not in ENCODERS:
            raise ValueError(f"unknown phonetic encoder {encoder!r} (choose from {', '.join(ENCODERS)})")
        self.name = encoder
        self.people = people
        self._encode = ENCODERS[encoder]
        self._codes: dict[Cle, tuple[frozenset[str], frozenset[str]]] = {}

    def codes(self, key: Cle) -> tuple[frozenset[str], frozenset[str]]:
        if key not in self._codes:
            self._codes[key] = name_codes(self.people[key], self._encode)
        return self._codes[key]

    def score(self, query: Cle, candidates: list[Cle]) -> np.ndarray:
        q = self.codes(query)
        return np.array([phonetic_score(q, self.codes(c)) for c in candidates], dtype=float)
