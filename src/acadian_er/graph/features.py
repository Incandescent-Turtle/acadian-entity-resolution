"""Attribute features of ONE record (no relatives), as a fixed-size float vector.

Blocks (see `FeatureEncoder.blocks`):
  given    hashed given-name tokens + their character trigrams (dit aliases included)
  surname  hashed character trigrams of the surname tokens
Both name blocks hold one slice per channel in `features.name_channels` (given_dim / surname_dim
each; each slice normalised on its own), so the model learns how much to trust each:
  orig      the names in their original (normalised) spelling
  variant   the library's variant-group keys (Mary -> marie, Thibodeaux -> tibodo)
  phonetic  FONEM codes of the given names and surnames
  sex      one-hot M / F / unknown
  years    for BIRT, BAPM, DEAT, BURI, first MARR: [present, scaled year]
  place    hashed tokens of the birth / baptism place (generic tokens like "nouvelle" skipped)

Relatives' names are deliberately NOT included: everything about the family
reaches the model only through graph edges, so k=0 is truly attribute-only.
Hashing uses CRC32 (stable across runs, unlike Python's `hash`).
"""

from __future__ import annotations

import zlib

import numpy as np

from genealogie_acadienne import Personne, normaliser
from genealogie_acadienne.commun.variantes import cles_nom, cles_noms_famille, cles_prenoms, nom_famille_probable

from ..baselines.phonetic import fonem_code
from ..config import FeatureConfig

YEAR_FACTS = ("BIRT", "BAPM", "DEAT", "BURI", "MARR")

# Generic geography / filler tokens (normalised). On the real data "nouvelle ecosse canada"
# is in most places and would fill the small place hash; specific villages stay as signal.
GENERIC_PLACE_TOKENS = frozenset({
    "nan", "none", "?", "inconnu", "unknown",
    "nouvelle", "ecosse", "nova", "scotia", "ns", "nouveau", "brunswick", "new", "nb",
    "canada", "acadie", "france", "usa", "etats", "unis", "quebec",
    "comte", "county", "co", "province", "paroisse", "parish", "eglise", "church",
    "baptise", "baptisee", "de", "du", "des", "la", "le", "les", "d", "l", "of", "the",
})


def _h(text: str, dim: int) -> int:
    return zlib.crc32(text.encode("utf-8")) % dim


def _trigrams(token: str) -> list[str]:
    padded = f"#{token}#"
    return [padded[i:i + 3] for i in range(max(1, len(padded) - 2))]


def first_marriage_year(p: Personne) -> int | None:
    years = [m["annee"] for m in p.mariages if m.get("annee")]
    return min(years) if years else None


class FeatureEncoder:
    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg
        self.channels = list(cfg.name_channels)
        n = len(self.channels)
        sizes = {"given": n * cfg.given_dim, "surname": n * cfg.surname_dim, "sex": 3,
                 "years": 2 * len(YEAR_FACTS), "place": cfg.place_dim}
        self.blocks: dict[str, slice] = {}
        start = 0
        for name, size in sizes.items():
            self.blocks[name] = slice(start, start + size)
            start += size
        self.dim = start

    def _name_tokens(self, p: Personne, surname: str) -> dict[str, dict[str, list[str]]]:
        """{channel: {"given": tokens, "surname": tokens}}, sorted so hashing is deterministic."""
        nom = cles_nom(p.nom_complet, surname)
        out: dict[str, dict[str, list[str]]] = {}
        for channel in self.channels:
            if channel == "orig":
                given, surn = nom.prenoms, nom.textes_famille
            elif channel == "variant":
                given, surn = cles_prenoms(p.nom_complet, surname), cles_noms_famille(surname, p.nom_complet)
            else:
                given = {fonem_code(t) for t in nom.prenoms}
                surn = {fonem_code(t) for t in nom.textes_famille}
            out[channel] = {"given": sorted(t for t in given if t), "surname": sorted(t for t in surn if t)}
        return out

    def encode(self, p: Personne) -> np.ndarray:
        cfg, b = self.cfg, self.blocks
        v = np.zeros(self.dim, dtype=np.float32)
        surname = nom_famille_probable(p.nom_complet, p.nom_famille)

        tokens = self._name_tokens(p, surname)
        for block, dim in (("given", cfg.given_dim), ("surname", cfg.surname_dim)):
            for c, channel in enumerate(self.channels):
                part = v[b[block]][c * dim:(c + 1) * dim]      # view into v
                for token in tokens[channel][block]:
                    if block == "given":
                        part[_h(f"tok:{channel}:" + token, dim)] += 1.0
                        for g in _trigrams(token):
                            part[_h(f"tri:{channel}:" + g, dim)] += 0.5
                    else:
                        for g in _trigrams(token):
                            part[_h(g if channel == "variant" else f"{channel}:" + g, dim)] += 1.0
                norm = np.linalg.norm(part)
                if norm > 0:
                    part /= norm

        v[b["sex"].start + {"M": 0, "F": 1}.get(p.sexe, 2)] = 1.0

        years = v[b["years"]]
        for i, fact in enumerate(YEAR_FACTS):
            y = first_marriage_year(p) if fact == "MARR" else p.faits.get(fact)
            if y:
                years[2 * i] = 1.0
                years[2 * i + 1] = (y - cfg.year_center) / cfg.year_scale

        place = v[b["place"]]
        for fact in ("BIRT", "BAPM"):
            for token in normaliser(p.lieux.get(fact)).split():
                if token in GENERIC_PLACE_TOKENS:
                    continue
                place[_h(token, cfg.place_dim)] = 1.0
        return v

    def encode_many(self, people: list[Personne]) -> np.ndarray:
        if not people:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.encode(p) for p in people])
