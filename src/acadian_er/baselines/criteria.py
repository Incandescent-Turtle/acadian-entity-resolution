"""Baseline: the old repo's method, through genealogie_acadienne, in two scopes.

Exact-name pooling (`nom_norm` equality, as in `trouver_noms_partages`) then the
number of concordant criteria (`criteres_concordants` over the `comparer` report).

- `criteria_family`: the old method as-is, every metric (birth, baptism, death, burial,
  marriage, parents, children). Marriage compares spouse names; parents and children
  compare relatives' names.
- `criteria_family_variants`: the improved old method (ADR 0014). Same criteria, but relatives
  (spouses, parents, children) count as the same when their names are identical or variants
  (`comparer(..., variantes=True)`, a superset of the exact comparison: graded level of at least
  SOUS_ENSEMBLE, counted once), and the pool bonus goes to candidates whose own name is identical
  or matches at that level (`meme_nom`, no phonetic level) instead of requiring identical
  `nom_norm`. `criteria_own` and `criteria_family` stay exact and unchanged (the existing-system
  baseline).
- `criteria_own`: the same pool bonus, but only the person's own criteria: birth, baptism,
  death, burial. No marriage (spouse names), parents or children (ADR 0007, 0011).
  `periode_estimee` is not used: it estimates a lifespan from marriages and children's
  births, and the library does not count it as a criterion anyway.

Within the shared relaxed-name candidate list, candidates in the query's exact-name pool
rank first; inside and outside the pool, more concordant criteria rank higher.
score = POOL_BONUS * in_pool + n_criteria.
"""

from __future__ import annotations

import numpy as np

from genealogie_acadienne import Personne, criteres_concordants
from genealogie_acadienne.commun.comparaison import METRIQUES, METRIQUES_VARIANTES
from genealogie_acadienne.commun.variantes import NiveauNom, cles_nom, meme_nom
from genealogie_acadienne.commun.voisinage import Cle

POOL_BONUS = 100.0

# Metric names (the `metrique` field of each report) that use only the person's own facts.
OWN_METRICS = ("naissance", "bapteme", "deces", "sepulture")
SCOPES = ("own", "family", "family_variants")


class CriteriaRanker:
    def __init__(self, people: dict[Cle, Personne], scope: str = "family"):
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
        self.name = f"criteria_{scope}"
        self.people = people
        self.variants = scope == "family_variants"
        self._keys: dict[Cle, tuple] = {}
        self.metrics = [f for f in METRIQUES
                        if scope != "own" or f.__name__.removeprefix("comparer_") in OWN_METRICS]

    def n_criteria(self, a: Personne, b: Personne) -> int:
        report = {}
        for fn in self.metrics:
            r = fn(a, b, variantes=True) if self.variants and fn in METRIQUES_VARIANTES else fn(a, b)
            report[r["metrique"]] = r
        return len(criteres_concordants(report))

    def _name_keys(self, key: Cle):
        if key not in self._keys:
            p = self.people[key]
            self._keys[key] = cles_nom(p.nom_complet, p.nom_famille or None)
        return self._keys[key]

    def in_pool(self, query: Cle, cand: Cle) -> bool:
        q, p = self.people[query], self.people[cand]
        if self.variants:
            return bool(q.nom_norm and p.nom_norm) and (
                q.nom_norm == p.nom_norm
                or meme_nom(self._name_keys(query), self._name_keys(cand), NiveauNom.SOUS_ENSEMBLE))
        return bool(q.nom_norm) and q.nom_norm == p.nom_norm

    def score(self, query: Cle, candidates: list[Cle]) -> np.ndarray:
        q = self.people[query]
        scores = []
        for c in candidates:
            p = self.people[c]
            pool = self.in_pool(query, c)
            scores.append(POOL_BONUS * pool + self.n_criteria(q, p))
        return np.array(scores, dtype=float)
