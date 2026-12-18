"""Baseline: the old repo's method, through genealogie_acadienne, in two scopes.

Exact-name pooling (`nom_norm` equality, as in `trouver_noms_partages`) then the
number of concordant criteria (`criteres_concordants` over the `comparer` report).

- `criteria_family`: the old method as-is, every metric (birth, baptism, death, burial,
  marriage, parents, children). Marriage compares spouse names; parents and children
  compare relatives' names.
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
from genealogie_acadienne.commun.comparaison import METRIQUES
from genealogie_acadienne.commun.voisinage import Cle

POOL_BONUS = 100.0

# Metric names (the `metrique` field of each report) that use only the person's own facts.
OWN_METRICS = ("naissance", "bapteme", "deces", "sepulture")
SCOPES = ("own", "family")


class CriteriaRanker:
    def __init__(self, people: dict[Cle, Personne], scope: str = "family"):
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
        self.name = f"criteria_{scope}"
        self.people = people
        self.metrics = [f for f in METRIQUES
                        if scope == "family" or f.__name__.removeprefix("comparer_") in OWN_METRICS]

    def n_criteria(self, a: Personne, b: Personne) -> int:
        report = {}
        for fn in self.metrics:
            r = fn(a, b)
            report[r["metrique"]] = r
        return len(criteres_concordants(report))

    def score(self, query: Cle, candidates: list[Cle]) -> np.ndarray:
        q = self.people[query]
        scores = []
        for c in candidates:
            p = self.people[c]
            pool = bool(q.nom_norm) and q.nom_norm == p.nom_norm
            scores.append(POOL_BONUS * pool + self.n_criteria(q, p))
        return np.array(scores, dtype=float)
