"""Exact rank of the true duplicate among the WHOLE population (no blocking).

`rank_in_row` gives the same rank as sorting every score, without sorting: the number of
candidates that score strictly higher, plus the tied ones that win the seeded hash tie-break
(`metrics._tiebreak`, so ties are never decided by list order). `summarise_unblocked` puts the
unblocked and the blocked rank of each query side by side.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from genealogie_acadienne.commun.voisinage import Cle

from .metrics import _tiebreak


def rank_in_row(scores: np.ndarray, keys: list[Cle], target_pos: int, query: Cle, seed: int = 0,
                excluded: np.ndarray | None = None) -> int:
    """1-based rank of keys[target_pos]. `excluded`: boolean mask of keys that cannot compete
    (the query itself); the target must not be excluded."""
    st = scores[target_pos]
    live = np.ones(len(scores), dtype=bool) if excluded is None else ~excluded
    live[target_pos] = False
    better = int(np.count_nonzero((scores > st) & live))
    tied = np.flatnonzero((scores == st) & live)
    if len(tied):
        tb = _tiebreak(seed, query, keys[target_pos])
        better += sum(_tiebreak(seed, query, keys[i]) > tb for i in tied)
    return better + 1


def summarise_unblocked(rows: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    """rows: per (method, query) with `rank` (whole population), `rank_blocked` (None when the
    target is not in the candidate list) and `blocking_missed` (bool). One row per (method, tier)
    plus 'all'. `found_when_blocking_missed@K`: targets absent from the candidate list that the
    unblocked search puts in the top K."""
    out = []
    groups = list(rows.groupby(["method", "tier"], sort=False))
    groups += [((m, "all"), g) for m, g in rows.groupby("method", sort=False)]
    for (method, tier), g in groups:
        rec = {"method": method, "tier": tier, "n_queries": len(g),
               "n_blocking_missed": int(g["blocking_missed"].sum())}
        for label, col in (("", "rank"), ("blocked_", "rank_blocked")):
            r = g[col].astype(float)
            ok = r.notna()
            for k in ks:
                rec[f"{label}recall@{k}"] = float(((r <= k) & ok).mean())
            rec[f"{label}mrr"] = float(np.where(ok, 1.0 / r.where(ok, 1.0), 0.0).mean())
        r, missed = g["rank"].astype(float), g["blocking_missed"]
        for k in ks:
            rec[f"found_when_blocking_missed@{k}"] = int(((r <= k) & missed).sum())
        out.append(rec)
    return pd.DataFrame(out)
