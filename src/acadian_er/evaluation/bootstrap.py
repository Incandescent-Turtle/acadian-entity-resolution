"""Bootstrap confidence intervals for the retrieval metrics.

Queries are resampled with replacement inside each tier (and over all tiers for
the 'all' row). One resample is shared by every method, so the differences
between two methods are paired: each replicate subtracts the two methods'
metric on the same resampled queries. Intervals are 95% percentile intervals.
The RNG is seeded from (seed, tier), so the same per_query table always gives
the same intervals.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

# (a, b): the difference reported is a - b, on MRR.
PAIRED_COMPARISONS = [
    ("rgcn_k1", "rgcn_k0"), ("rgcn_k2", "rgcn_k0"), ("rgcn_k2", "rgcn_k1"),
    ("tfidf", "rgcn_k2"), ("tfidf", "tfidf_family"), ("sentence_transformer", "rgcn_k2"),
    ("criteria_family", "criteria_own"), ("criteria_own", "rgcn_k0"), ("criteria_family", "rgcn_k2"),
    ("rgcn_k3", "rgcn_k0"), ("rgcn_k2", "rgcn_k3"),    # added with k=3 (ADR 0013); appended so old rows are unchanged
    ("criteria_family_variants", "criteria_family"),    # ADR 0014
]
_KEY = ["query_tree", "query_id", "target_tree", "target_id"]


def _metric_matrices(g: pd.DataFrame, ks: list[int]) -> tuple[list[str], dict[str, np.ndarray]]:
    """Per-query metric values: {metric: array (n_methods, n_queries)}.
    A query is identified by (tier, query, target); repeats are numbered."""
    g = g.assign(rank=g["rank"].astype(float))
    g["_n"] = g.groupby(["method", "tier", *_KEY]).cumcount()
    methods = list(g["method"].drop_duplicates())
    rank = g.pivot(index=["tier", *_KEY, "_n"], columns="method", values="rank")[methods]
    if rank.shape[0] != len(g) // len(methods):
        raise ValueError("methods do not rank the same queries")
    r = rank.to_numpy().T                                   # (methods, queries)
    found = ~np.isnan(r)
    out = {"mrr": np.where(found, 1.0 / np.where(found, r, 1.0), 0.0)}
    for k in ks:
        out[f"recall@{k}"] = (found & (np.where(found, r, np.inf) <= k)).astype(float)
    return methods, out


def _percentile_ci(x: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def bootstrap_tables(per_query: pd.DataFrame, ks: list[int], n_resamples: int = 2000,
                     seed: int = 0, level: float = 0.95,
                     comparisons: list[tuple[str, str]] | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (ci, paired).

    ci: one row per (method, tier, metric): estimate, lo, hi.
    paired: one row per (comparison, tier): MRR difference a - b, lo, hi,
    `excludes_zero`. Comparisons whose methods are not both present are skipped.
    """
    comparisons = PAIRED_COMPARISONS if comparisons is None else comparisons
    ci_rows, paired_rows = [], []
    tiers = list(per_query["tier"].drop_duplicates()) + ["all"]
    for tier in tiers:
        g = per_query if tier == "all" else per_query[per_query["tier"] == tier]
        methods, mats = _metric_matrices(g, ks)
        n = next(iter(mats.values())).shape[1]
        rng = np.random.default_rng([seed, zlib.crc32(tier.encode())])
        idx = rng.integers(0, n, size=(n_resamples, n))
        means = {m: v[:, idx].mean(axis=2) for m, v in mats.items()}   # (methods, B)
        for metric, v in mats.items():
            for i, method in enumerate(methods):
                lo, hi = _percentile_ci(means[metric][i], level)
                ci_rows.append({"method": method, "tier": tier, "metric": metric,
                                "estimate": float(v[i].mean()), "lo": lo, "hi": hi})
        pos = {m: i for i, m in enumerate(methods)}
        for a, b in comparisons:
            if a not in pos or b not in pos:
                continue
            d = means["mrr"][pos[a]] - means["mrr"][pos[b]]
            lo, hi = _percentile_ci(d, level)
            est = float(mats["mrr"][pos[a]].mean() - mats["mrr"][pos[b]].mean())
            paired_rows.append({"a": a, "b": b, "tier": tier, "mrr_diff": est, "lo": lo,
                                "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(ci_rows), pd.DataFrame(paired_rows)
