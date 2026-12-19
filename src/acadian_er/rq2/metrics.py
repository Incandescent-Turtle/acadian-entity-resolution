"""RQ2 metrics, per k.

Gold labels: match / not_match (unsure pairs excluded). Predictions: match /
not_match / insufficient / invalid. The positive class is "match":
  precision = TP / predicted match
  recall    = TP / gold match           (insufficient on a gold match is a miss)
  F1
plus decided_rate (share not insufficient/invalid), accuracy_on_decided,
invalid_rate (final, after the retries), first_attempt_invalid_rate, n_retried, and faithfulness (share of citations supported; share of replies
with every citation supported). Rows with verdict "overflow" (prompt did not fit the context
window) are excluded from all of these and counted in `n_overflow`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Rows with this verdict (the prompt did not fit the context window, so the model never answered)
# are left out of every per-k metric and only counted in `n_overflow`.
OVERFLOW = "overflow"

# Analysis groups, by pair source; None = every source. See docs/RQ2.md "Analysis plan":
# the headline uses only sources chosen without family information.
GROUPS: dict[str, tuple[str, ...] | None] = {
    "headline": ("shared_citation", "tfidf_names_differ", "random_same_surname"),
    "family_informed": ("old_method", "same_name_year_diff_parents", "tfidf_family_only"),
    # batch 2 (ADR 0019): alone, then pooled with the batch-1 headline sources
    "batch2": ("b2_shared_citation", "b2_same_name_year", "b2_same_marriage_date"),
    "pooled_main": ("shared_citation", "tfidf_names_differ", "random_same_surname",
                    "b2_shared_citation", "b2_same_name_year", "b2_same_marriage_date"),
    "all": None,
}

_METRIC_COLUMNS = ["k", "n_pairs", "n_overflow", "n_gold_match", "precision", "recall", "f1",
                   "decided_rate", "accuracy_on_decided", "invalid_rate",
                   "citation_faithfulness", "fully_faithful_replies",
                   "first_attempt_invalid_rate", "n_retried"]


def _metrics(g: pd.DataFrame) -> dict:
    """Metrics of one set of rows (one k, gold in match / not_match); overflow rows are counted
    in `n_overflow` and dropped before anything else."""
    n_overflow = int((g["verdict"] == OVERFLOW).sum())
    g = g[g["verdict"] != OVERFLOW]
    pred_match = g["verdict"] == "match"
    gold_match = g["gold"] == "match"
    tp = int((pred_match & gold_match).sum())
    precision = tp / int(pred_match.sum()) if pred_match.any() else 0.0
    recall = tp / int(gold_match.sum()) if gold_match.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    decided = g["verdict"].isin(["match", "not_match"])
    correct = ((g["verdict"] == g["gold"]) & decided).sum()
    cited = int(g["n_cited"].sum())
    # first attempt before any retry; rows without `verdict_attempt1` (older runs) count as final
    first = g["verdict_attempt1"].fillna(g["verdict"]) if "verdict_attempt1" in g else g["verdict"]
    n_retried = int((g["attempts"] > 1).sum()) if "attempts" in g else 0
    return {
        "n_pairs": len(g), "n_overflow": n_overflow, "n_gold_match": int(gold_match.sum()),
        "precision": precision, "recall": recall, "f1": f1,
        "decided_rate": float(decided.mean()) if len(g) else 0.0,
        "accuracy_on_decided": float(correct / decided.sum()) if decided.any() else 0.0,
        "invalid_rate": float((g["verdict"] == "invalid").mean()) if len(g) else 0.0,
        "citation_faithfulness": float(g["n_faithful"].sum() / cited) if cited else float("nan"),
        "fully_faithful_replies": float((g["n_faithful"] == g["n_cited"]).mean()) if len(g) else 0.0,
        "first_attempt_invalid_rate": float((first == "invalid").mean()) if len(g) else 0.0,
        "n_retried": n_retried,
    }


def verification_metrics(rows: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """rows: one per (k, pair) with columns k, gold, verdict, n_cited, n_faithful.

    One output row per k, or per (`by` columns, k) when `by` is given. `unsure` pairs are left
    out; `overflow` rows are left out of every metric and counted in `n_overflow`."""
    by = list(by or [])
    rows = rows[rows["gold"].isin(["match", "not_match"])]
    out = []
    for key, g in rows.groupby([*by, "k"], dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        out.append({**dict(zip(by, key[:-1])), "k": int(key[-1]), **_metrics(g)})
    cols = [*by, *_METRIC_COLUMNS]
    return pd.DataFrame(out, columns=cols)


_VERDICTS = ["match", "not_match", "insufficient", "invalid", OVERFLOW]


def unsure_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Exploratory: verdict counts and shares of the gold-`unsure` rows, per (source, k) plus an
    `all` source row per k. No ground truth, so nothing here is a score."""
    u = rows[rows["gold"] == "unsure"]
    out = []
    for label, part in [(s, u[u["source"] == s]) for s in sorted(u["source"].dropna().unique())] + [("all", u)]:
        for k, g in part.groupby("k"):
            row = {"source": label, "k": int(k), "n": len(g)}
            for v in _VERDICTS:
                row[f"n_{v}"] = int((g["verdict"] == v).sum())
            for v in _VERDICTS:
                row[f"share_{v}"] = row[f"n_{v}"] / len(g)
            out.append(row)
    cols = ["source", "k", "n", *[f"n_{v}" for v in _VERDICTS], *[f"share_{v}" for v in _VERDICTS]]
    out.sort(key=lambda r: (r["source"] == "all", r["source"], r["k"]))
    return pd.DataFrame(out, columns=cols)


def unsure_by_k(rows: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    """Exploratory: one row per gold-`unsure` pair with its verdict at each k, and `changes_with_k`
    (the verdicts, ignoring invalid / overflow, are not all equal). Keys and verdicts only."""
    u = rows[rows["gold"] == "unsure"]
    wide = u.pivot_table(index=["pair_id", "source"], columns="k", values="verdict", aggfunc="first")
    wide = wide.reindex(columns=list(ks)).reset_index()
    wide.columns = ["pair_id", "source", *[int(k) for k in ks]]
    def changes(r):
        vals = {r[k] for k in ks if isinstance(r[k], str) and r[k] not in ("invalid", OVERFLOW)}
        return len(vals) > 1
    wide["changes_with_k"] = [changes(r) for _, r in wide.iterrows()]
    return wide.rename(columns={k: str(k) for k in ks})


def active_groups(rows: pd.DataFrame, groups: dict[str, tuple[str, ...] | None] = GROUPS
                  ) -> dict[str, tuple[str, ...] | None]:
    """The groups that have pairs in `rows`; `pooled_main` only when batch-2 pairs are present
    (without them it would repeat `headline`)."""
    has = lambda g: groups[g] is None or rows["source"].isin(groups[g]).any()
    return {g: v for g, v in groups.items()
            if has(g) and (g != "pooled_main" or ("batch2" in groups and has("batch2")))}


def group_rows(rows: pd.DataFrame, groups: dict[str, tuple[str, ...] | None] = GROUPS) -> pd.DataFrame:
    """`rows` stacked once per group in `groups`, with a `group` column (a row appears in every
    group whose sources include its `source`)."""
    parts = []
    for name, srcs in groups.items():
        part = rows if srcs is None else rows[rows["source"].isin(srcs)]
        parts.append(part.assign(group=name))
    return pd.concat(parts, ignore_index=True)


def _stats(pm: np.ndarray, gm: np.ndarray, dec: np.ndarray, cor: np.ndarray) -> dict[str, np.ndarray]:
    """precision, recall, f1, accuracy_on_decided from per-resample sums (axis -1 summed).
    Recall / F1 are NaN with no gold match, accuracy with no decided pair; precision is 0.0 with
    no predicted match, as in `verification_metrics`."""
    tp, npred, ngold = (pm & gm).sum(-1), pm.sum(-1), gm.sum(-1)
    ndec = dec.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(npred > 0, tp / npred, 0.0)
        recall = np.where(ngold > 0, tp / ngold, np.nan)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall),
                      np.where(ngold > 0, 0.0, np.nan))
        accuracy = np.where(ndec > 0, cor.sum(-1) / ndec, np.nan)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy_on_decided": accuracy}


def paired_bootstrap(rows: pd.DataFrame, group_name: str, k_a: int = 0, k_b: int = 2,
                     n_resamples: int = 2000, seed: int = 0,
                     groups: dict[str, tuple[str, ...] | None] = GROUPS) -> pd.DataFrame:
    """Paired bootstrap of the metric difference (k_b minus k_a) over the pairs of one group.

    Only complete cases: pairs with a scored row (gold match / not_match, verdict not
    `overflow`) at BOTH k. Pairs are resampled with replacement, the same resample for both k.
    One row per metric (precision, recall, f1, accuracy_on_decided): value at each k, difference,
    95% percentile CI (`np.nanpercentile`; a statistic that is undefined in a resample is NaN
    there), plus n_pairs (complete), n_gold_match, n_incomplete (pairs of the group with a scored
    row at only one k) and n_resamples."""
    srcs = groups[group_name]
    r = rows[rows["gold"].isin(["match", "not_match"]) & (rows["verdict"] != OVERFLOW)]
    if srcs is not None:
        r = r[r["source"].isin(srcs)]
    ra, rb = (r[r["k"] == k].drop_duplicates("pair_id").set_index("pair_id") for k in (k_a, k_b))
    both = ra.index.intersection(rb.index).sort_values()
    n_incomplete = len(ra.index.union(rb.index)) - len(both)
    ra, rb = ra.loc[both], rb.loc[both]

    def arrays(d):
        v = d["verdict"].to_numpy()
        return (v == "match", (d["gold"] == "match").to_numpy(),
                np.isin(v, ["match", "not_match"]), v == d["gold"].to_numpy())

    a, b = arrays(ra), arrays(rb)
    n = len(both)
    point_a = _stats(*(x[None] for x in a))
    point_b = _stats(*(x[None] for x in b))
    if n:
        idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
        boot_a = _stats(*(x[idx] for x in a))
        boot_b = _stats(*(x[idx] for x in b))
    out = []
    for m in ("precision", "recall", "f1", "accuracy_on_decided"):
        row = {"group": group_name, "k_a": k_a, "k_b": k_b, "metric": m,
               "value_a": float(point_a[m][0]), "value_b": float(point_b[m][0]),
               "diff": float(point_b[m][0] - point_a[m][0]), "ci_low": float("nan"),
               "ci_high": float("nan")}
        if n and n_resamples:
            d = boot_b[m] - boot_a[m]
            if not np.isnan(d).all():
                row["ci_low"], row["ci_high"] = (float(x) for x in np.nanpercentile(d, [2.5, 97.5]))
        out.append({**row, "n_pairs": n, "n_gold_match": int(a[1].sum()),
                    "n_incomplete": n_incomplete, "n_resamples": n_resamples})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------
# Context needed to decide: smallest k whose verdict is right, set against the retrieval profile
# ---------------------------------------------------------------------------------------------

def read_responses(path) -> list[dict]:
    """Records of a `responses.jsonl` (one JSON object per line)."""
    import json
    from pathlib import Path

    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def min_correct_k(responses: dict[str, list[dict]]) -> pd.DataFrame:
    """Per (model, pair): the smallest k whose verdict equals the hand label, or None.

    `responses`: model name -> records in the `responses.jsonl` format (pair_id, k, gold,
    verdict). Pairs with an `unsure` (or missing) gold label are left out; `insufficient`,
    `invalid` and a wrong verdict are all "not correct". Columns: model, pair_id, gold,
    min_correct_k (nullable Int64), ks_tried."""
    rows = []
    for model, records in responses.items():
        by_pair: dict[str, list[dict]] = {}
        for r in records:
            by_pair.setdefault(r["pair_id"], []).append(r)
        for pair_id, rs in by_pair.items():
            gold = rs[0]["gold"]
            if gold not in ("match", "not_match"):
                continue
            right = sorted(int(r["k"]) for r in rs if r["verdict"] == gold)
            rows.append({"model": model, "pair_id": pair_id, "gold": gold,
                         "min_correct_k": right[0] if right else None,
                         "ks_tried": ",".join(str(k) for k in sorted({int(r["k"]) for r in rs}))})
    out = pd.DataFrame(rows, columns=["model", "pair_id", "gold", "min_correct_k", "ks_tried"])
    out["min_correct_k"] = out["min_correct_k"].astype("Int64")
    return out


def found_vs_min_k(min_k: pd.DataFrame, profile_summary: pd.DataFrame, by: str = "model") -> pd.DataFrame:
    """Cross-tab of `found_without_family` x `min_correct_k` (counts of pairs).

    `min_k`: output of `min_correct_k`; `profile_summary`: the per-pair profile summary (needs
    pair_id, found_without_family, source). `by`: "model" or "source" (one block of rows per
    value). Rows: (by, found_without_family); columns: each k seen, then "none" (no k was right).
    Pairs absent from the profile are dropped."""
    cols = ["pair_id", "found_without_family", "source"]
    df = min_k.merge(profile_summary[cols], on="pair_id", how="inner")
    df["min_correct_k"] = df["min_correct_k"].map(lambda v: "none" if pd.isna(v) else str(int(v)))
    ks = sorted({c for c in df["min_correct_k"] if c != "none"}, key=int)
    columns = ks + ["none"]
    if df.empty:
        return pd.DataFrame(columns=[by, "found_without_family", *columns])
    tab = pd.crosstab([df[by], df["found_without_family"]], df["min_correct_k"])
    tab = tab.reindex(columns=columns, fill_value=0)
    return tab.reset_index()
