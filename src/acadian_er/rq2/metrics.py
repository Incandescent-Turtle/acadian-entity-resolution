"""RQ2 metrics, per k.

Gold labels: match / not_match (unsure pairs excluded). Predictions: match /
not_match / insufficient / invalid. The positive class is "match":
  precision = TP / predicted match
  recall    = TP / gold match           (insufficient on a gold match is a miss)
  F1
plus decided_rate (share not insufficient/invalid), accuracy_on_decided,
invalid_rate, and faithfulness (share of citations supported; share of replies
with every citation supported).
"""

from __future__ import annotations

import pandas as pd


def verification_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: one per (k, pair) with columns k, gold, verdict, n_cited, n_faithful."""
    out = []
    for k, g in rows.groupby("k"):
        g = g[g["gold"].isin(["match", "not_match"])]
        pred_match = g["verdict"] == "match"
        gold_match = g["gold"] == "match"
        tp = int((pred_match & gold_match).sum())
        precision = tp / int(pred_match.sum()) if pred_match.any() else 0.0
        recall = tp / int(gold_match.sum()) if gold_match.any() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        decided = g["verdict"].isin(["match", "not_match"])
        correct = ((g["verdict"] == g["gold"]) & decided).sum()
        cited = int(g["n_cited"].sum())
        out.append({
            "k": int(k), "n_pairs": len(g), "n_gold_match": int(gold_match.sum()),
            "precision": precision, "recall": recall, "f1": f1,
            "decided_rate": float(decided.mean()) if len(g) else 0.0,
            "accuracy_on_decided": float(correct / decided.sum()) if decided.any() else 0.0,
            "invalid_rate": float((g["verdict"] == "invalid").mean()) if len(g) else 0.0,
            "citation_faithfulness": float(g["n_faithful"].sum() / cited) if cited else float("nan"),
            "fully_faithful_replies": float((g["n_faithful"] == g["n_cited"]).mean()) if len(g) else 0.0,
        })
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
