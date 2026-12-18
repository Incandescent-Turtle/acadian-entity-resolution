"""Failure cases of an RQ1 run, from its per_query.csv (no data, no retraining).

    uv run python scripts/rq1_failures.py --config configs/rq1_webtrees.yaml [--top 25]

Writes results/<name>/rq1/failures.md (gitignored): per tier the queries where
rgcn_k2 ranks the target worse than rgcn_k0 and vice versa, and where every
method has rank > 10 (or no candidate), plus a summary by perturbation type.
Only tree id / xref and the perturbation description are printed, not records.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acadian_er.config import load_config  # noqa: E402
from acadian_er.evaluation.report import markdown_table  # noqa: E402

KEY = ["tier", "query_tree", "query_id", "target_tree", "target_id"]


def perturbation_type(tier: str, p: str) -> str:
    """Coarse class of a perturbation string, per tier."""
    if tier == "t1_name":
        if "used as surname" in p:
            return "dit name as surname"
        if p.startswith("dropped first given name"):
            return "dropped first given name"
        if "used as given name" in p:
            return "dit name as given name"
        if p.startswith("given-name variant"):
            return "given-name variant"
    if tier == "t2_dates":
        n_rem = p.count("removed")
        n_shift = len(re.findall(r"[+-]\d+y", p))
        return f"{n_shift} shifted, {n_rem} removed" if n_rem + n_shift else p
    if tier == "t3_parent_names":
        return p
    if tier == "t4_neighbourhood":
        m = re.match(r"kept (\d+)/(\d+)", p)
        if m:
            kept = int(m[1])
            return (f"kept {kept} relative(s)" if kept <= 3 else
                    "kept 4-6 relatives" if kept <= 6 else "kept 7+ relatives")
    if tier == "t5_one_line":
        return re.sub(r"removed \d+", "removed N", p)
    return p


def wide(pq: pd.DataFrame) -> pd.DataFrame:
    pq = pq.assign(rank=pq["rank"].astype(float))
    pq["_n"] = pq.groupby(["method", *KEY]).cumcount()
    w = pq.pivot(index=KEY + ["_n"], columns="method", values="rank")
    meta = (pq.drop_duplicates(KEY + ["_n"]).set_index(KEY + ["_n"])[["n_candidates", "perturbation"]])
    return w.join(meta).reset_index()


def fmt_rank(r: float) -> str:
    return "-" if np.isnan(r) else str(int(r))


def listing(df: pd.DataFrame, methods: list[str], top: int) -> list[str]:
    if df.empty:
        return ["none", ""]
    rows = [{"query": f"{r.query_tree}/{r.query_id}", "target": f"{r.target_tree}/{r.target_id}",
             "cands": int(r.n_candidates), "perturbation": r.perturbation,
             **{m: fmt_rank(getattr(r, m)) for m in methods}} for r in df.head(top).itertuples()]
    out = [markdown_table(pd.DataFrame(rows))]
    if len(df) > top:
        out.append(f"\n({len(df) - top} more not shown)")
    return out + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--top", type=int, default=25, help="rows listed per category and tier")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg.results_dir) / cfg.name / "rq1"
    pq = pd.read_csv(out / "per_query.csv", keep_default_na=False, na_values=[""])
    w = wide(pq)
    methods = [m for m in pq["method"].drop_duplicates()]
    inf = lambda c: w[c].fillna(np.inf)          # noqa: E731  a missing target ranks last
    w["k2_minus_k0"] = inf("rgcn_k2") - inf("rgcn_k0")
    w["all_fail"] = (w[methods].fillna(np.inf) > 10).all(axis=1)
    w["type"] = [perturbation_type(t, p) for t, p in zip(w["tier"], w["perturbation"])]

    parts = [f"# RQ1 failure cases — {cfg.name}", "",
             "Ranks of the true duplicate per method (`-` = target not among the candidates). "
             "Queries are `tree/xref`. At most "
             f"{args.top} rows per list, largest gap first.", ""]
    for tier in w["tier"].drop_duplicates():
        t = w[w["tier"] == tier]
        worse = t[t.k2_minus_k0 > 0].sort_values("k2_minus_k0", ascending=False)
        better = t[t.k2_minus_k0 < 0].sort_values("k2_minus_k0")
        fail = t[t.all_fail]
        parts += [f"## {tier} ({len(t)} queries)", "",
                  f"rgcn_k2 worse than rgcn_k0: {len(worse)}; better: {len(better)}; "
                  f"equal: {int((t.k2_minus_k0 == 0).sum())}; all methods rank > 10: {len(fail)}", "",
                  "### k2 ranks the target worse than k0", ""] + listing(worse, methods, args.top)
        parts += ["### k2 ranks the target better than k0", ""] + listing(better, methods, args.top)
        parts += ["### All methods fail (rank > 10 or absent)", ""] + listing(fail, methods, args.top)
        if tier != "t0_clean":
            g = t.groupby("type").agg(
                n=("type", "size"), mrr_k0=("rgcn_k0", _mrr), mrr_k2=("rgcn_k2", _mrr),
                mrr_tfidf=("tfidf", _mrr), mrr_criteria_family=("criteria_family", _mrr),
                k2_worse=("k2_minus_k0", lambda s: int((s > 0).sum())),
                k2_better=("k2_minus_k0", lambda s: int((s < 0).sum())),
                all_fail=("all_fail", "sum")).reset_index().sort_values("n", ascending=False)
            parts += ["### By perturbation type", "", markdown_table(g.head(30)), ""]
    path = out / "failures.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"failures written to {path}")


def _mrr(s: pd.Series) -> float:
    return float(np.where(s.notna(), 1.0 / s.where(s.notna(), 1.0), 0.0).mean())


if __name__ == "__main__":
    main()
