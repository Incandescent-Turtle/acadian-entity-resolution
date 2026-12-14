"""Do our Soundex and Daitch-Mokotoff codes equal the ones WebTrees stored?

Compares `wt_name.n_soundex_{givn,surn}_{std,dm}` with codes computed by `abydos`,
for every name outside the ignored trees. Two comparisons:

  webtrees   the WebTrees convention, emulated on the RAW `n_givn` / `n_surn`:
             split on spaces, keep ASCII letters only (accents and punctuation are
             dropped, not transliterated), one code per word plus one code for all words
             joined, duplicates removed, ':' between codes. Shows how close abydos gets.
  baseline   what the phonetic baselines really do (`acadian_er.baselines.phonetic`):
             library-normalised words (accents transliterated, hyphens and apostrophes
             split words). Shows how the baseline's codes differ from the stored ones.

Std codes are compared as strings, DM codes as sets (WebTrees' order is not sorted).
Writes `results/phonetic_fidelity/{summary.csv,mismatches.csv,report.md}` (gitignored).

    uv run python scripts/phonetic_fidelity.py --config configs/rq1_webtrees.yaml
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from _realdata import ignored_tree_ids, md_table
from abydos.phonetic import DaitchMokotoff, Soundex
from acadian_er.baselines.phonetic import ENCODERS
from acadian_er.config import load_config
from genealogie_acadienne import normaliser

_S, _D = Soundex(var="special"), DaitchMokotoff()
def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


COLUMNS = [("givn", "std", "n_givn"), ("surn", "std", "n_surn"), ("givn", "dm", "n_givn"), ("surn", "dm", "n_surn")]


def webtrees_codes(text: str | None, kind: str) -> list[str]:
    words = [w for w in (re.sub(r"[^A-Za-z]", "", w) for w in (text or "").split()) if w]
    enc = (lambda w: [_S.encode(w)]) if kind == "std" else (lambda w: sorted(_D.encode(w)))
    units = words + (["".join(words)] if len(words) > 1 else [])
    return list(dict.fromkeys(c for u in units for c in enc(u) if c))


def baseline_codes(text: str | None, kind: str, whole: bool) -> list[str]:
    """Library-normalised words; a surname (`whole`) is one word, as in the baselines."""
    norm = normaliser(text)
    words = [norm.replace(" ", "")] if whole else norm.split()
    enc = ENCODERS["soundex" if kind == "std" else "daitch_mokotoff"]
    return sorted({c for w in words if w for c in enc(w)})


def cause(text: str | None, stored: set[str], ours: set[str]) -> str:
    t = text or ""
    if re.fullmatch(r"@.*@|@[A-Z.]+", t):
        return "placeholder (@P.N., @N.N.)"
    if re.search(r"[^\x00-\x7f]", t):
        return "non-ASCII letters"
    if re.search(r"[-'’.()]", t):
        return "hyphen, apostrophe or parenthesis"
    if len(t.split()) > 1:
        return "several words"
    if ours < stored:
        return "WebTrees has extra codes"
    if stored < ours:
        return "we have extra codes"
    return "other (single plain word)"


def relation(stored: set[str], ours: set[str]) -> str:
    if not stored & ours:
        return "no code in common"
    if ours < stored:
        return "ours is a subset of WebTrees'"
    if stored < ours:
        return "WebTrees' is a subset of ours"
    return "partial overlap"


def compare(names: pd.DataFrame, part: str, kind: str, src: str, mode: str) -> tuple[dict, pd.DataFrame]:
    stored_col = f"n_soundex_{part}_{kind}"
    sub = names.loc[names[stored_col].notna(), ["n_file", "n_id", src, stored_col]]
    cache: dict[str, list[str]] = {}
    ours = []
    for text in sub[src]:
        if text not in cache:
            cache[text] = (webtrees_codes(text, kind) if mode == "webtrees"
                           else baseline_codes(text, kind, whole=(part == "surn")))
        ours.append(cache[text])
    stored = [set(s.split(":")) for s in sub[stored_col]]
    ours_sets = [set(o) for o in ours]
    equal = pd.Series([s == o for s, o in zip(stored, ours_sets)], index=sub.index)
    if kind == "std" and mode == "webtrees":      # same set AND same order
        equal = pd.Series([":".join(o) == s for o, s in zip(ours, sub[stored_col])], index=sub.index)
    share = pd.Series([bool(s & o) for s, o in zip(stored, ours_sets)], index=sub.index)
    bad = sub[~equal].assign(ours=[":".join(o) for o, e in zip(ours, equal) if not e])
    bad["cause"] = [cause(t, set(s.split(":")), set(o.split(":")) if o else set())
                    for t, s, o in zip(bad[src], bad[stored_col], bad["ours"])]
    bad["relation"] = [relation(set(s.split(":")), set(o.split(":")) if o else set())
                       for s, o in zip(bad[stored_col], bad["ours"])]
    bad = bad.rename(columns={src: "name", stored_col: "webtrees"}).assign(column=stored_col, mode=mode)
    row = {"mode": mode, "column": stored_col, "n": len(sub), "identical": equal.mean(), "share_one_code": share.mean(),
           "stored_null_skipped": int(names[stored_col].isna().sum())}
    return row, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rq1_webtrees.yaml")
    ap.add_argument("--out", default="results/phonetic_fidelity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pq = Path(cfg.data.parquet_dir)
    names = pd.read_parquet(pq / "wt_name.parquet")
    ignored = ignored_tree_ids(pq)
    names = names[~names["n_file"].isin(ignored)]
    print(f"{len(names):,} name rows outside ignored trees {sorted(ignored)}")

    rows, bads = [], []
    for mode in ("webtrees", "baseline"):
        for part, kind, src in COLUMNS:
            row, bad = compare(names, part, kind, src, mode)
            rows.append(row)
            bads.append(bad)
            print(mode, row["column"], pct(row["identical"]), pct(row["share_one_code"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    bad = pd.concat(bads, ignore_index=True)
    bad.to_csv(out / "mismatches.csv", index=False)

    causes = (bad.groupby(["mode", "column", "cause"]).size().rename("n").reset_index()
              .sort_values(["mode", "column", "n"], ascending=[True, True, False]))
    relations = (bad.groupby(["mode", "column", "relation"]).size().rename("n").reset_index()
                 .sort_values(["mode", "column", "n"], ascending=[True, True, False]))
    dm = bad[(bad["mode"] == "webtrees") & bad["column"].str.endswith("_dm")].copy()
    dm["initial"] = dm["name"].fillna("").str.strip().str[:1].str.upper()
    initials = (dm.groupby(["column", "initial"]).size().rename("n_mismatches").reset_index()
                .sort_values(["column", "n_mismatches"], ascending=[True, False]).groupby("column").head(5))
    shown = summary.assign(identical=summary["identical"].map(pct), share_one_code=summary["share_one_code"].map(pct))
    report = ["# Fidelity of our phonetic codes to the stored WebTrees codes\n", md_table(shown), "\n## Causes of mismatch\n",
              md_table(causes),
              "\n## How the code sets differ\n", md_table(relations),
              "\n## Daitch-Mokotoff mismatches (webtrees mode) by initial letter, top 5\n", md_table(initials)]
    for (mode, column), g in bad.groupby(["mode", "column"]):
        report.append(f"\n### Examples: {mode}, {column}\n")
        report.append(md_table(g.drop_duplicates("name").head(6)[["name", "webtrees", "ours", "cause"]]))
    (out / "report.md").write_text("\n".join(report) + "\n")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
