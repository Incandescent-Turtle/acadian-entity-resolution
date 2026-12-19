"""Write a name-free copy of the RQ1 per-query results.

    uv run python scripts/export_rq1_per_query.py

Reads  results/rq1_webtrees/rq1/per_query.csv  (not committed; its `perturbation` column is free
       text that can contain real given names, for example a dit name used as a given name)
Writes pairs/rq1_per_query.csv: every column except `perturbation`, plus `perturbation_kind`, a
short category taken from the fixed wording of the perturbation text. The text itself is never
copied or printed. A person is a (tree id, GEDCOM xref) key, as in the other pair lists.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

# (kind, regex on the whole perturbation text). Order matters: the first match wins.
_EVENT_EDIT = r"[A-Za-z][A-Za-z ]*? (?:removed|[+-]\d+y)"
_COMBINED_PART = (r"(?:one line|relatives dropped|anchor name|anchor dates|parent names blanked|"
                  r"\d+ relative name\(s\)|\d+ relative date set\(s\))")
KINDS: list[tuple[str, re.Pattern]] = [
    ("none (control)", re.compile(r"none")),
    ("parents' names blanked", re.compile(r"\d+ parent name\(s\) removed")),
    ("relatives dropped", re.compile(r"kept \d+/\d+ relatives")),
    ("one parental line kept", re.compile(r"kept (?:maternal|paternal) line, removed \d+ person\(s\)")),
    ("given name dropped", re.compile(r"dropped first given name .*")),
    ("dit name used as given name", re.compile(r"dit name .* used as given name")),
    ("dit name used as surname", re.compile(r"dit name .* used as surname")),
    ("given-name variant", re.compile(r"given-name variant .* -> .*")),
    ("dates removed or shifted", re.compile(rf"{_EVENT_EDIT}(?:, {_EVENT_EDIT})*")),
    ("combined damage", re.compile(rf"{_COMBINED_PART}(?:, {_COMBINED_PART})*")),
]
VOCABULARY = {k for k, _ in KINDS} | {"other"}


def kind_of(text: object) -> str:
    s = "" if pd.isna(text) else str(text)
    for kind, pattern in KINDS:
        if pattern.fullmatch(s):
            return kind
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/rq1_webtrees/rq1/per_query.csv")
    ap.add_argument("--out", default="pairs/rq1_per_query.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.src)
    out = df.drop(columns=["perturbation"]).copy()
    out["perturbation_kind"] = df["perturbation"].map(kind_of)

    assert "perturbation" not in out.columns
    assert set(out["perturbation_kind"]) <= VOCABULARY
    assert out["perturbation_kind"].nunique() <= 20
    # No free text may reach the output: the only string columns are keys, names of methods and
    # tiers, and the fixed kind vocabulary.
    text_cols = {"method", "tier", "query_tree", "query_id", "target_tree", "target_id", "perturbation_kind"}
    assert {c for c in out.columns if out[c].dtype == object} <= text_cols

    Path(a.out).parent.mkdir(exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows, columns {list(out.columns)}")
    # Counted per query (one method's rows), not per row.
    first = out[out["method"] == out["method"].iloc[0]]
    print(first["perturbation_kind"].value_counts().to_string())


if __name__ == "__main__":
    main()
