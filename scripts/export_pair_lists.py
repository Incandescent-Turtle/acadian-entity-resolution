"""Write the committed pair lists: identifiers and tags only, never a name or a free-text note.

A person is identified by (tree id, GEDCOM xref) as in the WebTrees database, so the lists can be
checked against the database by anyone who has it, and by nobody else.

    uv run python scripts/export_pair_lists.py

Reads  data/rq2/labelled_pairs.retagged.jsonl   (RQ2 hand labels, batch 1, name tags as scored; the labeller's initials and notes are dropped)
       data/rq2/batch2_labelled_pairs.jsonl  (RQ2 hand labels, batch 2; same treatment)
       results/pair_census/pairs_min4.csv  (whole-database census, pairs with at least 4 criteria)
Writes pairs/rq2_labelled_pairs.csv, pairs/rq2_batch2_labelled_pairs.csv and pairs/census_pairs_min4.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LABEL_COLUMNS = ["pair_id", "tree_a", "id_a", "tree_b", "id_b", "label", "family_decisive", "source",
                 "other_sources", "same_tree", "name_relation"]
CENSUS_COLUMNS = ["tree_a", "id_a", "tree_b", "id_b", "n_variants", "n_exact", "n_own", "n_family",
                  "same_tree", "kin_distance", "name_clash", "year_gap", "criteria"]


def labels_table(path: str) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    labels = pd.DataFrame(rows)
    labels["other_sources"] = labels["other_sources"].map(lambda s: ";".join(s) if s else "")
    return labels[LABEL_COLUMNS].sort_values("pair_id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/rq2/labelled_pairs.retagged.jsonl")
    ap.add_argument("--batch2-labels", default="data/rq2/batch2_labelled_pairs.jsonl")
    ap.add_argument("--census", default="results/pair_census/pairs_min4.csv")
    ap.add_argument("--out", default="pairs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    labels = labels_table(a.labels)
    labels.to_csv(out / "rq2_labelled_pairs.csv", index=False)
    batch2 = labels_table(a.batch2_labels)
    batch2.to_csv(out / "rq2_batch2_labelled_pairs.csv", index=False)

    census = pd.read_csv(a.census, dtype={"id_a": str, "id_b": str})
    census = census[CENSUS_COLUMNS]
    census.to_csv(out / "census_pairs_min4.csv", index=False)
    print(f"{len(labels)} + {len(batch2)} labelled pairs, {len(census)} census pairs -> {out}/")


if __name__ == "__main__":
    main()
