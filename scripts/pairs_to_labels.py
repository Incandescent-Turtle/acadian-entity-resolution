"""Rebuild the RQ2 label files that the scoring configs read from the released pair lists.

The labels are released in `pairs/` as CSV (identifiers and labels, no names or notes). The RQ2
configs read JSONL from `data/rq2/`. This writes, by default:
  pairs/rq2_labelled_pairs.csv         -> data/rq2/labelled_pairs.retagged.jsonl   (batch 1)
  pairs/rq2_batch2_labelled_pairs.csv  -> data/rq2/batch2_labelled_pairs.jsonl     (batch 2)
The labeller's free-text notes are not released, so `notes` is empty; scoring does not read it.

    uv run python scripts/pairs_to_labels.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from acadian_er.rq2.labels import LabelledPair, write_labels

DEFAULT = [
    ("pairs/rq2_labelled_pairs.csv", "data/rq2/labelled_pairs.retagged.jsonl"),
    ("pairs/rq2_batch2_labelled_pairs.csv", "data/rq2/batch2_labelled_pairs.jsonl"),
]


def _bool(value: str) -> bool | None:
    return {"True": True, "False": False}.get(value)


def read_pairs_csv(path: str | Path) -> list[LabelledPair]:
    pairs = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pairs.append(LabelledPair(
                pair_id=row["pair_id"], tree_a=int(row["tree_a"]), id_a=row["id_a"],
                tree_b=int(row["tree_b"]), id_b=row["id_b"], label=row["label"] or None,
                family_decisive=_bool(row["family_decisive"]), source=row["source"],
                other_sources=[s for s in row["other_sources"].split(";") if s],
                same_tree=row["same_tree"] == "True", name_relation=row["name_relation"],
            ))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=None, help="write both files here instead of data/rq2/")
    args = ap.parse_args()
    for src, dst in DEFAULT:
        out = Path(args.out_dir) / Path(dst).name if args.out_dir else Path(dst)
        out.parent.mkdir(parents=True, exist_ok=True)
        pairs = read_pairs_csv(src)
        write_labels(pairs, out)
        print(f"{src} -> {out} ({len(pairs)} pairs)")


if __name__ == "__main__":
    main()
