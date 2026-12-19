"""Sensitivity analysis of the blind label re-review (docs/RQ2.md, "Label re-review").

Reads the answers (data/rq2/relabel_pairs.jsonl) and the key (data/rq2/relabel_key.jsonl) written by
scripts/rq2_relabel_set.py and the labelling page, and reports:
  1. how often the re-review changed the label, disputed pairs vs controls;
  2. each model's match-F1 per k on the original labels and on the labels with the re-reviewed
     pairs substituted (pairs re-labelled `unsure` drop out), headline and pooled_main groups;
  3. how often the "family decided it" tick differs (informational: the tick is not reliable).
The original label files are not touched. Writes results/rq2_relabel/*.csv and prints markdown.

    uv run python scripts/rq2_relabel_analysis.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from acadian_er.rq2 import read_labels
from acadian_er.rq2.metrics import GROUPS, read_responses, verification_metrics
from rq2_relabel_set import LABELS, RESPONSES

MODELS = {**RESPONSES, "jellyfish": ["results/rq2_jellyfish_kaggle/rq2/responses.jsonl"]}
SHOWN = ("headline", "pooled_main")


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="data/rq2/relabel_pairs.jsonl")
    ap.add_argument("--key", default="data/rq2/relabel_key.jsonl")
    ap.add_argument("--out-dir", default="results/rq2_relabel")
    a = ap.parse_args()

    orig = {p.pair_id: p for path in LABELS.values() for p in read_labels(path)}
    key = {k["relabel_id"]: k for k in read_jsonl(a.key)}
    new_label, rows = {}, []
    for r in read_jsonl(a.answers):
        k = key[r["pair_id"]]
        o = orig[k["pair_id"]]
        new_label[k["pair_id"]] = r["label"]
        rows.append({"pair_id": k["pair_id"], "group": k["group"], "was": o.label, "now": r["label"],
                     "changed": r["label"] != o.label, "tick_changed": r["family_decisive"] != o.family_decisive})
    df = pd.DataFrame(rows)

    # 1. changed labels
    t = df.groupby("group").agg(pairs=("changed", "size"), changed=("changed", "sum"),
                                tick_differs=("tick_changed", "sum"))
    t.loc["all"] = t.sum()
    t["changed_rate"] = (t["changed"] / t["pairs"]).round(3)
    print("## Label changes\n\n" + t.to_string() + "\n")
    print("Transitions (was -> now): " + ", ".join(
        f"{w} -> {n}: {c}" for (w, n), c in sorted(Counter(zip(df.was[df.changed], df.now[df.changed])).items())) + "\n")
    print("Changed pairs:\n" + df[df.changed][["pair_id", "group", "was", "now"]].to_string(index=False) + "\n")
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    t.to_csv(Path(a.out_dir) / "label_changes.csv")

    # 2. F1 on original vs re-reviewed labels
    recs = []
    for model, files in MODELS.items():
        for f in files:
            for r in read_responses(f):
                for version in ("original", "re-reviewed"):
                    gold = r["gold"] if version == "original" else new_label.get(r["pair_id"], r["gold"])
                    recs.append({**{c: r.get(c) for c in ("pair_id", "k", "verdict", "source", "n_cited", "n_faithful")},
                                 "model": model, "version": version, "gold": gold})
    d = pd.DataFrame(recs).fillna({"n_cited": 0, "n_faithful": 0})
    out = []
    for g in SHOWN:
        srcs = GROUPS[g]
        sub = d[d.source.isin(srcs)]
        m = verification_metrics(sub, by=["model", "version"]).assign(group=g)
        out.append(m)
    m = pd.concat(out)
    m = m[(m.model != "jellyfish") | (m.group == "headline")]  # Jellyfish ran batch 1 only
    m.to_csv(Path(a.out_dir) / "f1_original_vs_rereviewed.csv", index=False)
    w = m.pivot_table(index=["model", "group", "k"], columns="version", values="f1").round(3)
    w["diff"] = (w["re-reviewed"] - w["original"]).round(3)
    n = m.pivot_table(index=["model", "group", "k"], columns="version", values="n_pairs")
    w["n (orig / re-rev)"] = n["original"].astype(int).astype(str) + " / " + n["re-reviewed"].astype(int).astype(str)
    print("## F1 on original vs re-reviewed labels\n\n" + w.to_string() + "\n")


if __name__ == "__main__":
    main()
