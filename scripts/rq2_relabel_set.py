"""Build the blind re-review set for RQ2 labels (a sensitivity check, not a relabelling).

Disputed pairs: decided pairs (match / not_match) where gpt-4.1-mini or Llama gave the other
verdict at any k. Controls: decided pairs where neither did, drawn at random with the same batch
and original label as the disputed pairs (all of them where fewer agreed pairs exist). Both are
shuffled together under fresh ids (r001...), with the label, family-decided tick and notes blanked,
so the labelling page shows neither the earlier label nor any model output, nor which group a pair
is in.

Writes (all under gitignored data/rq2/):
  relabel_candidates.jsonl  what the page shows (configs/rq2_relabel.yaml)
  relabel_key.jsonl         new id -> original pair_id, batch, group, original label (never shown)
The answers go to relabel_pairs.jsonl; the original label files are not touched.

    uv run python scripts/rq2_relabel_set.py
    uv run python labeller/serve.py --config configs/rq2_relabel.yaml
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
from collections import defaultdict
from pathlib import Path

from acadian_er.rq2 import read_labels
from acadian_er.rq2.labels import write_labels

LABELS = {"batch1": "data/rq2/labelled_pairs.retagged.jsonl", "batch2": "data/rq2/batch2_labelled_pairs.jsonl"}
RESPONSES = {  # model -> scored responses files (both batches)
    "gpt-4.1-mini": ["results/rq2_openai_compat/rq2/responses.jsonl", "results/rq2_batch2/rq2/responses.jsonl"],
    "llama": ["results/rq2_llama_kaggle/rq2/responses.jsonl", "results/rq2_b2_llama_kaggle/rq2/responses.jsonl"],
}
DECIDED = ("match", "not_match")


def disagreements(labels: dict[str, str]) -> dict[str, set[str]]:
    """pair_id -> models that gave the other decided verdict at some k."""
    out: dict[str, set[str]] = defaultdict(set)
    for model, files in RESPONSES.items():
        for f in files:
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                gold, v = labels.get(r["pair_id"]), r.get("verdict")
                if gold in DECIDED and v in DECIDED and v != gold:
                    out[r["pair_id"]].add(model)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="data/rq2")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    pairs, batch_of = {}, {}
    for batch, path in LABELS.items():
        for p in read_labels(path):
            if p.label in DECIDED:
                pairs[p.pair_id], batch_of[p.pair_id] = p, batch
    labels = {pid: p.label for pid, p in pairs.items()}
    wrong = disagreements(labels)

    chosen: list[tuple[str, str]] = []  # (pair_id, group)
    for batch in LABELS:
        for label in DECIDED:  # controls match the disputed pairs' mix of batch and original label
            ids = sorted(pid for pid in pairs if batch_of[pid] == batch and labels[pid] == label)
            disputed = [pid for pid in ids if wrong.get(pid)]
            agreed = [pid for pid in ids if not wrong.get(pid)]
            n = min(len(disputed), len(agreed))
            if n < len(disputed):
                print(f"  {batch} {label}: {len(disputed)} disputed, only {len(agreed)} agreed -> all of them as controls")
            chosen += [(pid, "disputed") for pid in disputed]
            chosen += [(pid, "control") for pid in rng.sample(agreed, n)]
    rng.shuffle(chosen)

    shown, key = [], []
    for n, (pid, group) in enumerate(chosen, 1):
        new_id = f"r{n:03d}"
        p = pairs[pid]
        shown.append(dataclasses.replace(p, pair_id=new_id, label=None, family_decisive=None,
                                         labeller="", notes=""))
        key.append({"relabel_id": new_id, "pair_id": pid, "batch": batch_of[pid], "group": group,
                    "original_label": p.label, "disputed_by": sorted(wrong.get(pid, ())),
                    "source": p.source})
    out = Path(a.out_dir)
    write_labels(shown, out / "relabel_candidates.jsonl")
    with open(out / "relabel_key.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(k) + "\n" for k in key)
    n_disp = sum(k["group"] == "disputed" for k in key)
    print(f"{len(key)} pairs ({n_disp} disputed, {len(key) - n_disp} controls) -> "
          f"{out / 'relabel_candidates.jsonl'}; key in {out / 'relabel_key.jsonl'}")


if __name__ == "__main__":
    main()
