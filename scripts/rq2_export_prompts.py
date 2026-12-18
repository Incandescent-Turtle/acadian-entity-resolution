"""Export the exact RQ2 prompts for a run on a remote GPU notebook (docs/RQ2.md).

    uv run python scripts/rq2_export_prompts.py --config configs/rq2_ollama_jellyfish_replay.yaml

One JSON line per (pair, k): pair_id, k, system, user, prompt_sha1. Same pair and k selection as
`stage_verify` (it calls the same function). The output holds real people's facts: it stays under
data/ (gitignored). Prints counts only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genealogie_acadienne.commun.voisinage import indexer

from acadian_er.config import load_config
from acadian_er.data import load_population
from acadian_er.experiments.rq2 import build_prompt_items


def export_prompts(cfg, out: Path, people=None, pairs=None, log=print) -> int:
    people = people if people is not None else load_population(cfg)
    items = build_prompt_items(cfg, people, pairs, indexer(people), log)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for pair, k, _ctx, system, user, sha in items:
            f.write(json.dumps({"pair_id": pair.pair_id, "k": k, "system": system, "user": user,
                                "prompt_sha1": sha}, ensure_ascii=False) + "\n")
    return len(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/rq2/remote/prompts.jsonl")
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = export_prompts(cfg, Path(args.out))
    print(f"{n} prompts ({len(cfg.rq2.ks)} values of k: {list(cfg.rq2.ks)}) written to {args.out}")


if __name__ == "__main__":
    main()
