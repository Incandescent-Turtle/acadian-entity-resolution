"""Command line: `acadian-er <stage> --config configs/<file>.yaml`.

Stages
  snapshot        build the Personne snapshot from data.database (parquet export or MariaDB)
  synth           write a synthetic population as a snapshot (same format)
  benchmark       RQ1: clone anchors, apply tiers, write labelled queries
  train           RQ1: train one R-GCN encoder per k in train.ks
  evaluate        RQ1: rank with every method in rq1.methods, write the report
  report          RQ1: rebuild summary, CIs and report.md from an existing per_query.csv
  rq1-unblocked   RQ1 without name blocking: embedding methods search the whole population
  rq1-nameless   suggest matches for real records missing a surname or given names (no ground truth)
  rq1             benchmark + train + evaluate (+ rq1-unblocked when rq1.unblocked.enabled)
  rq2-candidates  RQ2: propose pairs to hand-label
  rq2-retag       RQ2: recompute name_relation tags into new *.retagged.jsonl files (frozen files untouched)
  rq2             RQ2: verify labelled pairs with the configured LLM backend
  rq2-profile     RQ2: which RQ1 matchers retrieve each labelled pair, and at what rank (no LLM)
  rq2-synthetic   RQ2 on synthetic ground-truth pairs (development only)
"""

from __future__ import annotations

import argparse
import warnings

from .config import load_config

STAGES = ("snapshot", "synth", "benchmark", "train", "evaluate", "report", "rq1", "rq1-unblocked", "rq1-nameless",
          "rq2-candidates", "rq2-retag", "rq2", "rq2-profile", "rq2-synthetic")


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", message=".*torch.jit.script.*", category=FutureWarning)
    parser = argparse.ArgumentParser(prog="acadian-er", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", required=True, help="YAML config file")
    parser.add_argument("--out", help="output directory (snapshot / synth only)")
    parser.add_argument("--only-missing", action="store_true",
                        help="train: keep existing R-GCN checkpoints, train only the missing k")
    parser.add_argument("--dry-run", action="store_true",
                        help="rq2-candidates: count the pools and the selection, write nothing")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.stage == "snapshot":
        from .data import build_snapshot

        out = build_snapshot(cfg, args.out)
        print(f"snapshot written to {out}")
    elif args.stage == "synth":
        from genealogie_acadienne.donnees.instantane import ecrire_instantane
        from genealogie_acadienne.commun.synthetique import generer_population

        s = cfg.data.synthetic
        pop = generer_population(cfg.seed, s.n_fondateurs, s.n_generations, s.n_arbres,
                                 s.profondeur_arbre)
        out = ecrire_instantane(pop.personnes, args.out or cfg.data.snapshot_dir,
                                source=f"synthétique graine={cfg.seed}", graine=cfg.seed)
        print(f"{len(pop.personnes)} synthetic people written to {out}")
    elif args.stage in ("benchmark", "train", "evaluate", "report", "rq1"):
        from .experiments import rq1

        if args.stage == "train":
            rq1.stage_train(cfg, only_missing=args.only_missing)
            return
        {"benchmark": rq1.stage_benchmark, "train": rq1.stage_train,
         "evaluate": rq1.stage_evaluate, "report": rq1.stage_report, "rq1": rq1.run_rq1}[args.stage](cfg)
    elif args.stage == "rq1-unblocked":
        from .experiments.rq1_unblocked import stage_unblocked

        stage_unblocked(cfg)
    elif args.stage == "rq1-nameless":
        from .experiments.rq1_unblocked import stage_nameless

        stage_nameless(cfg)
    elif args.stage == "rq2-candidates":
        from .experiments.rq2 import stage_candidates

        stage_candidates(cfg, dry_run=args.dry_run)
    elif args.stage == "rq2-retag":
        from .experiments.rq2 import stage_retag

        stage_retag(cfg)
    elif args.stage == "rq2":
        from .experiments.rq2 import stage_verify

        stage_verify(cfg)
    elif args.stage == "rq2-profile":
        from .experiments.rq2_profile import stage_profile

        stage_profile(cfg)
    elif args.stage == "rq2-synthetic":
        from .experiments.rq2 import stage_verify, synthetic_labelled_pairs

        people, pairs = synthetic_labelled_pairs(cfg, n=cfg.rq2.max_pairs or 40)
        stage_verify(cfg, people=people, pairs=pairs)


if __name__ == "__main__":
    main()
