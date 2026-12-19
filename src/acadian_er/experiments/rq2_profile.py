"""RQ2 retrieval profile: which RQ1 matchers retrieve each labelled pair, and at what rank.

For every pair (A, B) and every matcher, twice (query A -> rank of B, query B -> rank of A):
the candidate list is built exactly as in RQ1 (`benchmark.build`: the library's `IndexCandidats`,
variant-aware when `benchmark.variant_candidates`), with same-tree people KEPT (explicitly, whatever the
library default): RQ2 allows same-tree pairs, and excluding them would make every same-tree pair a
blocking miss. The ranker comes
from RQ1's `make_ranker`, and the rank uses RQ1's `rank_of_target` (same seeded tie-breaking).
It runs on the real population, not on the clone benchmark. B absent from A's list is a blocking
miss (rank None), kept apart from a low rank.

Matchers are split into two groups. family_blind: nothing but the person's own record
(criteria_own, tfidf, ..., rgcn_k0, phonetic keys). family_aware: family enters the score
(criteria_family*, tfidf_family*, rgcn_k>=1). A pair is `found_without_family` when some
family-blind matcher ranks it within `rq2.profile_top_n` in either direction.

Outputs next to the RQ2 results (`results/<name>/rq2/`): `profile.csv` (pair x matcher x
direction) and `profile_summary.csv` (one row per pair). R-GCN checkpoints come from the RQ1 run
of the same config; a missing checkpoint skips that matcher, a mismatched one is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from genealogie_acadienne.commun.candidats import IndexCandidats
from genealogie_acadienne.commun.voisinage import Cle, indexer

from ..baselines.phonetic import fonem_code
from ..config import Config, seed_everything
from ..data import load_population
from ..evaluation import rank_of_target
from ..evaluation.report import library_git_state
from ..graph import build_graph
from ..model.train import TrainedEncoder, load_encoder
from ..rq2 import LabelledPair, read_labels
from .rq1 import make_ranker, rq1_dir
from .rq2 import rq2_dir

FAMILY_BLIND, FAMILY_AWARE = "family_blind", "family_aware"
DIRECTIONS = (("a_to_b", 0), ("b_to_a", 1))


def matcher_group(method: str) -> str:
    """family_aware when family enters the score; everything else is family_blind."""
    if method.startswith("rgcn_k"):
        return FAMILY_AWARE if int(method.removeprefix("rgcn_k")) >= 1 else FAMILY_BLIND
    return FAMILY_AWARE if "family" in method else FAMILY_BLIND


def profile_methods(cfg: Config) -> list[str]:
    return list(cfg.rq2.profile_methods or cfg.rq1.methods)


def pairs_path(cfg: Config) -> Path:
    """The labels file, else the frozen candidates file."""
    rc = cfg.rq2
    return Path(rc.labels_path) if Path(rc.labels_path).exists() else Path(rc.candidates_out)


def check_checkpoint_provenance(cfg: Config, log=print) -> None:
    """Refuse checkpoints trained with another feature config or library commit than the current
    ones, when the RQ1 run's config.yaml / manifest.json record them (missing files: warn)."""
    out = rq1_dir(cfg)
    try:
        trained = yaml.safe_load((out / "config.yaml").read_text(encoding="utf-8"))
        channels = trained["features"]["name_channels"]
    except (OSError, KeyError, TypeError):
        log(f"  WARNING: no readable {out / 'config.yaml'}; cannot verify name_channels")
    else:
        if list(channels) != list(cfg.features.name_channels):
            raise SystemExit(f"checkpoints were trained with features.name_channels={channels}, "
                             f"this config has {cfg.features.name_channels}: refusing")
    try:
        trained_commit = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["library_git_commit"]
    except (OSError, KeyError, ValueError):
        trained_commit = None
    now = library_git_state()["library_git_commit"]
    if trained_commit is None or now is None:
        log("  WARNING: library commit not recorded or not found; cannot verify it")
    elif trained_commit != now:
        raise SystemExit(f"checkpoints were trained with library commit {trained_commit[:10]}, "
                         f"now {now[:10]}: refusing")


def load_checkpoints(cfg: Config, methods: list[str], log=print) -> dict[int, TrainedEncoder]:
    """Encoders for the rgcn methods whose checkpoint exists (never trains)."""
    ks = [int(m.removeprefix("rgcn_k")) for m in methods if m.startswith("rgcn_k")]
    found = {}
    for k in ks:
        path = rq1_dir(cfg) / "checkpoints" / f"rgcn_k{k}.pt"
        if path.exists():
            found[k] = load_encoder(path, cfg)
        else:
            log(f"  SKIP rgcn_k{k}: no checkpoint at {path}")
    if found:
        check_checkpoint_provenance(cfg, log)
    return found


def candidate_lists(pairs: list[LabelledPair], index: dict, population, cfg: Config) -> dict[Cle, list[Cle]]:
    """RQ1's shared candidate list for every person that appears in `pairs` (either side)."""
    bc = cfg.benchmark
    cand_index = IndexCandidats(population, variantes=bc.variant_candidates,
                                phonetique=fonem_code if bc.variant_candidates else None)
    out: dict[Cle, list[Cle]] = {}
    for p in pairs:
        for key in (p.a, p.b):
            if key not in out:
                out[key] = cand_index.candidats(index[key], exclure_meme_arbre=False)
    return out


def profile_rows(pairs: list[LabelledPair], cands: dict[Cle, list[Cle]], methods: list[str],
                 rankers: dict[str, object], seed: int, top_n: int) -> pd.DataFrame:
    """One row per pair x matcher x direction. `rankers`: method -> ranker (absent = skipped)."""
    rows = []
    for method in methods:
        ranker = rankers.get(method)
        if ranker is None:
            continue
        for p in pairs:
            for direction, flip in DIRECTIONS:
                query, target = (p.b, p.a) if flip else (p.a, p.b)
                lst = cands[query]
                if target in lst:
                    rank = rank_of_target(ranker.score(query, lst), lst, target, query, seed)
                else:
                    rank = None                                   # blocking miss
                rows.append({"pair_id": p.pair_id, "source": p.source, "label": p.label,
                             "matcher": method, "group": matcher_group(method),
                             "direction": direction, "rank": rank, "n_candidates": len(lst),
                             "blocking_miss": rank is None,
                             "top1": rank is not None and rank <= 1,
                             "top3": rank is not None and rank <= 3})
    df = pd.DataFrame(rows, columns=["pair_id", "source", "label", "matcher", "group", "direction",
                                     "rank", "n_candidates", "blocking_miss", "top1", "top3"])
    df["rank"] = df["rank"].astype("Int64")
    return df


def _best(g: pd.DataFrame) -> tuple[int | None, str]:
    g = g.dropna(subset=["rank"])
    if g.empty:
        return None, ""
    r = g.loc[g["rank"].astype(int).idxmin()]
    return int(r["rank"]), str(r["matcher"])


def summarise_profile(profile: pd.DataFrame, pairs: list[LabelledPair], top_n: int) -> pd.DataFrame:
    """One row per pair: best rank (and matcher) per group, found_without_family, only_with_family."""
    rows = []
    for p in pairs:
        g = profile[profile["pair_id"] == p.pair_id]
        blind, aware = g[g["group"] == FAMILY_BLIND], g[g["group"] == FAMILY_AWARE]
        rb, mb = _best(blind)
        ra, ma = _best(aware)
        found = rb is not None and rb <= top_n
        rows.append({"pair_id": p.pair_id, "label": p.label, "source": p.source,
                     "other_sources": ";".join(p.other_sources), "same_tree": p.same_tree,
                     "name_relation": p.name_relation,
                     "best_family_blind_rank": rb, "best_family_blind_matcher": mb,
                     "best_family_aware_rank": ra, "best_family_aware_matcher": ma,
                     "blocking_miss_both_directions": bool(len(g) and g["blocking_miss"].all()),
                     "found_without_family": found,
                     "only_with_family": (not found) and ra is not None and ra <= top_n})
    df = pd.DataFrame(rows)
    for c in ("best_family_blind_rank", "best_family_aware_rank"):
        df[c] = df[c].astype("Int64")
    return df


def stage_profile(cfg: Config, people=None, pairs: list[LabelledPair] | None = None,
                  encoders: dict[int, TrainedEncoder] | None = None, log=print
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_everything(cfg.seed)
    people = people if people is not None else load_population(cfg)
    index = indexer(people)
    if pairs is None:
        path = pairs_path(cfg)
        pairs = read_labels(path)
        if path == Path(cfg.rq2.labels_path):          # batch 2 next to batch 1 (ADR 0019)
            for extra in cfg.rq2.extra_labels_paths:
                pairs += read_labels(extra)
            if len({p.pair_id for p in pairs}) != len(pairs):
                raise SystemExit("duplicate pair_id across rq2.labels_path and rq2.extra_labels_paths")
        log(f"{len(pairs)} pairs read from {path}")
    kept = [p for p in pairs if p.a in index and p.b in index]
    if len(kept) < len(pairs):
        log(f"  {len(pairs) - len(kept)} pairs skipped: person not in the population")
    pairs = kept
    methods = profile_methods(cfg)
    cands = candidate_lists(pairs, index, people, cfg)
    needed = sorted(set(cands) | {c for lst in cands.values() for c in lst})
    wants_rgcn = any(m.startswith("rgcn_k") for m in methods)
    encoders = encoders if encoders is not None else (load_checkpoints(cfg, methods, log) if wants_rgcn else {})
    graph = build_graph(people, cfg.features) if encoders else None
    rankers = {}
    for m in methods:
        if m.startswith("rgcn_k") and int(m.removeprefix("rgcn_k")) not in encoders:
            continue
        rankers[m] = make_ranker(m, cfg, people, needed, encoders, graph)
        log(f"  ranker ready: {m}")
    top_n = cfg.rq2.profile_top_n
    profile = profile_rows(pairs, cands, methods, rankers, cfg.seed, top_n)
    summary = summarise_profile(profile, pairs, top_n)
    out = rq2_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    profile.to_csv(out / "profile.csv", index=False)
    summary.to_csv(out / "profile_summary.csv", index=False)
    log(f"{len(pairs)} pairs: found_without_family={int(summary['found_without_family'].sum())}, "
        f"only_with_family={int(summary['only_with_family'].sum())}; written to {out}")
    return profile, summary
