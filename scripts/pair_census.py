"""How many likely duplicate pairs does the whole database hold, by number of criteria hit?

Runs the old method's pairing over the WHOLE snapshot (ignored trees already excluded) with the
variant-aware candidate index, instead of identical full names only (`person_comparisons`):
  1. candidate pairs: every person against the library's variant-aware candidates (shared surname
     and at least one given name through original spelling, variant groups or FONEM; opposite known
     sexes dropped), same tree allowed. Each unordered pair is compared once.
  2. criteria: `comparer(..., variantes=True)` (the improved old method, `criteria_family_variants`)
     and, for pairs with at least --min-criteria variant criteria, the exact count
     (`criteria_family`). Seven criteria: birth, baptism, death, burial (own facts), marriage
     (spouse names), parents, children (relatives' names).
  3. tags that keep relatives from passing as duplicates (docs/PROGRESS.md, items 11-12):
       kin_distance   same tree only: graph distance 1..2 (parent, child, spouse; sibling, grandparent...)
       name_clash     a parent or child of one has the other's name (father and son with one name)
       year_gap       birth-year difference when both are known
  4. counts by n_criteria, with and without the kin tags, and the number of distinct people
     (connected components of pairs) at each threshold.

Outputs in --out (default results/pair_census; real keys, gitignored): `counts.csv`, `table.md`,
`pairs_min<N>.csv` (keys, counts, tags; no names), `components.csv`.

    uv run python scripts/pair_census.py --sample 2000        # quick timing run
    nohup uv run python scripts/pair_census.py > results/logs/pair_census.log 2>&1 &
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _realdata import md_table

from acadian_er.baselines.phonetic import fonem_code
from acadian_er.config import load_config
from acadian_er.data import load_population
from genealogie_acadienne import criteres_concordants
from genealogie_acadienne.commun.candidats import IndexCandidats
from genealogie_acadienne.commun.comparaison import METRIQUES, comparer
from genealogie_acadienne.commun.variantes import NiveauNom, cles_nom, meme_nom
from genealogie_acadienne.commun.voisinage import construire_adjacence, indexer

OWN = {"naissance", "bapteme", "deces", "sepulture"}

# set in the parent before forking, read by the workers
_PEOPLE: dict = {}
_INDEX: IndexCandidats | None = None
_ADJ: dict = {}
_MIN = 4
OWN_FNS = [f for f in METRIQUES if f.__name__.removeprefix("comparer_") in OWN]
N_FAMILY = 3                  # marriage, parents, children: a pair with no own-fact criterion hits at most 3


@lru_cache(maxsize=None)
def _keys(name: str):
    return cles_nom(name, None)


def _name_clash(a, b) -> bool:
    """A parent or child of `a` has `b`'s name, or the other way round (father and son, same name)."""
    for x, y in ((a, b), (b, a)):
        if not y.nom_norm:
            continue
        ky = _keys(y.nom_complet)
        for r in x.parents + x.enfants:
            if r.get("nom_norm") and (r["nom_norm"] == y.nom_norm
                                      or meme_nom(_keys(r.get("nom") or ""), ky, NiveauNom.SOUS_ENSEMBLE)):
                return True
    return False


def _kin_distance(ka, kb, max_d: int = 2) -> int | None:
    """Graph distance between two people of one tree, up to max_d, else None."""
    if ka[0] != kb[0]:
        return None
    frontier, seen = {ka}, {ka}
    for d in range(1, max_d + 1):
        nxt = set()
        for k in frontier:
            for _, n in _ADJ.get(k, ()):
                if n not in seen:
                    nxt.add(n)
        if kb in nxt:
            return d
        seen |= nxt
        frontier = nxt
    return None


def _candidate_pairs(key, cache: dict):
    """Pairs (key, other) for this person's candidates, each unordered pair emitted once."""
    mine = cache.setdefault(key, _INDEX.candidats(_PEOPLE[key]))
    for other in mine:
        if other < key:
            theirs = cache.get(other)
            if theirs is None:
                theirs = cache[other] = _INDEX.candidats(_PEOPLE[other])
            if key in theirs:           # the other side emits it
                continue
        yield key, other


def _work(keys):
    cache: dict = {}
    counts: Counter = Counter()
    kept = []
    for key in keys:
        for ka, kb in _candidate_pairs(key, cache):
            a, b = _PEOPLE[ka], _PEOPLE[kb]
            same_tree = ka[0] == kb[0]
            if _MIN > N_FAMILY:
                # cheap pre-check: the four own-fact criteria first; with none, the pair cannot reach _MIN
                own = {r["metrique"]: r for r in (f(a, b) for f in OWN_FNS)}
                if not criteres_concordants(own):
                    counts[("no_own", 0, same_tree)] += 1
                    continue
            conc = criteres_concordants(comparer(a, b, variantes=True))
            n_var = len(conc)
            counts[("variants", n_var, same_tree)] += 1
            if n_var < _MIN:
                continue
            n_exact = len(criteres_concordants(comparer(a, b)))
            counts[("exact", n_exact, same_tree)] += 1
            kd = _kin_distance(ka, kb) if same_tree else None
            clash = _name_clash(a, b)
            kin = kd is not None or clash
            counts[("variants_not_kin", n_var, same_tree)] += 0 if kin else 1
            ya, yb = a.faits.get("BIRT"), b.faits.get("BIRT")
            kept.append((ka[0], ka[1], kb[0], kb[1], n_var, n_exact,
                         sum(c in OWN for c in conc), n_var - sum(c in OWN for c in conc),
                         same_tree, kd, clash, abs(ya - yb) if ya and yb else None, "+".join(conc)))
    return counts, kept


COLS = ["tree_a", "id_a", "tree_b", "id_b", "n_variants", "n_exact", "n_own", "n_family",
        "same_tree", "kin_distance", "name_clash", "year_gap", "criteria"]


def _components(df: pd.DataFrame) -> int:
    """Number of connected components and people in them, over the pairs of `df`."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in df.itertuples():
        parent[find((r.tree_a, r.id_a))] = find((r.tree_b, r.id_b))
    roots = {find(x) for x in list(parent)}
    return len(roots), len(parent)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rq1_webtrees.yaml")
    ap.add_argument("--out", default="results/pair_census")
    ap.add_argument("--sample", type=int, default=0, help="only the first N people as queries (timing)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-criteria", type=int, default=4,
                    help="count and keep pairs with at least this many criteria; above 3, pairs with no "
                         "own-fact criterion are skipped unseen (they cannot reach it), which is much faster")
    args = ap.parse_args()
    global _PEOPLE, _INDEX, _ADJ, _MIN
    _MIN = args.min_criteria

    cfg = load_config(args.config)
    t0 = time.time()
    people = load_population(cfg)
    _PEOPLE = indexer(people)
    _ADJ = construire_adjacence(_PEOPLE)
    _INDEX = IndexCandidats(people, variantes=True, phonetique=fonem_code)
    print(f"{len(_PEOPLE)} people loaded and indexed in {time.time() - t0:.0f} s", flush=True)

    keys = sorted(_PEOPLE)
    if args.sample:
        keys = keys[:: max(1, len(keys) // args.sample)][: args.sample]
    chunks = [keys[i::200] for i in range(200)]       # interleaved: balanced, cache hits within a chunk
    counts: Counter = Counter()
    kept: list = []
    t1 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, (c, k) in enumerate(pool.imap_unordered(_work, chunks), 1):
            counts.update(c)
            kept.extend(k)
            if i % 10 == 0:
                done = sum(v for key, v in counts.items() if key[0] == "variants")
                print(f"chunk {i}/200, {done} pairs compared, {time.time() - t1:.0f} s", flush=True)
    print(f"done in {time.time() - t1:.0f} s", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"scope": s, "n_criteria": n, "same_tree": t, "pairs": v} for (s, n, t), v in sorted(counts.items())]
    pd.DataFrame(rows).to_csv(out / "counts.csv", index=False)
    df = pd.DataFrame(kept, columns=COLS)
    df.to_csv(out / f"pairs_min{_MIN}.csv", index=False)

    def tally(scope):
        t = defaultdict(int)
        for (s, n, same), v in counts.items():
            if s == scope:
                t[n] += v
        return t

    allv, notkin, exact = tally("variants"), tally("variants_not_kin"), tally("exact")
    table = []
    for n in range(7, _MIN - 1, -1):
        table.append({"criteria hit": n, "pairs (variants)": allv.get(n, 0),
                      "of those not kin-tagged": notkin.get(n, 0), "pairs (exact criteria)": exact.get(n, 0)})
    compared = sum(v for (sc, _, _), v in counts.items() if sc in ("variants", "no_own"))
    cum = []
    for th in range(7, _MIN - 1, -1):
        sel = df[df.n_variants >= th]
        clean = sel[(sel.kin_distance.isna()) & (~sel.name_clash.astype(bool))]
        for label, d in (("all", sel), ("not kin-tagged", clean)):
            comp, ppl = _components(d) if len(d) else (0, 0)
            cum.append({"at least": th, "set": label, "pairs": len(d),
                        "cross-tree": int((~d.same_tree.astype(bool)).sum()),
                        "same-tree": int(d.same_tree.astype(bool).sum()),
                        "people": ppl, "clusters": comp})
    md = (f"# Pair census\n\n{compared} candidate pairs compared (each unordered pair once); "
          f"counts below are for {_MIN}+ criteria.\n\n" + md_table(pd.DataFrame(table)) + "\n\n## At least N criteria\n\n"
          + md_table(pd.DataFrame(cum)) + "\n")
    (out / "table.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
