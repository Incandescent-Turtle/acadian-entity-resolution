"""How well do name keys find the same person, and how much noise do they bring?

One table for the report and for the Centre acadien. Encoders (each maps a person to a
set of SURNAME keys and a set of GIVEN-NAME keys; dit aliases count as surnames and as
given names, as in the library's blocking):

  exact              the normalised words themselves
  variants           the library's variant keys (`cles_noms_famille`, `cles_prenoms`)
  soundex, daitch_mokotoff, fonem, double_metaphone   the phonetic baselines
  beider_morse       abydos BeiderMorse (language detected, approximate matching); opt-in, slow

Three sets of same-person pairs (all outside the ignored trees):
  old_method   `person_comparisons`, n_criteria >= --min-criteria. BIASED: the old
               method only compared people with IDENTICAL normalised full names.
  structural   structurally matched pairs (unlabelled, noisy), made here: different trees, same sex and
               birth year, same father's and mother's full names (own name unconstrained).
  tier1_clones --n-clones real people, name-perturbed with the benchmark's tier-1 rule
               (this tier is about to be redefined; label results accordingly).

Per encoder and set: the share of pairs sharing >= 1 surname key, >= 1 given-name key,
and both (= recall as a search key). Bucket size = how many OTHER people share a key
(the noise a search returns): surname-level over the whole population, name-level
(surname and given name) over a seeded sample of --bucket-sample people.

Also lists, per encoder, the surname-spelling pairs it merges that the library's
variant key does not, and the ones it misses (CSV).

    uv run python scripts/name_search_eval.py --config configs/rq1_webtrees.yaml
"""

from __future__ import annotations

import argparse
import copy
import itertools
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from _realdata import ignored_tree_ids, md_table, pct
from abydos.phonetic import BeiderMorse
from acadian_er.baselines.phonetic import ENCODERS, name_codes, surname_words
from acadian_er.benchmark.tiers import t1_name
from acadian_er.config import load_config
from acadian_er.data import load_population
from acadian_er.evaluation.report import write_manifest
from genealogie_acadienne import Personne
from genealogie_acadienne.commun.variantes import cle_nom_famille, cles_noms_famille, cles_prenoms, nom_famille_probable
from genealogie_acadienne.commun.voisinage import Cle, cle, indexer, proches_par_role

Keys = tuple[frozenset[str], frozenset[str]]
KeyFn = Callable[[Personne], Keys]
WordEncoder = Callable[[str], frozenset[str]]

_bm = BeiderMorse()
WORD_ENCODERS: dict[str, WordEncoder] = {
    "exact": lambda w: frozenset([w]),
    **ENCODERS,
    "beider_morse": lambda w: frozenset(_bm.encode(w).split()),
}


def _names(p: Personne) -> list[tuple[str, str]]:
    """(full name, surname) of the record's name and of its alternative names."""
    return [(n, nom_famille_probable(n, p.nom_famille if n == p.nom_complet else ""))
            for n in [p.nom_complet, *p.noms_alternatifs]]


def variant_keys(p: Personne) -> Keys:
    surn: set[str] = set()
    givn: set[str] = set()
    for nom, famille in _names(p):
        surn |= cles_noms_famille(famille, nom)
        givn |= cles_prenoms(nom, famille)
    return frozenset(surn), frozenset(givn)


def key_fn(name: str) -> KeyFn:
    if name == "variants":
        return variant_keys
    enc = lru_cache(maxsize=None)(WORD_ENCODERS[name])
    return lambda p: name_codes(p, enc)


# ------------------------------------------------------------------ ground truth
def old_method_pairs(pq: Path, ignored: set[int], min_criteria: int, people: dict[Cle, Personne]) -> tuple[list, dict]:
    pc = pd.read_parquet(pq / "person_comparisons.parquet")
    info = {"rows": len(pc)}
    pc = pc[pc["n_criteria"] >= min_criteria]
    info["with_min_criteria"] = len(pc)
    pc = pc[~pc["tree_id_a"].isin(ignored) & ~pc["tree_id_b"].isin(ignored)]
    info["outside_ignored_trees"] = len(pc)
    seen, pairs = set(), []
    for r in pc.itertuples():
        a, b = (int(r.tree_id_a), str(r.person_id_a)), (int(r.tree_id_b), str(r.person_id_b))
        if (a, b) in seen or (b, a) in seen or a not in people or b not in people:
            continue
        seen.add((a, b))
        pairs.append((people[a], people[b]))
    info["pairs_used"] = len(pairs)
    info["identical_full_name"] = float(np.mean([a.nom_norm == b.nom_norm for a, b in pairs]))
    return pairs, info


def structural_pairs(population: list[Personne], max_group: int = 4) -> tuple[list, dict]:
    index = indexer(population)
    groups: dict[tuple, list[Personne]] = defaultdict(list)
    for p in population:
        birth = p.faits.get("BIRT")
        if not birth or p.sexe not in ("M", "F"):
            continue
        roles = proches_par_role(p, index)
        if len(roles["pere"]) != 1 or len(roles["mere"]) != 1:
            continue
        father, mother = roles["pere"][0].nom_norm, roles["mere"][0].nom_norm
        if father and mother:
            groups[(father, mother, birth, p.sexe)].append(p)
    pairs = [(a, b) for g in groups.values() if 2 <= len(g) <= max_group
             for a, b in itertools.combinations(g, 2) if a.tree_id != b.tree_id]
    return pairs, {"pairs_used": len(pairs), "identical_full_name": float(np.mean([a.nom_norm == b.nom_norm for a, b in pairs]))}


def tier1_pairs(population: list[Personne], cfg, n: int, seed: int) -> tuple[list, dict]:
    rng = random.Random(seed)
    sample = rng.sample([p for p in population if p.nom_complet], n)
    pairs, kinds = [], Counter()
    for p in sample:
        clone = copy.deepcopy(p)
        what = t1_name({cle(clone): clone}, cle(clone), rng, cfg.benchmark)
        if what.startswith("no name perturbation"):
            kinds["not perturbed (excluded)"] += 1
            continue
        kinds[what.split(" ")[0] + " " + what.split(" ")[1]] += 1
        pairs.append((p, clone))
    return pairs, {"pairs_used": len(pairs), **dict(kinds)}


def match_rates(pairs: list, fn: KeyFn) -> dict[str, float]:
    s = g = b = 0
    for x, y in pairs:
        (sx, gx), (sy, gy) = fn(x), fn(y)
        hit_s, hit_g = bool(sx & sy), bool(gx & gy)
        s += hit_s
        g += hit_g
        b += hit_s and hit_g
    n = max(len(pairs), 1)
    return {"surname": s / n, "given": g / n, "both": b / n}


# ------------------------------------------------------------------ bucket sizes
def bucket_sizes(keys: list[Keys], sample: list[int]) -> tuple[np.ndarray, np.ndarray]:
    by_surn: dict[str, set[int]] = defaultdict(set)
    for i, (s, _) in enumerate(keys):
        for k in s:
            by_surn[k].add(i)
    surn_cache: dict[frozenset, int] = {}
    sizes_s = []
    for s, _ in keys:                                   # whole population
        if s not in surn_cache:
            surn_cache[s] = len(set().union(*(by_surn[k] for k in s))) if s else 0
        sizes_s.append(max(surn_cache[s] - 1, 0) if s else 0)
    name_cache: dict[Keys, int] = {}
    sizes_n = []
    for i in sample:                                    # sample
        s, g = keys[i]
        if (s, g) not in name_cache:
            cands = set().union(*(by_surn[k] for k in s)) if s else set()
            name_cache[(s, g)] = sum(1 for c in cands if keys[c][1] & g)
        sizes_n.append(max(name_cache[(s, g)] - 1, 0) if g else 0)
    return np.array(sizes_s), np.array(sizes_n)


# ------------------------------------------------------------------ spelling pairs
def spelling_pairs(population: list[Personne], encoders: list[str], min_people: int = 3) -> pd.DataFrame:
    """Surname spellings (>= min_people people) that an encoder merges but the library's variant key
    does not (`extra`), or that share a variant key but the encoder keeps apart (`missed`)."""
    count = Counter(w[0] for p in population if (w := surname_words(p)))
    words = sorted(w for w, c in count.items() if c >= min_people)
    by_variant: dict[str, list[str]] = defaultdict(list)
    for w in words:
        by_variant[cle_nom_famille(w)].append(w)
    rows = []
    for name in encoders:
        enc = WORD_ENCODERS[name]
        codes = {w: enc(w) for w in words}
        by_code: dict[str, list[str]] = defaultdict(list)
        for w, cs in codes.items():
            for c in cs:
                by_code[c].append(w)
        merged = {tuple(sorted(pr)) for ws in by_code.values() for pr in itertools.combinations(ws, 2)}
        same_variant = {tuple(sorted(pr)) for ws in by_variant.values() for pr in itertools.combinations(ws, 2)}
        for kind, pairs in (("extra", merged - same_variant), ("missed", same_variant - merged)):
            for a, b in pairs:
                rows.append({"encoder": name, "kind": kind, "spelling_a": a, "spelling_b": b,
                             "people_a": count[a], "people_b": count[b]})
        rows.append({"encoder": name, "kind": "agree", "spelling_a": "", "spelling_b": "",
                     "people_a": len(merged & same_variant), "people_b": 0})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rq1_webtrees.yaml")
    ap.add_argument("--out", default="results/name_search")
    ap.add_argument("--min-criteria", type=int, default=4)
    ap.add_argument("--n-clones", type=int, default=2000)
    ap.add_argument("--bucket-sample", type=int, default=10000)
    # beider_morse is opt-in: on the full population it ran for more than 10 minutes without finishing.
    default_encoders = [e for e in WORD_ENCODERS if e != "beider_morse"]
    ap.add_argument("--encoders", nargs="*", default=default_encoders[:1] + ["variants"] + default_encoders[1:])
    args = ap.parse_args()
    cfg = load_config(args.config)
    t0 = time.time()
    population = load_population(cfg)
    people = {cle(p): p for p in population}
    ignored = ignored_tree_ids(cfg.data.parquet_dir)
    assert not any(k[0] in ignored for k in people), "the snapshot should not hold ignored trees"
    print(f"{len(population):,} people loaded in {time.time() - t0:.0f} s")

    sets = {}
    sets["old_method"], info_old = old_method_pairs(Path(cfg.data.parquet_dir), ignored, args.min_criteria, people)
    sets["structural"], info_str = structural_pairs(population)
    sets["tier1_clones"], info_t1 = tier1_pairs(population, cfg, args.n_clones, cfg.seed)
    infos = {"old_method": info_old, "structural": info_str, "tier1_clones": info_t1}
    print(infos)

    rng = random.Random(cfg.seed)
    sample = rng.sample(range(len(population)), min(args.bucket_sample, len(population)))
    rows = []
    for name in args.encoders:
        t = time.time()
        fn = key_fn(name)
        keys = [fn(p) for p in population]
        sizes_s, sizes_n = bucket_sizes(keys, sample)
        row: dict = {"encoder": name,
                     "no_surname_key": int(sum(1 for s, _ in keys if not s)), "no_given_key": int(sum(1 for _, g in keys if not g)),
                     "surname_bucket_median": float(np.median(sizes_s)), "surname_bucket_p90": float(np.percentile(sizes_s, 90)),
                     "name_bucket_median": float(np.median(sizes_n)), "name_bucket_p90": float(np.percentile(sizes_n, 90)),
                     "keys_per_person_surname": float(np.mean([len(s) for s, _ in keys]))}
        for sname, pairs in sets.items():
            for k, v in match_rates(pairs, fn).items():
                row[f"{sname}_{k}"] = v
        rows.append(row)
        print(f"  {name}: {time.time() - t:.0f} s")
        del keys
    summary = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)

    spell = spelling_pairs(population, [e for e in args.encoders if e not in ("exact", "variants")])
    spell["weight"] = spell["people_a"] + spell["people_b"]
    spell.sort_values(["encoder", "kind", "weight"], ascending=[True, True, False]).to_csv(out / "spelling_pairs.csv", index=False)

    table = pd.DataFrame({"encoder": summary["encoder"]})
    for sname, label in (("old_method", "A old-method pairs"), ("structural", "B structurally matched pairs"), ("tier1_clones", "C tier-1 clones")):
        n = len(sets[sname])
        for k, short in (("surname", "surn"), ("given", "givn"), ("both", "both")):
            table[f"{label} {short} (n={n})" if short == "surn" else f"{label} {short}"] = summary[f"{sname}_{k}"].map(pct)
    table["surname bucket med / p90"] = [f"{m:.0f} / {q:.0f}" for m, q in zip(summary["surname_bucket_median"], summary["surname_bucket_p90"])]
    table["name bucket med / p90"] = [f"{m:.0f} / {q:.0f}" for m, q in zip(summary["name_bucket_median"], summary["name_bucket_p90"])]
    lines = ["# Name search by encoder\n", md_table(table), "\n## Pair sets\n"]
    lines += [f"- {k}: {v}" for k, v in infos.items()]
    lines.append("\n## Surname spelling pairs vs the library variant key (spellings with >= 3 people)\n")
    counts = spell.groupby(["encoder", "kind"]).apply(lambda g: len(g) if g.name[1] != "agree" else int(g["people_a"].sum()),
                                                      include_groups=False).unstack().fillna(0).astype(int).reset_index()
    lines.append(md_table(counts))
    for (enc, kind), g in spell[spell["kind"] != "agree"].groupby(["encoder", "kind"]):
        top = g.sort_values("weight", ascending=False).head(3)
        lines.append(f"- {enc} {kind}: " + "; ".join(f"{a}/{b}" for a, b in zip(top["spelling_a"], top["spelling_b"])))
    (out / "table.md").write_text("\n".join(lines) + "\n")
    write_manifest(cfg, out, stage="name_search_eval", args=vars(args), infos=infos)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
