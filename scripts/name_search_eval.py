"""How well do name keys find the same person, and how much noise do they bring?

One table for the report and for the Centre acadien. Encoders (each maps a person to a
set of SURNAME keys and a set of GIVEN-NAME keys; dit aliases count as surnames and as
given names, as in the library's blocking):

  exact              the normalised words themselves
  variants           the library's variant keys (`cles_noms_famille`, `cles_prenoms`)
  graded             the library's graded comparison (FONEM as phonetic code). As a KEY set (bucket sizes,
                     relatives): original spelling + variant keys + FONEM codes, the same keys as the
                     variant-aware candidate index. As a PAIR test (match rates): surname level >=
                     PHONETIQUE and given-name level >= PARTIEL (at least one given name in common)
  soundex, daitch_mokotoff, fonem, double_metaphone   the phonetic baselines
  beider_morse       abydos BeiderMorse (language detected, approximate matching); opt-in, slow

Sets of same-person pairs (all outside the ignored trees):
  old_method   `person_comparisons`, n_criteria >= --min-criteria. BIASED: the old
               method only compared people with IDENTICAL normalised full names.
  structural_exact_parents   (name-selected, biased) different trees, same sex and birth year, same
               father's and mother's full names. Choosing by identical parents' names favours trees
               that write names consistently, so it understates what variant / phonetic keys add.
  shared_citation   (name-independent) cross-tree records citing the same source title, PAGE, event and
               full date (library `paires_meme_citation`).
  same_marriage     (name-independent) cross-tree couples with the same exact marriage date; paired
               persons have the same sex and birth year, spouses' birth years agree when both known.
  tier1_clones --n-clones real people, name-perturbed with the benchmark's tier-1 rule
               (this tier is about to be redefined; label results accordingly).

Per encoder and set: the share of pairs sharing >= 1 surname key, >= 1 given-name key,
and both (= recall as a search key). Bucket size = how many OTHER people share a key
(the noise a search returns): surname-level over the whole population, name-level
(surname and given name) over a seeded sample of --bucket-sample people.

Also lists, per encoder, the surname-spelling pairs it merges that the library's
variant key does not, and the ones it misses (CSV).

Relatives: for every pair set the same encoders are applied to the father's, mother's and spouse's
names (the corresponding relative on each side, when both exist; with several spouses, any pairing
counts; for same_marriage the spouse is the one of the matched marriage). Outputs: summary.csv,
pair_sets.csv, table.md, sample_<set>.csv (40 seeded pairs with names: gitignored real data).

    uv run python scripts/name_search_eval.py --config configs/rq1_webtrees.yaml --out results/name_search_unbiased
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
from acadian_er.baselines.name_pairs import citation_pairs, same_marriage_pairs
from acadian_er.baselines.phonetic import ENCODERS, fonem_code, name_codes, surname_words
from acadian_er.benchmark.tiers import t1_name
from acadian_er.config import load_config
from acadian_er.data import load_population
from acadian_er.evaluation.report import write_manifest
from genealogie_acadienne import Personne
from genealogie_acadienne.commun.variantes import (
    NiveauNom, cle_nom_famille, cles_nom, cles_noms_famille, cles_prenoms, comparer_cles, nom_famille_probable,
)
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


def graded_keys(p: Personne) -> Keys:
    """Keys of the graded comparison: for each name, original spellings, variant keys, FONEM codes."""
    surn: set[str] = set()
    givn: set[str] = set()
    for nom, famille in _names(p):
        k = cles_nom(nom, famille)
        surn |= k.textes_famille | k.cles_noms_famille | {fonem_code(t) for t in k.textes_famille}
        givn |= k.prenoms | k.cles_prenoms | {fonem_code(t) for t in k.prenoms}
    return frozenset(x for x in surn if x), frozenset(x for x in givn if x)


def graded_pair_hits(x: Personne, y: Personne) -> tuple[bool, bool]:
    """(surname hit, given-name hit) of the graded comparison of two people's own names."""
    r = comparer_cles(cles_nom(x.nom_complet, x.nom_famille or None),
                      cles_nom(y.nom_complet, y.nom_famille or None), fonem_code)
    return r.noms_famille >= NiveauNom.PHONETIQUE, r.prenoms >= NiveauNom.PARTIEL


def key_fn(name: str) -> KeyFn:
    if name == "variants":
        return variant_keys
    if name == "graded":
        return graded_keys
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
        if what is None:
            kinds["not perturbed (excluded)"] += 1
            continue
        kinds[what.split(" ")[0] + " " + what.split(" ")[1]] += 1
        pairs.append((p, clone))
    return pairs, {"pairs_used": len(pairs), **dict(kinds)}


def match_rates(pairs: list, fn: KeyFn) -> dict[str, float]:
    s = g = b = 0
    for x, y in pairs:
        if fn is graded_keys:
            hit_s, hit_g = graded_pair_hits(x, y)
        else:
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


def relatives(p: Personne, role: str, index: dict, spouse: Personne | None = None, use_spouse: bool = False) -> list[Personne]:
    if role == "spouse":
        if use_spouse:
            return [spouse] if spouse is not None else []
        return proches_par_role(p, index)["conjoints"]
    return proches_par_role(p, index)["pere" if role == "father" else "mere"]


def relative_rates(pairs: list, role: str, index: dict, keys: list[Keys], pos: dict[Cle, int],
                   spouses: dict | None = None) -> dict[str, float]:
    n = hit = ident = 0
    for x, y in pairs:
        sp = spouses.get((cle(x), cle(y))) if spouses else None
        la = relatives(x, role, index, sp[0] if sp else None, bool(spouses))
        lb = relatives(y, role, index, sp[1] if sp else None, bool(spouses))
        if not la or not lb:
            continue
        n += 1
        ident += any(u.nom_norm and u.nom_norm == v.nom_norm for u in la for v in lb)
        hit += any(keys[pos[cle(u)]][0] & keys[pos[cle(v)]][0] and keys[pos[cle(u)]][1] & keys[pos[cle(v)]][1]
                   for u in la for v in lb)
    return {"n": n, "both": hit / max(n, 1), "identical": ident / max(n, 1)}


def describe(p: Personne, index: dict, matched: Personne | None = None) -> dict:
    roles = proches_par_role(p, index)
    mar = "; ".join(f"{m.get('date') or m.get('annee')} @ {m.get('lieu') or ''}" for m in p.mariages)
    return {"tree": p.tree_id, "id": p.person_id, "name": p.nom_complet, "alt_names": " | ".join(p.noms_alternatifs), "sex": p.sexe,
            "birth": f"{p.dates.get('BIRT') or p.faits.get('BIRT')} @ {p.lieux.get('BIRT') or ''}", "marriages": mar,
            "father": " | ".join(q.nom_complet for q in roles["pere"]), "mother": " | ".join(q.nom_complet for q in roles["mere"]),
            "spouses": " | ".join(q.nom_complet for q in roles["conjoints"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rq1_webtrees.yaml")
    ap.add_argument("--out", default="results/name_search")
    ap.add_argument("--min-criteria", type=int, default=4)
    ap.add_argument("--n-clones", type=int, default=2000)
    ap.add_argument("--bucket-sample", type=int, default=10000)
    ap.add_argument("--max-group", type=int, default=4)
    ap.add_argument("--sample-pairs", type=int, default=40)
    # beider_morse is opt-in: on the full population it ran for more than 10 minutes without finishing.
    default_encoders = [e for e in WORD_ENCODERS if e != "beider_morse"]
    ap.add_argument("--encoders", nargs="*", default=default_encoders[:1] + ["variants", "graded"] + default_encoders[1:])
    args = ap.parse_args()
    cfg = load_config(args.config)
    t0 = time.time()
    population = load_population(cfg)
    people = {cle(p): p for p in population}
    ignored = ignored_tree_ids(cfg.data.parquet_dir)
    assert not any(k[0] in ignored for k in people), "the snapshot should not hold ignored trees"
    print(f"{len(population):,} people loaded in {time.time() - t0:.0f} s")

    from genealogie_acadienne.donnees.source_parquet import TABLES_PAR_DEFAUT, ouvrir_connexion
    from genealogie_acadienne.pipeline.trouver_erreurs import paires_meme_citation
    with ouvrir_connexion(cfg.data.parquet_dir, tuple(TABLES_PAR_DEFAUT) + ("sources",)) as conn:
        cit_df = paires_meme_citation(conn, memes_arbres=False)

    sets: dict[str, list] = {}
    sets["old_method"], info_old = old_method_pairs(Path(cfg.data.parquet_dir), ignored, args.min_criteria, people)
    sets["structural_exact_parents"], info_str = structural_pairs(population)
    sets["shared_citation"], info_cit = citation_pairs(cit_df, people, args.max_group)
    mar4, info_mar = same_marriage_pairs(population, args.max_group)
    sets["same_marriage"] = [(a, b) for a, b, _, _ in mar4]
    spouses = {(cle(a), cle(b)): (sa, sb) for a, b, sa, sb in mar4}
    sets["tier1_clones"], info_t1 = tier1_pairs(population, cfg, args.n_clones, cfg.seed)
    infos = {"old_method": info_old, "structural_exact_parents (name-selected, biased)": info_str,
             "shared_citation (name-independent)": info_cit, "same_marriage (name-independent)": info_mar, "tier1_clones": info_t1}
    for name in ("shared_citation", "same_marriage"):
        info = infos[f"{name} (name-independent)"]
        info["identical_full_name"] = float(np.mean([a.nom_norm == b.nom_norm for a, b in sets[name]]))
    print(infos)

    index = {cle(p): p for p in population}
    pos = {cle(p): i for i, p in enumerate(population)}
    rel_sets = [s for s in sets if s not in ("old_method", "tier1_clones")]
    rng = random.Random(cfg.seed)
    sample = rng.sample(range(len(population)), min(args.bucket_sample, len(population)))
    samples = {s: random.Random(cfg.seed).sample(sets[s], min(args.sample_pairs, len(sets[s]))) for s in ("shared_citation", "same_marriage")}
    sample_match: dict[str, dict[int, dict]] = {s: {i: {} for i in range(len(v))} for s, v in samples.items()}
    rows = []
    rel_stats: dict = {}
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
        for sname in rel_sets:
            for role in ("father", "mother", "spouse"):
                r = relative_rates(sets[sname], role, index, keys, pos, spouses if sname == "same_marriage" and role == "spouse" else None)
                row[f"{sname}_{role}_both"] = r["both"]
                rel_stats[(sname, role)] = r
        for sname, pairs in samples.items():
            for i, (x, y) in enumerate(pairs):
                (sx, gx), (sy, gy) = fn(x), fn(y)
                sample_match[sname][i][f"match_{name}"] = bool(sx & sy) and bool(gx & gy)
        rows.append(row)
        print(f"  {name}: {time.time() - t:.0f} s")
        del keys
    summary = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)

    ps = []
    for sname, pairs in sets.items():
        d = {"set": sname, "pairs": len(pairs), "identical_own_name": float(np.mean([a.nom_norm == b.nom_norm for a, b in pairs]))}
        for role in ("father", "mother", "spouse"):
            if (sname, role) in rel_stats:
                d[f"{role}_pairs"] = rel_stats[(sname, role)]["n"]
                d[f"{role}_identical"] = rel_stats[(sname, role)]["identical"]
        ps.append(d)
    pd.DataFrame(ps).to_csv(out / "pair_sets.csv", index=False)

    for sname, pairs in samples.items():
        recs = []
        for i, (x, y) in enumerate(pairs):
            rec = {"pair": i, **{f"a_{k}": v for k, v in describe(x, index).items()}, **{f"b_{k}": v for k, v in describe(y, index).items()},
                   "identical_own_name": x.nom_norm == y.nom_norm, **sample_match[sname][i]}
            recs.append(rec)
        pd.DataFrame(recs).to_csv(out / f"sample_{sname}.csv", index=False)

    spell = spelling_pairs(population, [e for e in args.encoders if e not in ("exact", "variants", "graded")])
    spell["weight"] = spell["people_a"] + spell["people_b"]
    spell.sort_values(["encoder", "kind", "weight"], ascending=[True, True, False]).to_csv(out / "spelling_pairs.csv", index=False)

    labels = {"old_method": "old-method (identical names)", "structural_exact_parents": "structural_exact_parents (name-selected, biased)",
              "shared_citation": "shared_citation", "same_marriage": "same_marriage", "tier1_clones": "tier-1 clones"}
    lines = ["# Name search by encoder\n", "## Pair sets (identical own-name rate = the bias indicator)\n"]
    pst = pd.DataFrame(ps)
    pst["set"] = pst["set"].map(labels)
    pst["identical_own_name"] = pst["identical_own_name"].map(pct)
    for c in [c for c in pst.columns if c.endswith("_identical")]:
        pst[c] = pst[c].map(lambda v: "" if pd.isna(v) else pct(v))
    lines.append(md_table(pst.astype(object).where(pst.notna(), "").map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else v)))
    lines.append("\n## Own names: share of pairs sharing a surname key / a given-name key / both (= recall)\n")
    table = pd.DataFrame({"encoder": summary["encoder"]})
    for sname, label in labels.items():
        for k, short in (("surname", "surn"), ("given", "givn"), ("both", "both")):
            table[f"{sname} {short}"] = summary[f"{sname}_{k}"].map(pct)
    lines.append(md_table(table))
    lines.append("\n## Relatives: share of pairs whose father / mother / spouse share a surname and a given-name key (only pairs where both sides have that relative)\n")
    rel = pd.DataFrame({"encoder": summary["encoder"]})
    for sname in rel_sets:
        for role in ("father", "mother", "spouse"):
            rel[f"{sname} {role} (n={rel_stats[(sname, role)]['n']})"] = summary[f"{sname}_{role}_both"].map(pct)
    lines.append(md_table(rel))
    lines.append("\n## Noise (other people sharing a key)\n")
    noise = pd.DataFrame({"encoder": summary["encoder"],
                          "surname bucket med / p90": [f"{m:.0f} / {q:.0f}" for m, q in zip(summary["surname_bucket_median"], summary["surname_bucket_p90"])],
                          "name bucket med / p90": [f"{m:.0f} / {q:.0f}" for m, q in zip(summary["name_bucket_median"], summary["name_bucket_p90"])]})
    lines.append(md_table(noise))
    lines.append("\n## Pair-set construction\n")
    lines += [f"- {k}: {v}" for k, v in infos.items()]
    lines.append("\n## Surname spelling pairs vs the library variant key (spellings with >= 3 people)\n")
    counts = spell.groupby(["encoder", "kind"]).apply(lambda g: len(g) if g.name[1] != "agree" else int(g["people_a"].sum()),
                                                      include_groups=False).unstack().fillna(0).astype(int).reset_index()
    lines.append(md_table(counts))
    (out / "table.md").write_text("\n".join(lines) + "\n")
    write_manifest(cfg, out, stage="name_search_eval", args=vars(args), infos=infos)
    print("\n".join(lines))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
