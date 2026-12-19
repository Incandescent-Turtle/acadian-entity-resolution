"""How much family a k-hop context holds, and how the two sides of a real match overlap.

Two counts for the report (RQ1 and RQ2 both read the family as the people within k links):
  growth   size of the k-hop neighbourhood (people within k links, the person excluded) for a random
           sample of linked people, overall and by number of siblings (full or half, through a shared
           parent). Answers: how fast does k grow in large families?
  overlap  for the hand-labelled true matches, whether the two records' families can be compared at
           all: which parents each record holds (father, mother) and whether the two records share a
           relative at k=1 (a parent, a spouse or a child with a matching name, graded name comparison
           with variants). Answers: does k help when one record holds the father's line and the other
           the mother's?
Outputs counts only (no names or keys) in --out (default results/family_context).

    uv run python scripts/family_context.py --config configs/rq2_profile.yaml
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd

from genealogie_acadienne.commun.variantes import NiveauNom, comparer_noms
from genealogie_acadienne.commun.voisinage import construire_adjacence, indexer, liens_de, voisinage

from acadian_er.config import load_config
from acadian_er.data import load_population
from acadian_er.rq2 import read_labels


def sibling_count(p, index) -> int:
    sibs = set()
    for _, parent in (l for l in liens_de(p) if l[0] == "enfant_de"):
        if parent in index:
            sibs |= {c for r, c in liens_de(index[parent]) if r == "parent_de"}
    sibs.discard((int(p.tree_id), str(p.person_id)))
    return len(sibs)


def growth(people, index, adjacence, n: int, seed: int, ks=(1, 2, 3)) -> pd.DataFrame:
    import random
    rng = random.Random(seed)
    linked = [c for c in index if adjacence[c]]
    sample = rng.sample(linked, min(n, len(linked)))
    rows = []
    for c in sample:
        d = voisinage(c, index, max(ks), adjacence)
        row = {"n_siblings": sibling_count(index[c], index)}
        for k in ks:
            row[f"k{k}"] = sum(1 for v in d.values() if 0 < v <= k)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["siblings"] = pd.cut(df["n_siblings"], [-1, 0, 3, 7, 1000], labels=["0", "1-3", "4-7", "8+"])
    return df


def summarise_growth(df: pd.DataFrame) -> pd.DataFrame:
    def stats(g):
        out = {"people": len(g)}
        for k in ("k1", "k2", "k3"):
            out[f"{k}_median"] = float(g[k].median())
            out[f"{k}_p90"] = float(g[k].quantile(0.9))
        return pd.Series(out)
    allrow = stats(df).to_frame("all").T
    by = df.groupby("siblings", observed=True).apply(stats, include_groups=False)
    return pd.concat([allrow, by])


def parent_roles(p, index) -> frozenset[str]:
    """Which parents the record holds: subset of {father, mother, unknown-sex parent}."""
    roles = set()
    for rel, c in liens_de(p):
        if rel == "enfant_de" and c in index:
            s = (index[c].sexe or "").upper()[:1]
            roles.add({"M": "father", "F": "mother"}.get(s, "parent"))
    return frozenset(roles)


def relatives(p, index) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"parent": [], "spouse": [], "child": []}
    for rel, c in liens_de(p):
        if c in index:
            out[{"enfant_de": "parent", "conjoint_de": "spouse", "parent_de": "child"}[rel]].append(index[c].nom_complet)
    return out


def same_person_name(x: str, y: str, strict: bool) -> bool:
    r = comparer_noms(x, None, y, None)
    given, family = r.prenoms >= NiveauNom.PARTIEL, r.noms_famille >= NiveauNom.VARIANTE
    return (given and family) if strict else (given or family)


def overlap(pairs, index) -> pd.DataFrame:
    rows = []
    for p in pairs:
        a, b = index[p.a], index[p.b]
        ra, rb = parent_roles(a, index), parent_roles(b, index)
        rel_a, rel_b = relatives(a, index), relatives(b, index)
        row = {"pair_id": p.pair_id, "source": p.source,
               "parents_a": "+".join(sorted(ra)) or "none", "parents_b": "+".join(sorted(rb)) or "none",
               "complementary_parents": bool(ra) and bool(rb) and not (ra & rb)}
        for strict, tag in ((True, "strict"), (False, "lenient")):
            for role in ("parent", "spouse", "child"):
                row[f"shared_{role}_{tag}"] = any(same_person_name(x, y, strict)
                                                  for x in rel_a[role] for y in rel_b[role])
            row[f"shared_any_{tag}"] = any(row[f"shared_{r}_{tag}"] for r in ("parent", "spouse", "child"))
        row["has_any_relative_a"] = any(rel_a.values())
        row["has_any_relative_b"] = any(rel_b.values())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rq2_profile.yaml")
    ap.add_argument("--n", type=int, default=20000, help="people sampled for the growth table")
    ap.add_argument("--out", default="results/family_context")
    a = ap.parse_args()
    cfg = load_config(a.config)
    people = load_population(cfg)
    index = indexer(people)
    adjacence = construire_adjacence(index)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g = summarise_growth(growth(people, index, adjacence, a.n, cfg.seed))
    g.to_csv(out / "growth.csv")
    print("Neighbourhood size (people within k links, person excluded):\n", g.round(1).to_string(), "\n")

    pairs = read_labels(cfg.rq2.labels_path)
    for extra in cfg.rq2.extra_labels_paths:
        pairs += read_labels(extra)
    pairs = [p for p in pairs if p.label == "match" and p.a in index and p.b in index]
    o = overlap(pairs, index)
    o.drop(columns=["pair_id"]).to_csv(out / "match_overlap.csv", index=False)
    print(f"{len(o)} labelled true matches")
    print(pd.crosstab(o.parents_a, o.parents_b).to_string(), "\n")
    print("complementary parents (both hold parents, none in common):", int(o.complementary_parents.sum()))
    for tag in ("strict", "lenient"):
        print(f"share >=1 relative at k=1 ({tag}):", int(o[f'shared_any_{tag}'].sum()),
              "| parent", int(o[f'shared_parent_{tag}'].sum()), "| spouse", int(o[f'shared_spouse_{tag}'].sum()),
              "| child", int(o[f'shared_child_{tag}'].sum()))
    print("a record has no relative at all:", int((~o.has_any_relative_a | ~o.has_any_relative_b).sum()))
    print("share nothing at k=1 (strict), by source:\n", o[~o.shared_any_strict].source.value_counts().to_string())


if __name__ == "__main__":
    main()
