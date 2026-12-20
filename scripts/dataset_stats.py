"""Descriptive statistics of the real-data population, as reported in the Dataset section.

Reads the Personne snapshot through the library (which drops the excluded trees), the snapshot's
link table and the raw Parquet export, and prints the counts behind Table 1 and the Dataset text:
people and trees, tree sizes, birth years, given names, dit aliases, family links, how many people
have a parent / child / spouse in their tree, shared full names, and the source citations and notes
of the kept trees, and how often the existing method's confident pairs rely on a relative.
Counts only, no names.

    uv run python scripts/dataset_stats.py --config configs/rq1_webtrees.yaml
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

from itertools import combinations

from genealogie_acadienne.commun.comparaison import comparer
from genealogie_acadienne.commun.criteres import criteres_concordants
from genealogie_acadienne.commun.noms import alias_dit
from genealogie_acadienne.donnees import ARBRES_IGNORES
from genealogie_acadienne.donnees.instantane import lire_instantane

from acadian_er.config import load_config


def pct(n: int, d: int) -> float:
    return round(100 * n / d, 2) if d else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results/dataset_stats.json")
    args = ap.parse_args()
    cfg = load_config(args.config)

    people = lire_instantane(cfg.data.snapshot_dir)
    kept_trees = {p.tree_id for p in people}
    n = len(people)
    stats: dict[str, object] = {"people": n, "trees": len(kept_trees)}

    per_tree: dict[int, int] = defaultdict(int)
    for p in people:
        per_tree[p.tree_id] += 1
    sizes = sorted(per_tree.values())
    stats["tree_size_min_median_max"] = [sizes[0], statistics.median(sizes), sizes[-1]]

    # birth year and shared names come from the snapshot table (same people, kept trees only)
    table = pd.read_parquet(Path(cfg.data.snapshot_dir) / "personnes.parquet",
                            columns=["tree_id", "person_id", "nom_norm", "prenoms", "annee_BIRT"])
    table = table[table["tree_id"].isin(kept_trees)]
    assert len(table) == n, (len(table), n)
    years = table["annee_BIRT"].dropna()
    stats["birth_year_pct"] = pct(len(years), n)
    stats["birth_year_median"] = float(years.median())

    # a hyphenated given name (Marie-Jeanne) counts as one
    counts = table["prenoms"].fillna("").str.split().map(len)
    stats["given_names_1_2_3plus_pct"] = [pct(int((counts == 1).sum()), n),
                                         pct(int((counts == 2).sum()), n),
                                         pct(int((counts >= 3).sum()), n)]
    stats["dit_alias_pct"] = pct(sum(1 for p in people if alias_dit(p.nom_complet)), n)

    trees_by_name = table.groupby("nom_norm")["tree_id"].nunique()
    shared = table["nom_norm"].map(trees_by_name) >= 2
    stats["full_name_shared_with_other_tree_pct"] = pct(int(shared.sum()), n)
    dated = table.dropna(subset=["annee_BIRT"])
    trees_by_name_year = dated.groupby(["nom_norm", "annee_BIRT"])["tree_id"].nunique()
    shared_year = dated.set_index(["nom_norm", "annee_BIRT"]).index.map(trees_by_name_year) >= 2
    stats["name_and_birth_year_shared_pct_of_dated"] = pct(int(shared_year.sum()), len(dated))

    links = pd.read_parquet(Path(cfg.data.snapshot_dir) / "liens.parquet")
    links = links[links["tree_id"].isin(kept_trees)]
    stats["parent_child_links"] = int((links["relation"] == "parent_de").sum())
    stats["couples"] = int((links["relation"] == "conjoint_de").sum() // 2)

    has_parent = sum(1 for p in people if p.parents)
    has_child = sum(1 for p in people if p.enfants)
    has_spouse = sum(1 for p in people if p.conjoints)
    alone = sum(1 for p in people if not (p.parents or p.enfants or p.conjoints))
    stats["has_parent_child_spouse_pct"] = [pct(has_parent, n), pct(has_child, n), pct(has_spouse, n)]
    stats["no_relative_pct"] = pct(alone, n)

    # the existing method: cross-tree pairs with the same normalised name, criteria counted with
    # the library; a pair is confident at 3+ agreeing criteria, and relies on a relative when the
    # spouse, parents or children criterion agrees
    by_name: dict[str, list] = defaultdict(list)
    for p in people:
        if p.nom_norm:
            by_name[p.nom_norm].append(p)
    relatives = {"mariage", "ascendants", "descendants"}
    n_pairs = confident = on_relative = 0
    for group in by_name.values():
        for a, b in combinations(group, 2):
            if a.tree_id == b.tree_id:
                continue
            n_pairs += 1
            agreeing = set(criteres_concordants(comparer(a, b)))
            if len(agreeing) >= 3:
                confident += 1
                on_relative += bool(agreeing & relatives)
    stats["existing_method_pairs"] = n_pairs
    stats["existing_method_confident_pairs"] = confident
    stats["confident_relying_on_relative_pct"] = pct(on_relative, confident)

    # source citations and notes of the kept trees, from the raw export
    raw = Path(cfg.data.parquet_dir)
    gedcom = pd.read_parquet(raw / "wt_gedcom.parquet", columns=["gedcom_id", "gedcom_name"])
    ignored = set(gedcom.loc[gedcom["gedcom_name"].str.casefold()
                             .isin({t.casefold() for t in ARBRES_IGNORES}), "gedcom_id"])
    wt_link = pd.read_parquet(raw / "wt_link.parquet", columns=["l_file", "l_type"])
    wt_other = pd.read_parquet(raw / "wt_other.parquet", columns=["o_file", "o_type"])
    stats["source_citations_kept_trees"] = int(((wt_link["l_type"] == "SOUR")
                                                & ~wt_link["l_file"].isin(ignored)).sum())
    stats["notes_kept_trees"] = int(((wt_other["o_type"] == "NOTE")
                                     & ~wt_other["o_file"].isin(ignored)).sum())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
