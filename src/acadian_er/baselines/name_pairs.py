"""Same-person pair sets chosen WITHOUT using any name (for the name-search evaluation).

Selecting pairs by identical parents' names favours trees that write names consistently.
These sets select by other evidence:

  shared_citation  cross-tree records citing the same source title, PAGE, event and full date
  same_marriage    cross-tree couples with the same exact marriage date; the paired persons have
                   the same sex and the same birth year, and the spouses' birth years agree
                   when both are known

Group sizes are capped (`max_group`) so one popular date or page does not make mass pairs.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict

import pandas as pd
from genealogie_acadienne import Personne
from genealogie_acadienne.commun.voisinage import Cle, cle

FULL_DATE = re.compile(r"\d{1,2} (JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC) \d{4}")


def full_date(text: str | None) -> bool:
    """True for a complete day-month-year date ("12 MAR 1745"), false for ABT/BEF/BET, ranges, years."""
    return bool(text) and FULL_DATE.fullmatch(text.strip().upper()) is not None


def _birth(p: Personne) -> int | None:
    return p.faits.get("BIRT")


def same_marriage_pairs(population: list[Personne], max_group: int = 4) -> tuple[list[tuple[Personne, Personne, Personne | None, Personne | None]], dict]:
    """Pairs (a, b, spouse_a, spouse_b) from couples with the same full marriage date.

    Husband is paired with husband and wife with wife. Different trees only. A collision is a
    cross-tree pair inside a group (same date, same sex) of at most `max_group` records."""
    index = {cle(p): p for p in population}
    groups: dict[tuple[str, str], list[tuple[Personne, Personne | None]]] = defaultdict(list)
    for p in population:
        if p.sexe not in ("M", "F"):
            continue
        for m in p.mariages:
            d = m.get("date")
            if full_date(d):
                spouse = index.get((int(p.tree_id), str(m["conjoint_id"]))) if m.get("conjoint_id") else None
                groups[(d.strip().upper(), p.sexe)].append((p, spouse))
    info: Counter = Counter()
    pairs = []
    seen = set()
    for g in groups.values():
        cross = [(x, y) for x, y in itertools.combinations(g, 2) if x[0].tree_id != y[0].tree_id]
        if len(g) > max_group:
            info["collisions_in_groups_over_cap"] += len(cross)
            continue
        for (a, sa), (b, sb) in cross:
            info["collisions"] += 1
            ba, bb = _birth(a), _birth(b)
            if ba is None or bb is None:
                info["dropped_birth_unknown"] += 1
            elif ba != bb:
                info["dropped_birth_differs"] += 1
            elif sa is not None and sb is not None and _birth(sa) and _birth(sb) and _birth(sa) != _birth(sb):
                info["dropped_spouse_birth_differs"] += 1
            else:
                key = tuple(sorted([cle(a), cle(b)]))
                if key not in seen:
                    seen.add(key)
                    pairs.append((a, b, sa, sb))
    info["pairs_used"] = len(pairs)
    return pairs, dict(info)


def citation_pairs(df: pd.DataFrame, people: dict[Cle, Personne], max_group: int = 4) -> tuple[list[tuple[Personne, Personne]], dict]:
    """Pairs from `paires_meme_citation` rows (tree_id_a, record_id_a, tree_id_b, record_id_b, fait,
    titre, page, date): full dates only, groups (title, page, event, date) of at most `max_group`
    records, both people loaded, same sex (when both known), each pair once."""
    info: Counter = Counter({"rows": len(df)})
    df = df[df["date"].map(full_date)]
    info["rows_with_full_date"] = len(df)
    members: dict[tuple, set] = defaultdict(set)
    for r in df.itertuples():
        k = (r.titre, r.page, r.fait, r.date)
        members[k].add((int(r.tree_id_a), str(r.record_id_a)))
        members[k].add((int(r.tree_id_b), str(r.record_id_b)))
    pairs, seen = [], set()
    for r in df.itertuples():
        k = (r.titre, r.page, r.fait, r.date)
        a, b = (int(r.tree_id_a), str(r.record_id_a)), (int(r.tree_id_b), str(r.record_id_b))
        if len(members[k]) > max_group:
            info["rows_in_groups_over_cap"] += 1
        elif a not in people or b not in people:
            info["not_loaded"] += 1
        elif people[a].sexe in ("M", "F") and people[b].sexe in ("M", "F") and people[a].sexe != people[b].sexe:
            info["dropped_sex_differs"] += 1
        elif (min(a, b), max(a, b)) not in seen:
            seen.add((min(a, b), max(a, b)))
            pairs.append((people[a], people[b]))
    info["pairs_used"] = len(pairs)
    return pairs, dict(info)
