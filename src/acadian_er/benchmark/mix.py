"""Combined damage: the single operations of `operations.py` applied together, to the anchor and
to its relatives, at three severities. No record is mutated here; every change goes through an
operation, so a damage is defined once and the combined tiers cannot drift from the single ones."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace

from genealogie_acadienne.commun.voisinage import Cle

from ..config import BenchmarkConfig
from .operations import Family, t1_name, t2_dates, t3_parent_names, t4_neighbourhood, t5_one_line


@dataclass(frozen=True)
class MixLevel:
    """How much of each damage a combined tier applies (probabilities per clone or per relative)."""
    one_line: float        # chance that only one parental line is kept (t5)
    keep: float            # share of the remaining relatives kept (t4); 1.0 keeps all
    anchor_name: float     # chance the anchor's name is altered (t1)
    anchor_dates: float    # chance the anchor's dates are removed or shifted (t2)
    rel_name: float        # per surviving relative: chance its name is altered (t1)
    rel_dates: float       # per surviving relative: chance its dates are removed or shifted (t2)
    parents_blank: float   # chance the parents' names are blanked (t3)


MIX_LEVELS = {
    "m1_mild": MixLevel(one_line=0.0, keep=1.0, anchor_name=0.5, anchor_dates=0.5,
                        rel_name=0.2, rel_dates=0.2, parents_blank=0.0),
    "m2_moderate": MixLevel(one_line=0.25, keep=0.5, anchor_name=1.0, anchor_dates=1.0,
                            rel_name=0.4, rel_dates=0.4, parents_blank=0.5),
    "m3_severe": MixLevel(one_line=0.5, keep=0.25, anchor_name=1.0, anchor_dates=1.0,
                          rel_name=0.7, rel_dates=0.7, parents_blank=1.0),
}


def mixed(level: MixLevel) -> Callable[[Family, Cle, random.Random, BenchmarkConfig], str | None]:
    """Combined damage: the single-tier operations, applied together to the anchor and to each
    relative that is still there. Order: structure first (lines, relatives), then the anchor's
    name and dates, then every surviving relative's, then the parents' names, so nothing is
    damaged only to be removed. Each operation reuses the single-tier function, so a relative's
    name change is also seen by the people next to it. An operation that cannot apply to a
    person (no dit, no dates) is skipped; the tier returns None only when nothing changed."""
    def tier(family: Family, anchor: Cle, rng: random.Random, cfg: BenchmarkConfig) -> str | None:
        done: list[str] = []

        def note(label: str, result: str | None) -> None:
            if result:
                done.append(label)

        if rng.random() < level.one_line:
            note("one line", t5_one_line(family, anchor, rng, cfg))
        note("relatives dropped", t4_neighbourhood(family, anchor, rng, replace(cfg, keep_fraction=level.keep)))
        if rng.random() < level.anchor_name:
            note("anchor name", t1_name(family, anchor, rng, cfg))
        if rng.random() < level.anchor_dates:
            note("anchor dates", t2_dates(family, anchor, rng, cfg))
        names = dates = 0
        for key in sorted(k for k in family if k != anchor):
            if rng.random() < level.rel_name and t1_name(family, key, rng, cfg):
                names += 1
            if rng.random() < level.rel_dates and t2_dates(family, key, rng, cfg):
                dates += 1
        if names:
            done.append(f"{names} relative name(s)")
        if dates:
            done.append(f"{dates} relative date set(s)")
        if rng.random() < level.parents_blank:
            note("parent names blanked", t3_parent_names(family, anchor, rng, cfg))
        return ", ".join(done) if done else None
    return tier
