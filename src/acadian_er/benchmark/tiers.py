"""Registry of the perturbation tiers, by the name used in the configs.

  t0_clean .. t6_name_removed   one damage each (`operations.py`; the tier table is in docs/RQ1.md)
  m1_mild, m2_moderate, m3_severe
                                several damages at once, on the anchor and its relatives, at
                                three severities (`mix.py`, `MIX_LEVELS`)

Each tier function receives the cloned family {clone key: Personne}, the cloned anchor key, a
seeded RNG and the benchmark config, and returns a short description of what it changed, or None
when it cannot change this anchor (the anchor is then skipped for that tier; see `build.py`).
"""

from __future__ import annotations

import random
from collections.abc import Callable

from genealogie_acadienne.commun.voisinage import Cle

from ..config import BenchmarkConfig
from .mix import MIX_LEVELS, mixed
from .operations import (Family, t0_clean, t1_name, t2_dates, t3_parent_names, t4_neighbourhood,
                         t5_one_line, t6_name_removed)

TIERS: dict[str, Callable[[Family, Cle, random.Random, BenchmarkConfig], str | None]] = {
    "t0_clean": t0_clean,
    "t1_name": t1_name,
    "t2_dates": t2_dates,
    "t3_parent_names": t3_parent_names,
    "t4_neighbourhood": t4_neighbourhood,
    "t5_one_line": t5_one_line,
    "t6_name_removed": t6_name_removed,
    **{name: mixed(level) for name, level in MIX_LEVELS.items()},
}
