"""Small helpers shared by the real-data scripts (not a library: scripts only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from genealogie_acadienne.donnees.noms import ARBRES_IGNORES


def ignored_tree_ids(parquet_dir: str | Path) -> set[int]:
    """Ids of the trees the library ignores (compared case-insensitively: `babin_test`)."""
    g = pd.read_parquet(Path(parquet_dir) / "wt_gedcom.parquet")
    names = {a.upper() for a in ARBRES_IGNORES}
    return {int(i) for i, n in zip(g["gedcom_id"], g["gedcom_name"]) if str(n).upper() in names} | {-1}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)
