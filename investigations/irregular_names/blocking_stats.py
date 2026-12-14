"""Blocking-key statistics over the real names (REAL NAMES stay in memory only).

Keys = (surname key, given-name key) as in `commun.candidats.cles_blocage`, one name per
person. Run from the project root, or with PYTHONPATH=<old library src> to measure an older
version:
  uv run python investigations/irregular_names/blocking_stats.py [label]
Writes output/blocking_stats_<label>.json
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from genealogie_acadienne.commun.variantes import cles_noms_famille, cles_prenoms
from genealogie_acadienne.donnees.noms import ARBRES_IGNORES

RACINE = Path(__file__).resolve().parent
PARQUET = RACINE.parents[2] / "data" / "parquet"
label = sys.argv[1] if len(sys.argv) > 1 else "after"

g = pd.read_parquet(PARQUET / "wt_gedcom.parquet", columns=["gedcom_id", "gedcom_name"])
ign = set(g.loc[g.gedcom_name.str.upper().isin({a.upper() for a in ARBRES_IGNORES} | {"DEFAULT_TREE"}), "gedcom_id"])
d = pd.read_parquet(PARQUET / "wt_name.parquet", columns=["n_file", "n_full", "n_givn", "n_surn"]).fillna("")
d = d[~d.n_file.isin(ign)]

par_cle: Counter = Counter()
sans_cle = 0
cles_par_personne = []
for r in d.itertuples(index=False):
    nf, pr = cles_noms_famille(r.n_surn, r.n_full), cles_prenoms(r.n_full, r.n_surn)
    cles = {(a, b) for a in nf for b in pr}
    sans_cle += not cles
    cles_par_personne.append(len(cles))
    par_cle.update(cles)
tailles = sorted(par_cle.values())
out = dict(
    label=label, personnes=len(d), sans_cle=sans_cle,
    cles_distinctes=len(par_cle), affectations=sum(tailles),
    cles_par_personne_moyenne=round(statistics.mean(cles_par_personne), 2),
    personnes_par_cle_mediane=statistics.median(tailles),
    personnes_par_cle_p90=tailles[int(0.9 * len(tailles))], personnes_par_cle_max=tailles[-1],
    # work proxy: pairs generated inside blocks
    paires_dans_les_blocs=sum(t * (t - 1) // 2 for t in tailles),
    surnames_distincts=len({a for a, _ in par_cle}),
)
(RACINE / "output").mkdir(exist_ok=True)
(RACINE / "output" / f"blocking_stats_{label}.json").write_text(json.dumps(out, indent=2))
print(out)
