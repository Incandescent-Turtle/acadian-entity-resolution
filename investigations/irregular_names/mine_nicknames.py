"""Mine given-name variant candidates from wt_name.parquet (REAL NAMES in output).

Sources of pairs (given_form, other_form):
  dit      : person's given name  vs  a one-word dit alias that is NOT one of their given names
  dit_ou   : two aliases of the same "dit X ou Y"
  paren    : "Francois (Francis) Comeau": word in n_givn outside vs inside parentheses
Output: output/nickname_candidates.csv  (count, trees, already_same_group)

Run: uv run --project <library> python mine_nicknames.py
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from genealogie_acadienne.commun.noms import alias_dit, normaliser
from genealogie_acadienne.commun.variantes import cle_prenom
from genealogie_acadienne.donnees.noms import ARBRES_IGNORES

RACINE = Path(__file__).resolve().parent
PARQUET = RACINE.parents[2] / "data" / "parquet"

g = pd.read_parquet(PARQUET / "wt_gedcom.parquet", columns=["gedcom_id", "gedcom_name"])
ign = set(g.loc[g.gedcom_name.str.upper().isin({a.upper() for a in ARBRES_IGNORES} | {"DEFAULT_TREE"}),
                "gedcom_id"])
d = pd.read_parquet(PARQUET / "wt_name.parquet", columns=["n_file", "n_full", "n_givn"])
d = d[~d.n_file.isin(ign)].fillna("")

cnt: dict[tuple[str, str, str], int] = defaultdict(int)
arbres: dict[tuple[str, str, str], set] = defaultdict(set)


def ajouter(src, a, b, arbre):
    if a != b and len(a) > 1 and len(b) > 1 and " " not in a and " " not in b:
        k = (src, *sorted((a, b)))
        cnt[k] += 1
        arbres[k].add(arbre)


for r in d.itertuples(index=False):
    givn_hors = re.sub(r"\([^)]*\)", " ", r.n_givn)
    donnes = set(normaliser(givn_hors).split())
    # dit aliases (ignore anything with a patronymic, parentheses or "aussi")
    texte = re.sub(r"\([^)]*\)", " ", r.n_full)
    if " à " in texte or " aussi " in texte.lower():
        texte = re.split(r" à | aussi ", texte)[0]
    al = [a for a in alias_dit(texte) if len(a.split()) == 1]
    for a in al:
        if a not in donnes:
            for g_ in donnes:
                ajouter("dit", g_, a, r.n_file)
    for i in range(len(al)):
        for j in range(i + 1, len(al)):
            ajouter("dit_ou", al[i], al[j], r.n_file)
    for p in re.findall(r"\(([^)]*)\)", r.n_givn):
        for q in normaliser(p).split():
            for g_ in donnes:
                ajouter("paren", g_, q, r.n_file)

lignes = [dict(source=s, a=a, b=b, count=n, trees=len(arbres[(s, a, b)]),
               deja_meme_groupe=cle_prenom(a) == cle_prenom(b))
          for (s, a, b), n in cnt.items() if n >= 2]
out = pd.DataFrame(lignes).sort_values("count", ascending=False)
(RACINE / "output").mkdir(exist_ok=True)
out.to_csv(RACINE / "output" / "nickname_candidates.csv", index=False)
print(len(out), "candidate pairs")
print(out[out.source != "dit"].head(0))
