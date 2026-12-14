"""Find irregular names in wt_name.parquet and measure how the current library
functions (alias_dit, tokens_prenoms, cles_prenoms, cles_noms_famille) cope.

Run from the project root:
  uv run python investigations/irregular_names/find_irregular_names.py

Writes output/report.md and output/examples_<category>.csv (REAL NAMES: never commit).
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from genealogie_acadienne.commun.noms import alias_dit, normaliser, tokens_prenoms
from genealogie_acadienne.commun.noms import _decomposer, est_inconnu, suffixe_nom
from genealogie_acadienne.commun.variantes import cle_nom_famille, cles_noms_famille, cles_prenoms
from genealogie_acadienne.donnees.noms import ARBRES_IGNORES

RACINE = Path(__file__).resolve().parent
PARQUET = RACINE.parents[2] / "data" / "parquet"
SORTIE = RACINE / "output"
N_EXEMPLES_RAPPORT = 15
N_EXEMPLES_CSV = 300

# --- word lists (on normalised tokens: lowercase, no accents) ----------------
SUFFIXES = {"jr", "sr", "jun", "sen", "junior", "senior", "fils", "pere", "aine", "aine",
            "jeune", "cadet", "elder", "younger", "le vieux", "vieux", "1er", "2nd", "3rd",
            "2e", "3e", "1st", "2eme", "ii", "iii", "iv", "vi", "vii", "viii"}
SUFFIXES_FORTS = {"jr", "sr", "jun", "sen", "junior", "senior", "fils", "aine", "jeune",
                  "cadet", "elder", "younger", "vieux"}
TITRES = {"dr", "docteur", "doctor", "rev", "reverend", "pere", "abbe", "frere", "soeur",
          "sister", "brother", "father", "mere", "mme", "mlle", "mr", "mrs", "miss", "ms",
          "madame", "monsieur", "capt", "captain", "capitaine", "col", "colonel", "sieur",
          "sir", "lady", "sgt", "lt", "major", "hon", "judge", "cure", "chevalier",
          "seigneur", "baron", "sgr", "sr.", "mgr", "bishop", "eveque", "revd", "prof",
          "sieur", "dame", "demoiselle"}
INCONNU = {"unknown", "inconnu", "inconnue", "nn", "anonyme", "unk", "inc", "sans", "nom"}
VEUVE = {"veuve", "wid", "widow", "vve", "veuf", "widower"}
NEE = {"nee", "née", "born"}
ROMAINS = {"ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii"}

RE_DIGITS = re.compile(r"\d")
RE_PAREN = re.compile(r"\(([^)]*)\)?")
RE_QUOTES = re.compile(r"[\"“”«»`]|(?<!\w)'|'(?!\w)")
RE_BRACKETS = re.compile(r"[\[\]{}<>]")
RE_A = re.compile(r"(?<!\w)[àÀ](?!\w)")
RE_DIT = re.compile(r"(?<!\w)dite?s?(?!\w)", re.I)


def tokens(texte: str) -> list[str]:
    return normaliser(texte).split()


def est_non_latin(texte: str) -> bool:
    for c in texte:
        if c.isalpha() and "LATIN" not in unicodedata.name(c, "LATIN"):
            return True
    return False


def apres_a(n_full: str) -> list[str]:
    """Words after the first « à » (normalised), to the end of the name."""
    m = RE_A.search(n_full)
    return tokens(n_full[m.end():]) if m else []


def parentheses(n_full: str) -> list[str]:
    return [m.group(1) for m in RE_PAREN.finditer(n_full)]


def queue_apres_nom(n_full: str, surn: str) -> str:
    """Text after the last occurrence of the surname in n_full ('' if not found)."""
    if not surn:
        return ""
    i = n_full.lower().rfind(surn.lower())
    return n_full[i + len(surn):].strip() if i >= 0 else ""


def mac_mc(surn: str, nf: str) -> bool:
    """n_surn spelled Mac... but n_full has Mc... (or the reverse)."""
    s = normaliser(surn)
    return bool(s) and s not in nf and (
        re.sub(r"^mac", "mc", s) in nf or re.sub(r"^mc", "mac", s) in nf)


# --- categories: name -> predicate(row) ---------------------------------------
def categories(r) -> dict[str, bool]:
    f, givn, surn = r.n_full or "", r.n_givn or "", r.n_surn or ""
    nf = normaliser(f)
    tok = nf.split()
    toks = set(tok)
    par = parentheses(f)
    n_dit = len(RE_DIT.findall(f))
    hors_par = RE_PAREN.sub(" ", f)
    a_hors = bool(RE_A.search(hors_par))
    a_dans = any(RE_A.search(p) for p in par)
    par_dit = any(RE_DIT.search(p) for p in par)
    par_a = a_dans
    par_autre = any(p.strip() and not RE_DIT.search(p) and not RE_A.search(p) for p in par)
    premier = tok[0] if tok else ""
    suff = (toks & SUFFIXES_FORTS) or (toks & {"pere", "1er", "2nd", "3rd", "2e", "3e"} - {premier})
    return {
        # dit
        "dit_simple": n_dit == 1 and not re.search(r"\bdite?\s+(soit\s+)?\S+.*\bou\b", f, re.I)
            and not par_dit,
        "dit_multiple (dit X dit Y)": n_dit >= 2,
        "dit_ou (dit X ou Y)": bool(re.search(r"\bdite?\s+(?!soit)\S+(\s+\S+)*?\s+ou\s+\S", f, re.I)),
        "dit aussi / dite aussi": bool(re.search(r"\bdite?\s+aussi\b", f, re.I)),
        "dit X a Y (patronymic after dit)": bool(RE_DIT.search(f)) and bool(RE_A.search(hors_par)),
        "dite_soit": bool(re.search(r"\bdite?\s+soit\b", f, re.I)),
        # parentheses
        "parentheses (any)": bool(par) or "(" in f,
        "parentheses: (dit X)": par_dit,
        "parentheses: (a X) chain": par_a,
        "parentheses: alternative/other": par_autre,
        "parentheses: unclosed": f.count("(") != f.count(")"),
        # a chain
        "a_chain without parentheses": a_hors,
        "a_chain with 2+ links (X a Y a Z)": len(RE_A.findall(f)) >= 2,
        "a_chain (any)": bool(RE_A.search(f)),
        # digits / numerals
        "digits": bool(RE_DIGITS.search(f)),
        "roman numeral token": bool(toks & ROMAINS) or bool(re.search(r"\b[IVX]{2,}\b", f)),
        "ordinal (1er, 2nd, 2e...)": bool(re.search(r"\b\d+\s?(er|ere|e|eme|nd|rd|st|th)\b|#\s*\d", f, re.I)),
        "hash #": "#" in f,
        # suffix
        "suffix Jr/Sr/Junior/fils/pere/aine/jeune/cadet": bool(suff),
        "suffix Jr/Sr (English)": bool(toks & {"jr", "sr", "junior", "senior", "jun", "sen"}),
        "suffix fils/pere/aine/jeune/cadet (French)": bool(toks & {"fils", "aine", "jeune", "cadet"})
            or ("pere" in toks and premier != "pere"),
        # titles
        "title/prefix": bool(toks & TITRES - ({"pere"} if "pere" in toks and premier != "pere" else set())),
        # uncertainty
        "question mark": "?" in f,
        "unknown/inconnu/NN/sans nom": bool(toks & INCONNU) or bool(re.search(r"\bN\.?\s?N\.?\b", f)),
        "placeholder (___, ..., xxx)": bool(re.search(r"_{2,}|\.{2,}|…|\bx{3,}\b", f, re.I)),
        # other punctuation
        "slash /": "/" in f,
        "quotes": bool(RE_QUOTES.search(f)),
        "brackets [] {} <>": bool(RE_BRACKETS.search(f)),
        "ou/or alternative without dit": bool(re.search(r"\b(ou|or)\b", f, re.I)) and n_dit == 0,
        "nee/née (maiden name)": bool(toks & {"nee"}) or bool(re.search(r"\bné[e]?\b", f, re.I)),
        "veuve/wid./widow": bool(toks & VEUVE),
        "other punctuation (; : , ! @ * & + =)": bool(re.search(r"[;:,!@*&+=~|\\]", f)),
        "period .": "." in f,
        "hyphenated given name": "-" in givn,
        # structural
        "surname not found in n_full (other than Mac/Mc)": bool(surn)
            and normaliser(surn) not in nf and not mac_mc(surn, nf),
        "Mac/Mc spelling differs between n_surn and n_full": mac_mc(surn, nf),
        "parentheses in n_givn": "(" in givn,
        "parentheses in n_surn": "(" in surn,
        "GEDCOM placeholder @P.N. / @N.N.": "@" in f,
        "extra words after surname (no dit/paren/a/ou)": bool(
            (q := queue_apres_nom(f, surn)) and not q.startswith("(")
            and not RE_DIT.match(q) and not RE_A.match(q) and not re.match(r"ou\b", q, re.I)),
        "empty given name": not givn.strip(),
        "empty surname": not surn.strip(),
        "all-caps given name": len(givn) > 2 and givn.isupper(),
        "very long (>6 tokens)": len(tok) > 6,
        "non-Latin characters": est_non_latin(f),
        "ligature/barred letter (oe ae o/ ss l/ d/ i)": bool(re.search("[œŒæÆøØßłŁđĐıð]", f)),
        "single token (mononym)": len(tok) == 1,
    }


# --- what the current functions do wrong --------------------------------------
def mots_parasites(r, cat: str) -> set[str]:
    """Normalised tokens that should NOT be a given name, per category."""
    f = r.n_full or ""
    toks = set(tokens(f))
    out: set[str] = set()
    if cat.startswith("a_chain") or "(a X)" in cat:
        out |= set(apres_a(f)) | {"a"}
    if cat.startswith("digits") or cat.startswith("ordinal") or cat.startswith("hash") \
            or cat.startswith("roman"):
        out |= {t for t in toks if RE_DIGITS.search(t) or t in ROMAINS} | {"er", "nd", "rd", "e", "eme"}
    if cat.startswith("suffix"):
        out |= toks & (SUFFIXES | {"1er"})
    if cat.startswith("title"):
        out |= toks & TITRES
    if cat.startswith("unknown") or cat.startswith("question") or cat.startswith("placeholder"):
        out |= toks & INCONNU
    if cat.startswith("extra words"):
        out |= set(tokens(queue_apres_nom(f, r.n_surn or "")))
    if cat.startswith("nee"):
        out |= toks & {"nee", "ne"}
        out |= set(tokens(" ".join(_decomposer(f)[2])))
    if cat.startswith("veuve"):
        out |= toks & VEUVE
        out |= set(tokens(" ".join(_decomposer(f)[2])))
    return out - {""}


def evaluer(r, cat: str) -> dict:
    f, surn = r.n_full or "", r.n_surn or ""
    tp = tokens_prenoms(f, normaliser(surn))
    al = alias_dit(f)
    ck = cles_noms_famille(surn, f)
    cp = cles_prenoms(f, surn)
    par = mots_parasites(r, cat)
    # parentheses: any token inside a non-dit parenthesis is wrongly a given name
    paren_tok: set[str] = set()
    for p in parentheses(f):
        if not RE_DIT.search(p):
            paren_tok |= set(tokens(p))
    # parentheses (variants) are kept on purpose as given-name tokens and surname keys
    # since 2026-12-14 (blocking is wide): not counted as wrong any more.
    bad_tp = bool(tp & par)
    al_toks = {t for a in al for t in a.split()}
    bad_al = bool(al_toks & (par | paren_tok | SUFFIXES | ROMAINS | {"a", "aussi", "soit"})) or any(RE_DIGITS.search(a) for a in al) \
        or any(len(a.split()) > 3 for a in al)
    # surname keys: wrong = junk characters in a key, or the old glued/placeholder key
    glue = cle_nom_famille(normaliser(surn)) if surn else ""
    bad_ck = bad_al or any(re.search(r"[\d?@]", k) for k in ck) or (
        bool(re.search(r"[(]", surn)) and glue in ck and len(ck) == 1) or (
        est_inconnu(surn) and bool(surn) and glue in ck)
    if cat.startswith("Mac/Mc"):
        ns = normaliser(surn)
        alt = ("mc" + ns[3:]) if ns.startswith("mac") else ("mac" + ns[2:])
        bad_ck = cle_nom_famille(ns) != cle_nom_famille(alt)
    return dict(tp=sorted(tp), al=al, ck=sorted(ck), cp=sorted(cp),
                bad_prenoms=bad_tp, bad_alias=bad_al, bad_cles_nom=bad_ck)


def ecrire_chaines_a(noms: pd.DataFrame) -> None:
    """Parsed « a » chains, with the links whose words are NOT usual given names
    (possible places such as « a Creek »), for review. Writes output/a_chain_links.csv
    (all) and output/a_chain_suspect_links.csv (rejected-by-vocabulary candidates)."""
    from collections import Counter

    from genealogie_acadienne.commun.noms import prenoms_ascendants

    vocab = Counter(m for g in noms.n_givn.fillna("") for m in set(tokens(g)))
    lignes = []
    for r in noms[noms.n_full.str.contains(RE_A)].itertuples(index=False):
        chaine = prenoms_ascendants(r.n_full, r.n_surn or "")
        rares = [m for lien in chaine for m in lien.split() if vocab[m] < 3]
        lignes.append(dict(n_file=r.n_file, n_id=r.n_id, n_full=r.n_full,
                           chaine=" > ".join(chaine), n_liens=len(chaine),
                           mots_rares=" ".join(rares)))
    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "a_chain_links.csv", index=False)
    df[(df.mots_rares != "") | (df.n_liens == 0)].to_csv(
        SORTIE / "a_chain_suspect_links.csv", index=False)
    print(f"a chains: {len(df)}; no link parsed: {(df.n_liens == 0).sum()}; "
          f"with rare words (possible places): {(df.mots_rares != '').sum()}")


def main() -> None:
    gedcom = pd.read_parquet(PARQUET / "wt_gedcom.parquet", columns=["gedcom_id", "gedcom_name"])
    ignores = {a.upper() for a in ARBRES_IGNORES} | {"DEFAULT_TREE"}
    ids_ignores = set(gedcom.loc[gedcom.gedcom_name.str.upper().isin(ignores), "gedcom_id"])
    cols = ["n_file", "n_id", "n_full", "n_givn", "n_surn", "n_type"]
    noms = pd.read_parquet(PARQUET / "wt_name.parquet", columns=cols)
    total_brut = len(noms)
    noms = noms[~noms.n_file.isin(ids_ignores)].reset_index(drop=True)
    noms["n_full"] = noms.n_full.fillna("")
    total = len(noms)
    n_arbres_total = noms.n_file.nunique()
    print(f"{total_brut} names, {total} after excluding trees {sorted(ids_ignores)}")

    cats = pd.DataFrame([categories(r) for r in noms.itertuples(index=False)])
    noms = pd.concat([noms, cats], axis=1)
    irreguliers = cats.any(axis=1)

    SORTIE.mkdir(exist_ok=True)
    lignes, md_exemples = [], []
    rng_seed = 7
    for cat in cats.columns:
        sel = noms[cats[cat]]
        if sel.empty:
            lignes.append(dict(categorie=cat, noms=0, part_pct=0.0, arbres=0, mal_prenoms=0,
                               mal_alias=0, mal_cles_nom=0))
            continue
        ev = pd.DataFrame([evaluer(r, cat) for r in sel.itertuples(index=False)], index=sel.index)
        lignes.append(dict(
            categorie=cat, noms=len(sel), part_pct=round(100 * len(sel) / total, 3),
            arbres=sel.n_file.nunique(),
            mal_prenoms=int(ev.bad_prenoms.sum()), mal_alias=int(ev.bad_alias.sum()),
            mal_cles_nom=int(ev.bad_cles_nom.sum())))
        ech = sel.sample(min(N_EXEMPLES_CSV, len(sel)), random_state=rng_seed)
        csv = ech[["n_file", "n_id", "n_full", "n_givn", "n_surn"]].join(
            ev.loc[ech.index, ["tp", "al", "ck", "bad_prenoms", "bad_alias", "bad_cles_nom"]]
            .rename(columns={"tp": "tokens_prenoms", "al": "alias_dit", "ck": "cles_noms_famille"}))
        nom_fichier = re.sub(r"\W+", "_", unicodedata.normalize("NFKD", cat)).strip("_").lower()
        csv.to_csv(SORTIE / f"examples_{nom_fichier}.csv", index=False)
        # report examples: prefer ones the library handles wrongly
        mal = ech[ev.loc[ech.index, ["bad_prenoms", "bad_alias", "bad_cles_nom"]].any(axis=1)]
        reste = ech.drop(mal.index)
        choix = pd.concat([mal, reste]).head(N_EXEMPLES_RAPPORT)
        md_exemples.append(f"### {cat}\n")
        for r in choix.itertuples(index=False):
            e = ev.loc[choix.index[choix.n_id == r.n_id][0]] if False else None
        for idx in choix.index:
            r, e = noms.loc[idx], ev.loc[idx]
            md_exemples.append(
                f"- `{r.n_full}` (tree {r.n_file}) -> prenoms={e.cp}, alias={e.al}, cles_nom={e.ck}"
                + ("  **WRONG**" if (e.bad_prenoms or e.bad_alias or e.bad_cles_nom) else ""))
        md_exemples.append("")

    ecrire_chaines_a(noms)
    tab = pd.DataFrame(lignes).sort_values("noms", ascending=False)
    tab.to_csv(SORTIE / "category_counts.csv", index=False)
    irr = noms[irreguliers]
    # uncategorised names with unusual characters: to find new categories
    inconnus = noms[~irreguliers & noms.n_full.str.contains(r"[^\w\s'’\-]", regex=True)]
    inconnus[["n_file", "n_id", "n_full"]].head(N_EXEMPLES_CSV).to_csv(
        SORTIE / "uncategorised_punctuation.csv", index=False)

    md = [
        "# Irregular names report", "",
        "Contains REAL NAMES. Do not commit or share.", "",
        f"- names in wt_name: {total_brut}; after excluding ignored trees ({', '.join(sorted(ignores))}"
        f" = tree ids {sorted(ids_ignores)}): **{total}** in {n_arbres_total} trees",
        f"- names in at least one category: {len(irr)} ({100 * len(irr) / total:.1f}%)", "",
        "Columns `wrong_*`: names of that category where the current function gives a bad result "
        "(junk token kept as a given name / alias, or junk in the surname key). "
        "Categories overlap, so counts do not add up.", "",
        "| category | names | % | trees | wrong tokens_prenoms | wrong alias_dit | wrong cles_noms_famille |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in tab.itertuples(index=False):
        md.append(f"| {r.categorie} | {r.noms} | {r.part_pct} | {r.arbres} | {r.mal_prenoms} | "
                  f"{r.mal_alias} | {r.mal_cles_nom} |")
    md += ["", "## Examples (n_full -> current output of cles_prenoms / alias_dit / cles_noms_famille)", ""]
    md += md_exemples
    (SORTIE / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(tab.to_string())


if __name__ == "__main__":
    sys.exit(main())
