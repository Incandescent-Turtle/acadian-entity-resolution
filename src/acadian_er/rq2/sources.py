"""The six RQ2 pair sources and the quota / rollover / dedup step.

Each `pool_*` function returns every eligible pair of one source as ordered keys
`((tree, xref), (tree, xref))`, sorted, so a seeded sample from it is reproducible.
`select_pairs` takes `rq2.candidate_sources` in order, samples each pool up to its quota
(plus any shortfall of the sources before it), drops pairs an earlier source already took
(recorded in `other_sources`), and numbers the result.

Same-tree pairs are allowed (duplicates exist inside trees) and flagged with `same_tree`.
No person is ever paired with themselves. Placeholder names (no given name or no surname
after the library's loader cleaned `@N.N.`, `@P.N.`, "anonyme") never enter a name-based source.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from genealogie_acadienne import Personne
from genealogie_acadienne.commun.candidats import IndexCandidats
from genealogie_acadienne.commun.dates import analyser_date
from genealogie_acadienne.commun.variantes import (
    CleNom, NiveauNom, cle_nom_famille, cles_nom, comparer_cles, meme_nom,
)
from genealogie_acadienne.commun.voisinage import Cle, cle, indexer

from ..baselines import EmbeddingRanker, TfidfEncoder, record_text, record_text_family
from ..baselines.phonetic import fonem_code
from ..config import CandidateSource
from .labels import LabelledPair

Pair = tuple[Cle, Cle]


def ordered(a: Cle, b: Cle) -> Pair:
    return (a, b) if a <= b else (b, a)


def has_real_name(p: Personne) -> bool:
    return bool(p.prenoms and p.nom_famille and p.nom_norm)


def parent_names(p: Personne) -> frozenset[str]:
    """Normalised names of the known parents (empty when no parent has a name)."""
    return frozenset(x["nom_norm"] for x in p.parents if x.get("nom_norm"))


def surname_key(p: Personne) -> str:
    """The library's spelling-variant key of the surname (Thibodeau ~ Thibodeaux)."""
    return cle_nom_famille(p.nom_famille)


def _valid(a: Cle, b: Cle, index: dict[Cle, Personne]) -> bool:
    return a != b and a in index and b in index


# --- 1. shared citation ---------------------------------------------------------------

def pool_shared_citation(index: dict[Cle, Personne], citation_pairs: pd.DataFrame) -> list[Pair]:
    """`citation_pairs`: the library's `paires_meme_citation` (same source title, page, fact
    and date). Pairs whose people are not in the population (ignored trees) are dropped."""
    pairs = set()
    for r in citation_pairs.itertuples():
        a, b = (int(r.tree_id_a), str(r.record_id_a)), (int(r.tree_id_b), str(r.record_id_b))
        if _valid(a, b, index):
            pairs.add(ordered(a, b))
    return sorted(pairs)


# --- 2. tfidf candidates whose names differ -------------------------------------------

def _tfidf_tops(people: list[Personne], rng: random.Random, n_queries: int, top_n: int,
                with_family: tuple[bool, ...]):
    """Seeded sample of real-named queries; for each flag in `with_family` the top `top_n`
    candidates per query of the tfidf ranker without / with relatives' names.
    Returns (index, [{query: [top candidates]} per flag])."""
    index = IndexCandidats(people)
    real = sorted(k for k, p in index.personnes.items() if has_real_name(p))
    queries = rng.sample(real, min(n_queries, len(real)))
    cands = {}
    for q in queries:
        cs = [c for c in index.candidats(index.personnes[q], exclure_meme_arbre=False)
              if has_real_name(index.personnes[c])]
        if cs:
            cands[q] = cs
    needed = sorted(set(cands) | {c for cs in cands.values() for c in cs})
    tops = []
    for fam in with_family:
        out = {}
        if needed:
            ranker = EmbeddingRanker(TfidfEncoder(), index.personnes, needed,
                                     text_fn=record_text_family if fam else record_text)
            for q, cs in cands.items():
                scores = ranker.score(q, cs)
                top = sorted(zip(scores.tolist(), cs), key=lambda t: (-t[0], t[1]))[:top_n]
                out[q] = [c for _, c in top]
        tops.append(out)
    return index, tops


def pool_tfidf_names_differ(people: list[Personne], rng: random.Random, n_queries: int,
                            top_n: int) -> list[Pair]:
    """Top `top_n` tfidf (own facts only, never family) candidates of a seeded sample of
    real-named people, kept when the two normalised full names (`nom_norm`) differ.
    Deliberately EXACT (not the graded comparison): the source exists to collect pairs whose
    written names differ, such as Marie / Mary or Doucet / Doucette, which are exactly the hard
    cases it is meant to keep. Their `name_relation` tag then reports how the names relate."""
    index, (top,) = _tfidf_tops(people, rng, n_queries, top_n, (False,))
    pairs = set()
    for q, cs in top.items():
        for c in cs:
            if index.personnes[q].nom_norm != index.personnes[c].nom_norm:
                pairs.add(ordered(q, c))
    return sorted(pairs)


def pool_tfidf_family_only(people: list[Personne], rng: random.Random, n_queries: int,
                           top_n: int) -> list[Pair]:
    """Pairs in the top `top_n` of `tfidf_family` (relatives' names in the text) but not in the
    top `top_n` of plain `tfidf`, for the same seeded query sample as `tfidf_names_differ`.
    Reported separately: a family-aware ranker favours pairs whose families already agree."""
    _, (plain, family) = _tfidf_tops(people, rng, n_queries, top_n, (False, True))
    pairs = set()
    for q, cs in family.items():
        base = set(plain.get(q, []))
        pairs.update(ordered(q, c) for c in cs if c not in base)
    return sorted(pairs)


# --- 3. old method --------------------------------------------------------------------

def pool_old_method(index: dict[Cle, Personne], comparisons: pd.DataFrame,
                    min_criteria: int) -> list[Pair]:
    """`comparisons`: the `person_comparisons` table (tree_id_a, person_id_a, tree_id_b,
    person_id_b are the (tree, xref) keys; n_criteria counts agreeing criteria)."""
    df = comparisons[comparisons["n_criteria"] >= min_criteria]
    pairs = set()
    for r in df.itertuples():
        a, b = (int(r.tree_id_a), str(r.person_id_a)), (int(r.tree_id_b), str(r.person_id_b))
        if _valid(a, b, index):
            pairs.add(ordered(a, b))
    return sorted(pairs)


# --- 4. same name and birth year, different parents -----------------------------------

# The library's graded level name -> the lowercase tag stored in `name_relation`.
LEVEL_TAGS = {NiveauNom.IDENTIQUE: "identical", NiveauNom.VARIANTE: "variant",
              NiveauNom.VARIANTE_AMBIGUE: "variant_ambiguous", NiveauNom.SOUS_ENSEMBLE: "subset",
              NiveauNom.PHONETIQUE: "phonetic", NiveauNom.PARTIEL: "partial", NiveauNom.AUCUN: "none"}


def person_name(p: Personne) -> CleNom:
    """The library's analysed name of a person (original spellings plus variant keys)."""
    return cles_nom(p.nom_complet, p.nom_famille or None)


def name_level(p: Personne, q: Personne) -> NiveauNom:
    """Graded comparison of the two people's own names (FONEM as the phonetic code)."""
    return comparer_cles(person_name(p), person_name(q), fonem_code).niveau


def name_relation(p: Personne, q: Personne) -> str:
    """The graded level of the two names as a lowercase tag: identical / variant /
    variant_ambiguous / subset / phonetic / partial / none (library `NiveauNom`; FONEM supplies
    the phonetic level). For the analysis only: the pair sources decide what counts as the same."""
    return LEVEL_TAGS[name_level(p, q)]


def name_comparison(p: Personne, q: Personne) -> tuple[NiveauNom, NiveauNom, NiveauNom]:
    """(given-name level, surname level, overall level) of two people, FONEM as phonetic code."""
    r = comparer_cles(person_name(p), person_name(q), fonem_code)
    return r.prenoms, r.noms_famille, r.niveau


Parent = tuple[str, CleNom]          # (role: "father" | "mother" | "unknown", analysed name)


def _parents(p: Personne, index: dict[Cle, Personne]) -> list[Parent]:
    """Named parents with their role. The role comes from the parent's sex when the parent is in
    the population (looked up by tree and xref), else "unknown"."""
    out: list[Parent] = []
    for x in p.parents:
        nom = x.get("nom") or x.get("nom_norm")
        if not nom or not x.get("nom_norm"):
            continue
        q = index.get((p.tree_id, x["person_id"])) if x.get("person_id") else None
        role = {"M": "father", "F": "mother"}.get(q.sexe if q else "", "unknown")
        out.append((role, cles_nom(nom)))
    return out


def _same_parent(a: CleNom, b: CleNom) -> bool:
    """Identical or variant parent names (library `meme_nom`, level >= subset)."""
    return meme_nom(a, b, NiveauNom.SOUS_ENSEMBLE)


def different_parents(pa: list[Parent], pb: list[Parent]) -> bool:
    """True when the two people have parents that can be compared and none of them is the same.

    Parents are compared in the same role (father with father, mother with mother); a parent of
    unknown role (not in the population, or no sex) is compared with any parent. Two parents are
    the same when their names are identical OR variants (library level >= subset: "Pierre" =
    "Pierre", "Elizabeth Y" = "Elise Y", "J. Ernest X" = "Ernest X"). If nothing is comparable
    (father known on one side, only the mother on the other) the answer is False: missing
    information is not evidence of different parents."""
    comparable = [(a, b) for ra, a in pa for rb, b in pb
                  if ra == rb or "unknown" in (ra, rb)]
    return bool(comparable) and not any(_same_parent(a, b) for a, b in comparable)


def pool_same_name_year_diff_parents(people: list[Personne]) -> list[Pair]:
    """Same name and birth year, both with a named parent of a comparable role, and no comparable
    parent pair is the same person (see `different_parents`). The two people's names are the same
    when identical or variants (library level >= subset: surname variants, one side's given names
    contained in the other's). Candidates are bucketed by (birth year, surname key) and tested
    pairwise inside a bucket."""
    index = indexer(people)
    blocks: dict[tuple[int, str], list[Personne]] = defaultdict(list)
    names: dict[Cle, CleNom] = {}
    parents: dict[Cle, list[Parent]] = {}
    for p in people:
        year = p.faits.get("BIRT")
        if not (year and has_real_name(p) and parent_names(p)):
            continue
        pk, nk = _parents(p, index), person_name(p)
        if pk and nk.cles_prenoms and nk.cles_noms_famille:
            names[cle(p)], parents[cle(p)] = nk, pk
            for k in nk.cles_noms_famille:
                blocks[(int(year), k)].append(p)
    pairs = set()
    for g in blocks.values():
        for i, p in enumerate(g):
            for q in g[i + 1:]:
                if (cle(p) != cle(q) and meme_nom(names[cle(p)], names[cle(q)])
                        and different_parents(parents[cle(p)], parents[cle(q)])):
                    pairs.add(ordered(cle(p), cle(q)))
    return sorted(pairs)


# --- 5. random pairs with the same surname --------------------------------------------

def pool_random_same_surname(people: list[Personne], rng: random.Random, n: int) -> list[Pair]:
    """About `n` random pairs of people sharing a surname up to variants. People are bucketed by
    the library's surname keys (a person with several possible surnames is in several buckets);
    draw a random person, then a random other person from one of their buckets, and keep the
    pair when the graded surname comparison is VARIANTE or better (identical or a spelling
    variant, never only phonetic). The pool is these draws (every same-surname pair is far too
    large to enumerate)."""
    by_surname: dict[str, list[Cle]] = defaultdict(list)
    names: dict[Cle, CleNom] = {}
    for p in sorted(people, key=cle):
        if has_real_name(p):
            nm = person_name(p)
            names[cle(p)] = nm
            for k in sorted(nm.cles_noms_famille):
                by_surname[k].append(cle(p))
    pool = sorted({k for ks in by_surname.values() if len(ks) > 1 for k in ks})
    pairs, tries = set(), 0
    while pool and len(pairs) < n and tries < 50 * n:
        tries += 1
        a = rng.choice(pool)
        keys = sorted(k for k in names[a].cles_noms_famille if len(by_surname[k]) > 1)
        b = rng.choice(by_surname[rng.choice(keys)])
        if a != b and comparer_cles(names[a], names[b]).noms_famille >= NiveauNom.VARIANTE:
            pairs.add(ordered(a, b))
    return sorted(pairs)


# --- batch 2 (ADR 0019): family-blind sources, different trees only --------------------

def pool_same_name_year(people: list[Personne]) -> list[Pair]:
    """B. Same birth year and the same name, identical or variant (graded level >= VARIANTE:
    no omitted given name, no phonetic-only match, no ambiguous nickname), in different trees.
    No condition on parents or any other relative. Placeholder names are out. Candidates are
    bucketed by (birth year, surname key) and compared pairwise inside a bucket."""
    blocks: dict[tuple[int, str], list[Personne]] = defaultdict(list)
    names: dict[Cle, CleNom] = {}
    for p in people:
        year = p.faits.get("BIRT")
        if not (year and has_real_name(p)):
            continue
        nk = person_name(p)
        if nk.cles_prenoms and nk.cles_noms_famille:
            names[cle(p)] = nk
            for k in nk.cles_noms_famille:
                blocks[(int(year), k)].append(p)
    pairs = set()
    for g in blocks.values():
        for i, p in enumerate(g):
            for q in g[i + 1:]:
                if (p.tree_id != q.tree_id
                        and comparer_cles(names[cle(p)], names[cle(q)], fonem_code).niveau
                        >= NiveauNom.VARIANTE):
                    pairs.add(ordered(cle(p), cle(q)))
    return sorted(pairs)


def full_marriage_dates(p: Personne) -> set[tuple[int, int, int]]:
    """The person's marriage dates that are exact to the day: (year, month, day). Qualified
    dates (ABT, BEF, AFT, EST, BET, OR) and dates without a day or month are left out."""
    out = set()
    for m in p.mariages:
        d = analyser_date(m.get("date"))
        if (d is not None and d.qualificatif == "exact" and d.annee_fin is None
                and d.mois is not None and d.jour is not None):
            out.add((d.annee, d.mois, d.jour))
    return out


def pool_same_marriage_date(people: list[Personne], group_cap: int = 4) -> list[Pair]:
    """C. Same full marriage date (exact day), same sex and same birth year, in different trees;
    no condition on the spouse or the name (placeholder names are out). People are grouped by
    (marriage date, sex, birth year); a group of more than `group_cap` people is dropped whole
    (a date shared that widely is more likely a default or a mass entry than one event)."""
    groups: dict[tuple, list[Cle]] = defaultdict(list)
    for p in people:
        year = p.faits.get("BIRT")
        if not (year and p.sexe in ("M", "F") and has_real_name(p)):
            continue
        for d in full_marriage_dates(p):
            groups[(d, p.sexe, int(year))].append(cle(p))
    pairs = set()
    for g in groups.values():
        if len(g) > group_cap:
            continue
        g = sorted(set(g))
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                if a[0] != b[0]:
                    pairs.add(ordered(a, b))
    return sorted(pairs)


def exclude_pairs(pools: dict[str, list[Pair]], excluded: set[Pair]) -> dict[str, list[Pair]]:
    """The pools without any pair in `excluded` (ordered keys), e.g. every pair of batch 1."""
    return {k: [p for p in v if p not in excluded] for k, v in pools.items()}


# --- quotas, rollover, dedup ----------------------------------------------------------

@dataclass
class SourceStats:
    name: str
    quota: int
    target: int = 0        # quota + shortfall carried from earlier sources
    available: int = 0     # eligible pairs before sampling
    proposed: int = 0      # pairs drawn from the pool (some are duplicates of earlier sources)
    kept: int = 0          # new pairs after dedup
    same_tree: int = 0     # of the kept pairs


@dataclass
class _Entry:
    source: str
    others: list[str] = field(default_factory=list)


def select_pairs(pools: dict[str, list[Pair]], sources: list[CandidateSource], seed: int,
                 id_start: int = 1) -> tuple[list[LabelledPair], list[SourceStats]]:
    """`id_start`: number of the first pair id (batch 2 continues after batch 1)."""
    chosen: dict[Pair, _Entry] = {}
    stats, carry = [], 0
    for src in sources:
        pool = list(pools.get(src.name, []))
        st = SourceStats(src.name, src.quota, target=src.quota + carry, available=len(pool))
        random.Random(f"{seed}/{src.name}").shuffle(pool)
        for pair in pool:
            if st.kept >= st.target:
                break
            st.proposed += 1
            if pair in chosen:
                continue
            chosen[pair] = _Entry(src.name)
            st.kept += 1
            st.same_tree += pair[0][0] == pair[1][0]
        carry = st.target - st.kept
        stats.append(st)
    for src in sources:                          # record every other source that has the pair
        for pair in pools.get(src.name, []):
            e = chosen.get(pair)
            if e is not None and e.source != src.name and src.name not in e.others:
                e.others.append(src.name)
    order = [s.name for s in sources]
    final = sorted(chosen)
    random.Random(f"{seed}/order").shuffle(final)   # labeller must not see sources in blocks
    pairs = [LabelledPair(f"p{i + id_start:04d}", a[0], a[1], b[0], b[1], source=chosen[(a, b)].source,
                          other_sources=sorted(chosen[(a, b)].others, key=order.index),
                          same_tree=a[0] == b[0])
             for i, (a, b) in enumerate(final)]
    return pairs, stats
