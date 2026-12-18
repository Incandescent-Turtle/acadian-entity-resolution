"""Baseline: attribute-only text embeddings of a single record.

A record is written out as text (`record_text`) WITHOUT any relative, then
embedded by one of two encoders:

  TfidfEncoder                char 2-4-gram TF-IDF (default; deterministic,
                              no download, used in tests)
  SentenceTransformerEncoder  a pretrained multilingual sentence model
                              (downloaded once from Hugging Face; runs on the GPU)

`record_text_family` adds the relatives' names (the `tfidf_family` baseline).

Candidates are ranked by cosine similarity to the query.
"""

from __future__ import annotations

import numpy as np

from genealogie_acadienne import Personne, normaliser
from genealogie_acadienne.commun.variantes import CANONIQUES_PRENOM, cle_nom_famille, cles_prenom, nom_famille_probable
from genealogie_acadienne.commun.voisinage import Cle

from ..config import TextEmbeddingConfig, resolve_device
from .base import cosine_scores, dense_prepare, dense_scores

FACT_LABELS = {"BIRT": "born", "BAPM": "baptised", "DEAT": "died", "BURI": "buried"}


def record_text(p: Personne, nom: str | None = None) -> str:
    """e.g. 'Marie Louise Comeaux | female | born 12 MAR 1745 Grand-Pré, Acadie | died 1801 | married 1765'.
    `nom` replaces the written full name (used by the variant-aware profiles)."""
    parts = [nom or p.nom_complet or "(no name)",
             {"M": "male", "F": "female"}.get(p.sexe, "sex unknown")]
    parts += [f"also known as {n}" for n in p.noms_alternatifs]
    for fact, label in FACT_LABELS.items():
        date = p.dates.get(fact) or (str(p.faits[fact]) if p.faits.get(fact) else "")
        place = p.lieux.get(fact, "")
        if date or place:
            parts.append(" ".join(x for x in (label, date, place) if x))
    for m in p.mariages:
        when = m.get("date") or (str(m["annee"]) if m.get("annee") else "")
        if when or m.get("lieu"):
            parts.append(" ".join(x for x in ("married", when, m.get("lieu") or "") if x))
    return " | ".join(parts)


def _relative_names(relatives, rename=None) -> str:
    return "; ".join((rename(r["nom"]) if rename else r["nom"]) for r in relatives if r.get("nom"))


def record_text_family(p: Personne, nom: str | None = None, rename=None) -> str:
    """`record_text` plus the names of the parents, spouses and children (the relatives
    `criteria_family` compares), in that fixed order, e.g.
    '... | parents: Pierre Doucet; Marie Leblanc | spouses: Anne Gaudet | children: Jean Doucet'."""
    parts = [record_text(p, nom)]
    for label, relatives in (("parents", p.parents), ("spouses", p.conjoints), ("children", p.enfants)):
        names = _relative_names(relatives, rename)
        if names:
            parts.append(f"{label}: {names}")
    return " | ".join(parts)


# --- variant-aware profiles ---------------------------------------------------------------

MAX_PROFILES = 4        # per person: the record as written + at most 3 variant profiles


def variant_profile_names(nom_complet: str | None, nom_famille: str | None = None,
                          max_profiles: int = MAX_PROFILES) -> list[str]:
    """Alternative spellings of a full name, one per variant GROUP (never one per spelling).

    Each given name that is in the library's variant table is replaced by its group name
    (Mary -> marie, Elise -> elisabeth); the surname by its spelling key (Thibodeaux -> tibodo).
    A nickname listed in several groups (Fred: alfred, frederic) is ambiguous: it gets one
    profile per group, the other given names taking their group (or staying as written). Names
    outside the table stay as written. The written name itself is not returned (the caller adds
    it); an empty list means there is no variant to add. At most `max_profiles - 1` profiles
    (groups in alphabetical order)."""
    full = normaliser(nom_complet)
    if not full:
        return []
    surname = normaliser(nom_famille_probable(nom_complet, nom_famille))
    given = full[: -len(surname)].split() if surname and full.endswith(surname) else full.split()
    key = cle_nom_famille(surname) if surname and full.endswith(surname) else ""
    groups = [sorted(cles_prenom(t)) if t in CANONIQUES_PRENOM else [t] for t in given]
    ambiguous = sorted({g for gs in groups if len(gs) > 1 for g in gs})
    choices = ambiguous or [None]
    profiles: list[str] = []
    for choice in choices:
        words = [(choice if choice in gs else gs[0]) if len(gs) > 1 else gs[0] for gs in groups]
        text = " ".join([*words, *([key] if key else [])])
        if text != full and text not in profiles:
            profiles.append(text)
    return profiles[: max_profiles - 1]


def _canonical_name(nom: str) -> str:
    """The first variant profile of a relative's name (or the name as written)."""
    return (variant_profile_names(nom) or [nom])[0]


def record_profiles(p: Personne, family: bool = False, max_profiles: int = MAX_PROFILES) -> list[str]:
    """Texts of one person: the record as written first, then the record with the names replaced
    by each variant group (see `variant_profile_names`; with `family`, relatives' names too, each
    by its first variant profile). At most `max_profiles` texts, distinct."""
    texts = [record_text_family(p) if family else record_text(p)]
    for nom in variant_profile_names(p.nom_complet, p.nom_famille, max_profiles):
        t = record_text_family(p, nom, _canonical_name) if family else record_text(p, nom)
        if t not in texts:
            texts.append(t)
    return texts[:max_profiles]


class TfidfEncoder:
    name = "tfidf"

    def encode(self, texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                              lowercase=True, strip_accents="unicode")
        return vec.fit_transform(texts)     # rows L2-normalised (sparse)


class SentenceTransformerEncoder:
    name = "sentence_transformer"

    def __init__(self, cfg: TextEmbeddingConfig):
        self.cfg = cfg

    def encode(self, texts: list[str]) -> np.ndarray:
        # imported here only because loading transformers takes seconds
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.cfg.st_model, device=resolve_device(self.cfg.st_device))
        return model.encode(texts, batch_size=self.cfg.st_batch_size, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)


class EmbeddingRanker:
    """Embeds every record that appears in a query or candidate list once, up front."""

    def __init__(self, encoder, people: dict[Cle, Personne], keys: list[Cle], text_fn=record_text,
                 name: str | None = None):
        self.name = name or encoder.name
        keys = sorted(set(keys))
        matrix = encoder.encode([text_fn(people[k]) for k in keys])
        self._pos = {k: i for i, k in enumerate(keys)}
        if hasattr(matrix, "toarray"):           # sparse TF-IDF: keep rows sparse
            self._matrix = matrix.tocsr()
            self._sparse = {k: matrix[i] for i, k in enumerate(keys)}
            self.embeddings = None
        else:
            self._sparse = None
            self.embeddings = {k: matrix[i] for i, k in enumerate(keys)}

    def prepare(self, targets: list[Cle]):
        if self._sparse is not None:
            return self._matrix[[self._pos[t] for t in targets]].T.tocsr()
        return dense_prepare(self.embeddings, targets)

    def score_all(self, queries: list[Cle], prepared) -> np.ndarray:
        """Cosine of every query against every prepared target: (len(queries), len(targets))."""
        if self._sparse is not None:
            return (self._matrix[[self._pos[q] for q in queries]] @ prepared).toarray()
        return dense_scores(self.embeddings, queries, prepared)

    def score(self, query: Cle, candidates: list[Cle]) -> np.ndarray:
        if not candidates:
            return np.zeros(0)
        if self._sparse is not None:
            from scipy.sparse import vstack

            return (vstack([self._sparse[c] for c in candidates]) @ self._sparse[query].T).toarray().ravel()
        return cosine_scores(self.embeddings, query, candidates)


class VariantEmbeddingRanker:
    """Variant-aware text ranker: a pair scores the MAXIMUM cosine over every pair of profiles
    (the record as written, and the record with names replaced by each variant group; at most
    `MAX_PROFILES` per person, see `record_profiles`). One encoder fit over all profiles."""

    def __init__(self, encoder, people: dict[Cle, Personne], keys: list[Cle], family: bool = False,
                 name: str | None = None):
        self.name = name or f"{encoder.name}_{'family_' if family else ''}variants"
        keys = sorted(set(keys))
        texts, owner = [], []
        for i, k in enumerate(keys):
            for t in record_profiles(people[k], family):
                texts.append(t)
                owner.append(i)
        matrix = encoder.encode(texts)
        self._sparse = hasattr(matrix, "toarray")
        rows: dict[Cle, list[int]] = {k: [] for k in keys}
        for r, i in enumerate(owner):
            rows[keys[i]].append(r)
        self._matrix, self._rows = matrix, rows

    def _block(self, key: Cle):
        return self._matrix[self._rows[key]]

    def score(self, query: Cle, candidates: list[Cle]) -> np.ndarray:
        if not candidates:
            return np.zeros(0)
        q = self._block(query)
        out = np.empty(len(candidates))
        for i, c in enumerate(candidates):
            sim = self._block(c) @ q.T
            out[i] = (sim.toarray() if self._sparse else sim).max()
        return out

    def prepare(self, targets: list[Cle]):
        """Profile rows of the targets stacked in order, and where each target's block starts."""
        rows = [r for t in targets for r in self._rows[t]]
        starts = np.cumsum([0] + [len(self._rows[t]) for t in targets[:-1]])
        m = self._matrix[rows]
        if self._sparse:
            m = m.T.tocsr()
        else:
            import torch

            from ..config import resolve_device
            m = torch.from_numpy(np.asarray(m, dtype=np.float32)).to(resolve_device("auto"))
        return m, starts

    def score_all(self, queries: list[Cle], prepared) -> np.ndarray:
        """Best profile-pair cosine of every query against every prepared target."""
        m, starts = prepared
        out = np.empty((len(queries), len(starts)), dtype=np.float32)
        for i, q in enumerate(queries):
            block = self._block(q)
            if self._sparse:
                sim = (block @ m).toarray().max(axis=0)
            else:
                import torch

                with torch.no_grad():
                    sim = (torch.from_numpy(np.asarray(block, dtype=np.float32)).to(m.device)
                           @ m.T).max(dim=0).values.cpu().numpy()
            out[i] = np.maximum.reduceat(sim, starts)
        return out
