"""The ranker interface shared by baselines and the R-GCN."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from genealogie_acadienne.commun.voisinage import Cle


class Ranker(Protocol):
    name: str

    def score(self, query: Cle, candidates: list[Cle]) -> np.ndarray:
        """One score per candidate (higher = more likely the same person)."""
        ...


def cosine_scores(embeddings: dict[Cle, np.ndarray], query: Cle, candidates: list[Cle]) -> np.ndarray:
    """Dot products of L2-normalised vectors (= cosine similarity)."""
    if not candidates:
        return np.zeros(0)
    q = embeddings[query]
    return np.stack([embeddings[c] for c in candidates]) @ q


# --- whole-population search (no blocking) -------------------------------------------------
# Rankers that support it implement `prepare(targets)` (once; whatever the ranker needs to score
# against that fixed list) and `score_all(queries, prepared)` -> array (len(queries), len(targets)).

def dense_prepare(embeddings: dict[Cle, np.ndarray], targets: list[Cle], device: str = "auto"):
    """Target embeddings as one tensor on `device` (the GPU when there is one)."""
    import torch

    from ..config import resolve_device

    return torch.from_numpy(np.stack([embeddings[t] for t in targets]).astype(np.float32)
                            ).to(resolve_device(device))


def dense_scores(embeddings: dict[Cle, np.ndarray], queries: list[Cle], prepared) -> np.ndarray:
    import torch

    q = torch.from_numpy(np.stack([embeddings[k] for k in queries]).astype(np.float32)
                         ).to(prepared.device)
    with torch.no_grad():
        return (q @ prepared.T).cpu().numpy()
