"""Disk cache of R-GCN embeddings of REAL people, shared by the RQ1 stages.

`evaluate`, `rq1-unblocked` and `rq1-nameless` all embed the real population with each trained
encoder. A real person's embedding depends only on their own tree (edges never cross trees), the
features and the model weights, so it is the same whether or not the benchmark's clone trees are in
the graph. Clone trees are never cached (their content changes with the benchmark). The file
`rq1/embeddings/rgcn_k{k}.npz` carries a signature; any change to the encoder weights, the
features config, the real people (names, sex, facts, family links) or the library commit makes it
stale, and it is then recomputed. A library with uncommitted changes is never cached.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from genealogie_acadienne.commun.voisinage import Cle

from ..config import Config
from ..evaluation.report import library_git_state
from ..graph import FamilyGraph
from .train import TrainedEncoder, embed, feature_signature


def clone_trees(cfg: Config) -> set[int]:
    bc = cfg.benchmark
    return {bc.clone_tree_base + t for t in range(len(bc.tiers))}


def model_fingerprint(enc: TrainedEncoder) -> str:
    h = hashlib.sha256(str(enc.k).encode())
    for name, tensor in sorted(enc.model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def population_fingerprint(people: list, excluded_trees: set[int]) -> str:
    """Hash of the real people as the graph sees them (name, sex, facts, family links)."""
    h = hashlib.sha256()
    for p in sorted((p for p in people if p.tree_id not in excluded_trees),
                    key=lambda p: (p.tree_id, p.person_id)):
        h.update(repr((p.tree_id, p.person_id, p.nom_complet, p.prenoms, p.nom_famille, p.sexe,
                       sorted(p.faits.items()), sorted((p.lieux or {}).items()),
                       [x.get("person_id") for x in p.parents], [x.get("person_id") for x in p.enfants],
                       [x.get("person_id") for x in p.conjoints])).encode())
    return h.hexdigest()


def _signature(enc: TrainedEncoder, people: list, cfg: Config) -> dict | None:
    lib = library_git_state()
    if lib["library_git_commit"] is None or lib["library_uncommitted_changes"] is not False:
        return None            # features of an unknown or modified library: never cached
    return {"model": model_fingerprint(enc), "features": feature_signature(cfg),
            "population": population_fingerprint(people, clone_trees(cfg)),
            "library": lib["library_git_commit"], "out_dim": cfg.model.out_dim}


def _load(path: Path, signature: dict) -> dict[Cle, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as z:
        if json.loads(str(z["signature"])) != json.loads(json.dumps(signature)):
            return {}
        return {(int(t), str(i)): v for t, i, v in zip(z["tree"], z["person"], z["vectors"])}


def _save(path: Path, signature: dict, vectors: dict[Cle, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(vectors)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, tree=np.array([k[0] for k in keys]), person=np.array([k[1] for k in keys]),
             vectors=np.stack([vectors[k] for k in keys]), signature=json.dumps(signature))
    os.replace(tmp, path)


def embed_cached(enc: TrainedEncoder, graph: FamilyGraph, keys: list[Cle], cfg: Config,
                 people: list, path: Path, log=print) -> np.ndarray:
    """Like `embed`, but real people come from (and go to) the cache at `path`."""
    excluded = clone_trees(cfg)
    signature = _signature(enc, people, cfg)
    if signature is None:
        log("  embedding cache off (library commit unknown or has uncommitted changes)")
        return embed(enc, graph, keys, cfg)
    have = _load(path, signature)
    missing = [k for k in keys if k[0] not in excluded and k not in have]
    if missing:
        log(f"  k={enc.k}: embedding {len(missing)} real people ({len(have)} cached)")
        have.update(zip(missing, embed(enc, graph, missing, cfg)))
        _save(path, signature, have)
    else:
        log(f"  k={enc.k}: real-people embeddings read from cache")
    fresh_keys = [k for k in keys if k[0] in excluded]
    fresh = dict(zip(fresh_keys, embed(enc, graph, fresh_keys, cfg))) if fresh_keys else {}
    return np.stack([have[k] if k in have else fresh[k] for k in keys]) if keys else \
        np.zeros((0, cfg.model.out_dim), dtype=np.float32)
