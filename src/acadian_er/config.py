"""Experiment configuration: YAML files -> typed dataclasses.

Every experiment is driven by one YAML file (see `configs/`). Unknown keys are
an error, so a typo never silently falls back to a default. `seed_everything`
seeds Python, NumPy and PyTorch from `Config.seed`.
"""

from __future__ import annotations

import dataclasses
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml


@dataclass
class SyntheticConfig:
    n_fondateurs: int = 12
    n_generations: int = 5
    n_arbres: int = 6
    profondeur_arbre: int = 3


@dataclass
class DataConfig:
    source: str = "synthetic"            # "synthetic" | "snapshot"
    snapshot_dir: str = "data/snapshots/webtrees"
    # where `acadian-er snapshot` reads the WebTrees tables from
    database: str = "parquet"            # "parquet" (offline export) | "mariadb" (live, .env)
    parquet_dir: str = "../data/parquet" # export made with the library's exporter_base
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


@dataclass
class BenchmarkConfig:
    out_dir: str = "data/benchmarks/default"
    n_anchors: int = 200                 # anchors per tier
    pool_factor: float = 3.0             # anchor pool = n_anchors * pool_factor eligible people
    min_fields: int = 3                  # well-documented: dated facts + names present
    min_family: int = 3                  # well-documented: relatives present in the tree
    clone_depth: int = 1                 # 1 = immediate family (parents, spouses, children)
    clone_tree_base: int = 900           # clone trees are clone_tree_base + tier number
    tiers: list[str] = field(default_factory=lambda: [
        "t0_clean", "t1_name", "t2_dates", "t3_parent_names", "t4_neighbourhood", "t5_one_line"])
    date_shift_max: int = 5
    date_drop_prob: float = 0.5
    keep_fraction: float = 0.25          # tier 4: share of relatives kept
    # candidate lists from the library's variant-aware index (original spelling, variant groups,
    # FONEM code) instead of the exact-key index; still ONE list shared by every method
    variant_candidates: bool = False


NAME_CHANNELS = ("orig", "variant", "phonetic")


@dataclass
class FeatureConfig:
    given_dim: int = 128
    surname_dim: int = 64
    place_dim: int = 32
    year_center: float = 1750.0
    year_scale: float = 100.0
    # name channels, each hashed into its own slice of the given-name and surname blocks:
    # orig = original-spelling tokens, variant = variant-group tokens, phonetic = FONEM tokens
    name_channels: list[str] = field(default_factory=lambda: ["orig", "variant", "phonetic"])

    def __post_init__(self):
        if not self.name_channels or any(c not in NAME_CHANNELS for c in self.name_channels) \
                or len(set(self.name_channels)) != len(self.name_channels):
            raise ValueError(f"features.name_channels must be distinct names from {NAME_CHANNELS}, "
                             f"got {self.name_channels!r}")


@dataclass
class ModelConfig:
    hidden_dim: int = 128
    out_dim: int = 64
    num_bases: int | None = None
    dropout: float = 0.1


@dataclass
class AugmentConfig:
    drop_given_prob: float = 0.3
    name_variant_prob: float = 0.2
    drop_fact_prob: float = 0.3
    shift_year_prob: float = 0.2
    shift_year_max: int = 3
    drop_place_prob: float = 0.3
    drop_edge_prob: float = 0.3


@dataclass
class TrainConfig:
    ks: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    epochs: int = 10
    batch_size: int = 256
    anchors_per_epoch: int | None = 20_000   # None = every training node each epoch
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.1
    device: str = "auto"                     # "auto" | "cpu" | "cuda"
    augment: AugmentConfig = field(default_factory=AugmentConfig)


@dataclass
class TextEmbeddingConfig:
    st_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    st_batch_size: int = 64
    st_device: str = "auto"


RQ1_METHODS = frozenset({
    "criteria_own", "criteria_family", "criteria_family_variants", "exact_name",
    "soundex", "daitch_mokotoff", "fonem", "double_metaphone",
    "tfidf", "tfidf_family", "tfidf_variants", "tfidf_family_variants",
    "sentence_transformer", "sentence_transformer_variants"})


def is_known_method(name: str) -> bool:
    return name in RQ1_METHODS or (name.startswith("rgcn_k") and name[6:].isdigit())


EMBEDDING_METHOD_PREFIXES = ("tfidf", "sentence_transformer", "rgcn_k")


def is_embedding_method(name: str) -> bool:
    return name.startswith(EMBEDDING_METHOD_PREFIXES)


@dataclass
class UnblockedConfig:
    """The no-blocking setting (ADR 0016): each query is ranked against the whole population."""
    enabled: bool = False            # run it as part of `rq1`; the `rq1-unblocked` stage always runs
    methods: list[str] = field(default_factory=list)   # empty = every embedding method of rq1.methods
    # tiers only meaningful without blocking: left out of the main (blocked) table
    only_tiers: list[str] = field(default_factory=lambda: ["t6_name_removed"])
    chunk_size: int = 64             # queries scored per matrix product
    # `rq1-nameless`: real records missing a surname or given names, no ground truth
    nameless_top_k: int = 10         # suggested matches kept per query and method
    nameless_min_relatives: int = 1  # a query needs at least this many relatives in its tree

    def __post_init__(self):
        bad = [m for m in self.methods if not (is_known_method(m) and is_embedding_method(m))]
        if bad:
            raise ValueError(f"rq1.unblocked.methods must be embedding methods "
                             f"(tfidf*, sentence_transformer*, rgcn_k<k>), got {bad}")


@dataclass
class RQ1Config:
    methods: list[str] = field(default_factory=lambda: [
        "criteria_own", "criteria_family", "tfidf", "tfidf_family", "sentence_transformer", "rgcn_k0", "rgcn_k1", "rgcn_k2", "rgcn_k3"])
    recall_ks: list[int] = field(default_factory=lambda: [5, 10])
    bootstrap_resamples: int = 2000   # query resamples for the 95% CIs (0 = no CIs)
    unblocked: UnblockedConfig = field(default_factory=UnblockedConfig)

    def __post_init__(self):
        bad = [m for m in self.methods if not is_known_method(m)]
        if bad:
            raise ValueError(f"unknown rq1.methods {bad}; known: {sorted(RQ1_METHODS)}, "
                             "rgcn_k<k>")


@dataclass
class BackendConfig:
    kind: str = "fake"                       # "fake" | "ollama" | "openai_compat" | "replay"
    model: str = ""
    base_url: str = ""
    api_key_env: str | None = None           # name of the env var holding the key
    temperature: float = 0.0
    seed: int | None = 0
    timeout_s: float = 120.0
    json_mode: bool = True
    num_ctx: int | None = None               # ollama context window in tokens (its default is small)
    replay_path: str = ""                    # replay: JSONL of replies from remote/run_ollama.py
    retry_invalid: int = 2                   # extra attempts for an unusable reply (secondary seeds)


CANDIDATE_SOURCES = ("shared_citation", "tfidf_names_differ", "old_method",
                     "same_name_year_diff_parents", "random_same_surname", "tfidf_family_only",
                     # batch 2 (ADR 0019): family-blind, different trees only
                     "b2_shared_citation", "b2_same_name_year", "b2_same_marriage_date")


@dataclass
class CandidateSource:
    name: str
    quota: int


def default_candidate_sources() -> list[CandidateSource]:
    return [CandidateSource("shared_citation", 40), CandidateSource("tfidf_names_differ", 50),
            CandidateSource("old_method", 30), CandidateSource("same_name_year_diff_parents", 30),
            CandidateSource("random_same_surname", 20),
            CandidateSource("tfidf_family_only", 20)]


@dataclass
class RQ2Config:
    backend: BackendConfig = field(default_factory=BackendConfig)
    ks: list[int] = field(default_factory=lambda: [0, 2])
    labels_path: str = "data/rq2/labelled_pairs.jsonl"
    candidates_out: str = "data/rq2/candidates_to_label.jsonl"
    # pair sources, in order; a source that falls short passes its shortfall to the next ones
    candidate_sources: list[CandidateSource] = field(default_factory=default_candidate_sources)
    n_queries: int = 300          # tfidf_names_differ: real people sampled as queries
    top_n: int = 3                # tfidf_names_differ: top candidates kept per query
    old_method_min_criteria: int = 4
    # batch 2 (ADR 0019): candidate files whose pairs are never proposed again, the number of
    # the first pair id, and the largest same-marriage-date group kept
    exclude_pairs_from: list[str] = field(default_factory=list)
    pair_id_start: int = 1
    extra_labels_paths: list[str] = field(default_factory=list)   # scored with labels_path
    marriage_group_cap: int = 4
    max_pairs: int | None = None
    include_unsure: bool = False  # send `unsure` pairs to the model too (they are in no metric)
    resume: bool = False          # reuse valid records of an earlier responses.jsonl (same prompt hash)
    bootstrap_resamples: int = 2000   # paired k=2 - k=0 bootstrap; 0 disables
    # rq2-profile: which RQ1 matchers to profile (empty = every rq1.methods entry) and the
    # rank at or below which a pair counts as "found"
    profile_methods: list[str] = field(default_factory=list)
    profile_top_n: int = 3

    def __post_init__(self):
        bad = [m for m in self.profile_methods if not is_known_method(m)]
        if bad:
            raise ValueError(f"unknown rq2.profile_methods {bad}")
        sources = [CandidateSource(**s) if isinstance(s, dict) else s for s in self.candidate_sources]
        for s in sources:
            if s.name not in CANDIDATE_SOURCES:
                raise ValueError(f"unknown rq2.candidate_sources name {s.name!r}; use {CANDIDATE_SOURCES}")
        self.candidate_sources = sources


@dataclass
class Config:
    name: str = "default"
    seed: int = 0
    results_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    text_embedding: TextEmbeddingConfig = field(default_factory=TextEmbeddingConfig)
    rq1: RQ1Config = field(default_factory=RQ1Config)
    rq2: RQ2Config = field(default_factory=RQ2Config)

    @property
    def run_dir(self) -> Path:
        return Path(self.results_dir) / self.name


def _build(cls: type, values: dict[str, Any] | None, where: str) -> Any:
    values = dict(values or {})
    hints = get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config key(s) in {where}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        hint = hints[name]
        if dataclasses.is_dataclass(hint):
            kwargs[name] = _build(hint, value, f"{where}.{name}")
        else:
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(values: dict[str, Any]) -> Config:
    return _build(Config, values, "config")


def load_config(path: str | os.PathLike, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config; `overrides` is merged on top (nested dicts merge)."""
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        values = _merge(values, overrides)
    return config_from_dict(values)


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config_to_dict(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


def seed_everything(seed: int) -> None:
    """Seed every RNG the project uses."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


__all__ = [n for n in dir() if not n.startswith("_") and n not in {"annotations", "get_args", "get_origin"}]
