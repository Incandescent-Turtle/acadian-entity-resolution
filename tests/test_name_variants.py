"""Graded name comparison wired into the project: hand-built people only."""

import json

import numpy as np
import pytest

from genealogie_acadienne import Personne, normaliser
from genealogie_acadienne.commun.voisinage import indexer

from acadian_er.baselines import CriteriaRanker, TfidfEncoder, VariantEmbeddingRanker, record_profiles
from acadian_er.baselines.text_embedding import variant_profile_names
from acadian_er.config import FeatureConfig, config_from_dict
from acadian_er.experiments.rq2 import retag_pairs, retagged_path, stage_retag
from acadian_er.graph.features import FeatureEncoder
from acadian_er.rq2 import LabelledPair, build_context, read_labels, write_labels


def P(tree, xid, prenoms, nom, sexe="U", parents=(), birth=None):
    full = f"{prenoms} {nom}"
    return Personne(tree_id=tree, person_id=xid, nom_complet=full, nom_norm=normaliser(full), sexe=sexe,
                    faits={"BIRT": birth} if birth else {}, prenoms=prenoms, nom_famille=nom,
                    parents=[{"nom": x, "nom_norm": normaliser(x), "naissance": None} for x in parents])


# --- prompt fact ---------------------------------------------------------------------------

def test_name_comparison_fact_same_at_every_k_and_own_names_only():
    a = P(1, "A", "Elise", "Doucet", parents=["Pierre Doucet"])
    b = P(2, "A", "Elizabeth", "Doucet", parents=["Paul Comeau"])
    index = indexer([a, b])
    facts = [build_context(a, b, index, k).by_id()["name_comparison"] for k in (0, 2)]
    assert facts[0] == facts[1] == "given names: variant (Elise ~ Elizabeth); surname: identical"
    ctx = build_context(a, b, index, 0)
    assert ctx.facts[-1].id == "name_comparison"
    assert "Pierre" not in ctx.facts[-1].value and "Comeau" not in ctx.facts[-1].value


# --- retag ---------------------------------------------------------------------------------

def test_retag_writes_new_file_and_keeps_labels(tmp_path, tiny_cfg):
    people = [P(1, "A", "Marie", "Doucet"), P(2, "A", "Mary", "Doucette"), P(3, "A", "Rose", "Babin")]
    index = indexer(people)
    pairs = [LabelledPair("p1", 1, "A", 2, "A", label="match", name_relation="partial 1/2", notes="n"),
             LabelledPair("p2", 1, "A", 9, "Z", name_relation="old")]
    out, missing = retag_pairs(pairs, index)
    assert [p.name_relation for p in out] == ["variant", "old"] and missing == 1
    assert out[0].label == "match" and out[0].notes == "n" and pairs[0].name_relation == "partial 1/2"

    src = tmp_path / "rq2" / "to_label.jsonl"
    write_labels(pairs, src)
    before = src.read_bytes()
    written = stage_retag(tiny_cfg, log=lambda *a: None, people=people)
    assert written == [retagged_path(src)] and src.read_bytes() == before
    assert read_labels(written[0])[0].name_relation == "variant"
    assert not retagged_path(tiny_cfg.rq2.labels_path).exists()      # no labels file: skipped


# --- criteria_family_variants ---------------------------------------------------------------

def test_criteria_family_variants_pool_and_relatives():
    q = P(1, "Q", "Elise", "Doucet", "F", ["Pierre Comeau"], 1750)
    c = P(2, "C", "Elizabeth", "Doucet", "F", ["Pierre Comeau"], 1750)
    people = indexer([q, c])
    own = CriteriaRanker(people, "own").score((1, "Q"), [(2, "C")])
    fam = CriteriaRanker(people, "family").score((1, "Q"), [(2, "C")])
    var = CriteriaRanker(people, "family_variants").score((1, "Q"), [(2, "C")])
    assert own[0] < 100 and fam[0] < 100                  # exact pool: Elise != Elizabeth
    assert var[0] >= 100                                  # variant pool bonus
    assert var[0] >= fam[0]


# --- variant-aware text ---------------------------------------------------------------------

def test_variant_profiles_one_per_group_capped():
    assert variant_profile_names("Mary Elise Doucette") == ["marie elisabeth doucet"]
    assert variant_profile_names("Pierre Doucet") == []
    fred = variant_profile_names("Fred Thibodeaux")
    assert len(fred) == 2 and fred[0].startswith("alfred") and fred[1].startswith("frederic")
    assert len(variant_profile_names("Fred Doucet", max_profiles=2)) == 1
    p = P(1, "A", "Fred", "Doucet")
    assert record_profiles(p)[0].startswith("Fred Doucet") and len(record_profiles(p)) <= 4


def test_variant_ranker_scores_variants_and_keeps_plain_rows_unchanged():
    q = P(1, "Q", "Elise", "Thibodeau", "F", birth=1750)
    v = P(2, "V", "Elizabeth", "Thibodeaux", "F", birth=1750)
    other = P(3, "O", "Rose", "Babin", "F", birth=1750)
    people = indexer([q, v, other])
    keys = sorted(people)
    r = VariantEmbeddingRanker(TfidfEncoder(), people, keys)
    assert r.name == "tfidf_variants"
    s = r.score((1, "Q"), [(2, "V"), (3, "O")])
    assert s[0] > s[1] and s[0] > 0.99
    assert VariantEmbeddingRanker(TfidfEncoder(), people, keys, family=True).name == "tfidf_family_variants"


# --- R-GCN name features --------------------------------------------------------------------

def test_name_channels_slices_and_determinism():
    cfg = FeatureConfig(given_dim=32, surname_dim=16, place_dim=8)
    enc = FeatureEncoder(cfg)
    assert enc.blocks["given"].stop - enc.blocks["given"].start == 3 * 32
    a, b = P(1, "A", "Elise", "Doucet"), P(1, "B", "Elizabeth", "Doucette")
    va, vb = enc.encode(a), enc.encode(b)
    assert np.array_equal(va, enc.encode(a))
    g = enc.blocks["given"]
    orig, variant = slice(g.start, g.start + 32), slice(g.start + 32, g.start + 64)
    assert not np.array_equal(va[orig], vb[orig])                 # spellings differ
    assert np.array_equal(va[variant], vb[variant])               # same variant group
    one = FeatureEncoder(FeatureConfig(given_dim=32, surname_dim=16, place_dim=8, name_channels=["orig"]))
    assert one.dim == enc.dim - 2 * (32 + 16)


# --- config ---------------------------------------------------------------------------------

def test_config_validation():
    with pytest.raises(ValueError, match="name_channels"):
        config_from_dict({"features": {"name_channels": ["orig", "soundex"]}})
    with pytest.raises(ValueError, match="rq1.methods"):
        config_from_dict({"rq1": {"methods": ["tfidf", "tfidf_variantz"]}})
    cfg = config_from_dict({"rq1": {"methods": ["tfidf_variants", "sentence_transformer_variants",
                                                "tfidf_family_variants", "rgcn_k2"]},
                            "benchmark": {"variant_candidates": True}})
    assert cfg.benchmark.variant_candidates


# --- candidates + manifest ------------------------------------------------------------------

def test_variant_candidates_option(tiny_cfg):
    from acadian_er.benchmark import build_benchmark
    from acadian_er.data import load_population
    pop = load_population(tiny_cfg)
    tiny_cfg.benchmark.n_anchors = 5
    exact = build_benchmark(pop, tiny_cfg, log=lambda *a: None)
    tiny_cfg.benchmark.variant_candidates = True
    var = build_benchmark(pop, tiny_cfg, log=lambda *a: None)
    assert [q.query for q in exact.queries] == [q.query for q in var.queries]
    assert all(set(e.candidates) <= set(v.candidates) for e, v in zip(exact.queries, var.queries))


def test_manifest_records_library_state(tiny_cfg, tmp_path):
    from acadian_er.evaluation.report import write_manifest
    write_manifest(tiny_cfg, tmp_path / "m", stage="t")
    m = json.loads((tmp_path / "m" / "manifest.json").read_text())
    assert "library_git_commit" in m and "library_uncommitted_changes" in m
