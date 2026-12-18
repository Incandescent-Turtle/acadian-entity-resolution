"""RQ2 breakdowns: pair metadata, overflow, unsure filtering, group tables, paired bootstrap."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from acadian_er.experiments.rq2 import stage_verify, synthetic_labelled_pairs
from acadian_er.rq2 import ContextOverflowError, FakeBackend, paired_bootstrap, verification_metrics


def _run(cfg, people, pairs, backend=None, **rq2):
    cfg = dataclasses.replace(cfg, rq2=dataclasses.replace(cfg.rq2, **rq2))
    stage_verify(cfg, people=people, pairs=pairs, backend=backend or FakeBackend(), log=lambda *a: None)
    return cfg.run_dir / "rq2"


def _records(out):
    return [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]


class Recorder(FakeBackend):
    def __init__(self):
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append((system, user))
        return super().complete(system, user)


def test_metadata_in_records_never_in_prompt(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 6)
    other = [dataclasses.replace(p, source="old_method", other_sources=["x"], name_relation="partial",
                                 family_decisive=True, same_tree=True) for p in pairs]
    r1, r2 = Recorder(), Recorder()
    out = _run(tiny_cfg, people, pairs, r1)
    rec = _records(out)
    assert {"source", "other_sources", "name_relation", "family_decisive", "same_tree"} <= set(rec[0])
    _run(tiny_cfg, people, other, r2)
    assert r1.prompts == r2.prompts


class Overflowing(FakeBackend):
    def complete(self, system, user):
        if len(user) > 1500:
            raise ContextOverflowError("prompt filled the whole context window")
        return super().complete(system, user)


def test_overflow_recorded_and_excluded(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 10)
    out = _run(tiny_cfg, people, pairs, Overflowing())
    rec = pd.DataFrame(_records(out))
    over = rec[rec["verdict"] == "overflow"]
    assert 0 < len(over) < len(rec)
    assert (over["parse_error"] == "context overflow").all() and (over["reply"] == "").all()
    summary = pd.read_csv(out / "summary.csv").set_index("k")
    for k, g in rec.groupby("k"):
        assert summary.loc[k, "n_overflow"] == (g["verdict"] == "overflow").sum()
        assert summary.loc[k, "n_pairs"] == (g["verdict"] != "overflow").sum()
        assert summary.loc[k, "invalid_rate"] == 0


def test_unsure_not_sent_unless_asked(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 6)
    pairs[0] = dataclasses.replace(pairs[0], label="unsure")
    ks = len(tiny_cfg.rq2.ks)
    r = Recorder()
    _run(tiny_cfg, people, pairs, r)
    assert len(r.prompts) == 5 * ks
    r = Recorder()
    _run(tiny_cfg, people, pairs, r, include_unsure=True)
    assert len(r.prompts) == 6 * ks


def test_breakdown_files(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 8)
    names = ["shared_citation", "old_method", "random_same_surname", "tfidf_family_only"]
    pairs = [dataclasses.replace(p, source=names[i % 4], name_relation="same" if i % 2 else "none",
                                 family_decisive=[True, False, None][i % 3]) for i, p in enumerate(pairs)]
    out = _run(tiny_cfg, people, pairs, ks=[0, 2], bootstrap_resamples=50)
    g = pd.read_csv(out / "summary_by_group.csv")
    assert set(g["group"]) == {"headline", "family_informed", "all"}
    assert g[(g["group"] == "all") & (g["k"] == 0)]["n_pairs"].iloc[0] == 8
    assert g[(g["group"] == "headline") & (g["k"] == 0)]["n_pairs"].iloc[0] == 4
    assert set(pd.read_csv(out / "summary_by_source.csv")["source"]) == set(names)
    assert set(pd.read_csv(out / "summary_by_name_relation.csv")["name_relation"]) == {"same", "none"}
    assert set(pd.read_csv(out / "summary_by_family_decisive.csv")["family_decisive"]) == {"true", "false", "unlabelled"}
    paired = pd.read_csv(out / "paired_k_comparison.csv")
    assert set(paired["group"]) == {"headline", "family_informed", "all"}
    assert "Paired" in (out / "report.md").read_text()
    mk = pd.read_csv(out / "min_correct_k.csv")
    assert list(mk.columns) == ["pair_id", "source", "min_correct_k"] and len(mk) == 8


def test_bootstrap_disabled(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    out = _run(tiny_cfg, people, pairs, bootstrap_resamples=0)
    assert not (out / "paired_k_comparison.csv").exists()


def test_plain_metrics_unchanged_by_by():
    rows = pd.DataFrame({"k": [0, 0, 2, 2], "gold": ["match", "not_match"] * 2,
                         "verdict": ["match", "overflow", "match", "not_match"],
                         "n_cited": [1] * 4, "n_faithful": [1] * 4, "source": ["a", "a", "b", "b"]})
    m = verification_metrics(rows).set_index("k")
    assert (m["n_pairs"].tolist(), m["n_overflow"].tolist()) == ([1, 2], [1, 0])
    m = verification_metrics(rows, by=["source"])
    assert list(m["source"]) == ["a", "b"] and list(m["k"]) == [0, 2]


def _paired_rows(spec):
    """spec: list of (pair_id, source, gold, verdict_k0, verdict_k2)."""
    return pd.DataFrame([{"pair_id": p, "source": s, "gold": g, "k": k, "verdict": v,
                          "n_cited": 0, "n_faithful": 0}
                         for p, s, g, v0, v2 in spec for k, v in ((0, v0), (2, v2))])


def test_paired_bootstrap_complete_cases_and_difference():
    spec = [(f"p{i}", "shared_citation", "match", "insufficient", "match") for i in range(20)]
    spec += [(f"n{i}", "random_same_surname", "not_match", "not_match", "not_match") for i in range(20)]
    rows = _paired_rows(spec)
    rows = rows[~((rows["pair_id"] == "p0") & (rows["k"] == 2))]      # incomplete
    rows.loc[(rows["pair_id"] == "p1") & (rows["k"] == 2), "verdict"] = "overflow"   # incomplete
    res = paired_bootstrap(rows, "headline", n_resamples=200, seed=1).set_index("metric")
    assert res.loc["recall", "n_pairs"] == 38 and res.loc["recall", "n_incomplete"] == 2
    assert res.loc["recall", "n_gold_match"] == 18
    assert res.loc["recall", "diff"] == 1.0 and res.loc["recall", "ci_low"] == 1.0
    assert res.loc["accuracy_on_decided", "diff"] == pytest.approx(0.0, abs=0.5)
    again = paired_bootstrap(rows, "headline", n_resamples=200, seed=1)
    assert again.set_index("metric").equals(res)


def test_paired_bootstrap_degenerate_resamples_do_not_crash():
    # one gold match among many non-matches: many resamples contain no gold match
    spec = [("p0", "shared_citation", "match", "not_match", "match")]
    spec += [(f"n{i}", "shared_citation", "not_match", "not_match", "not_match") for i in range(10)]
    res = paired_bootstrap(_paired_rows(spec), "all", n_resamples=300, seed=0).set_index("metric")
    assert res.loc["recall", "diff"] == 1.0 and not np.isnan(res.loc["recall", "ci_low"])
    # no gold match at all: recall undefined everywhere, so NaN rather than an error
    none = paired_bootstrap(_paired_rows(spec[1:]), "all", n_resamples=50, seed=0).set_index("metric")
    assert np.isnan(none.loc["recall", "diff"]) and np.isnan(none.loc["recall", "ci_low"])
    # empty group
    empty = paired_bootstrap(_paired_rows(spec), "family_informed", n_resamples=50, seed=0)
    assert (empty["n_pairs"] == 0).all()
