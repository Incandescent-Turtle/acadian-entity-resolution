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
        super().__init__()
        self.prompts = []

    def complete(self, system, user, seed=None):
        self.prompts.append((system, user))
        return super().complete(system, user, seed)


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
    def complete(self, system, user, seed=None):
        if len(user) > 1500:
            raise ContextOverflowError("prompt filled the whole context window")
        return super().complete(system, user, seed)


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


def _urow(pid, source, k, verdict, gold="unsure"):
    return {"pair_id": pid, "source": source, "k": k, "gold": gold, "verdict": verdict,
            "n_cited": 0, "n_faithful": 0}


def test_unsure_tables_with_overflow_and_invalid():
    from acadian_er.rq2 import unsure_by_k, unsure_summary
    rows = pd.DataFrame([
        _urow("a", "s1", 0, "match"), _urow("a", "s1", 2, "not_match"),
        _urow("b", "s1", 0, "invalid"), _urow("b", "s1", 2, "match"),
        _urow("c", "s2", 0, "overflow"), _urow("c", "s2", 2, "insufficient"),
        _urow("d", "s2", 0, "match"), _urow("d", "s2", 2, "match"),
        _urow("e", "s2", 0, "match", gold="match"),
    ])
    s = unsure_summary(rows).set_index(["source", "k"])
    assert s.loc[("all", 0), "n"] == 4 and s.loc[("all", 0), "n_overflow"] == 1
    assert s.loc[("all", 0), "n_invalid"] == 1 and s.loc[("s1", 2), "share_match"] == 0.5
    assert s.loc[("s2", 0), "n"] == 2                      # the gold-match row is not counted
    t = unsure_by_k(rows, [0, 2]).set_index("pair_id")
    assert list(unsure_by_k(rows, [0, 2]).columns) == ["pair_id", "source", "0", "2", "changes_with_k"]
    assert set(t.index) == {"a", "b", "c", "d"}
    assert t.loc["a", "changes_with_k"] and not t.loc["b", "changes_with_k"]
    assert not t.loc["c", "changes_with_k"] and not t.loc["d", "changes_with_k"]


def test_unsure_rows_not_scored():
    rows = pd.DataFrame([_urow("a", "s1", 0, "match"), _urow("b", "s1", 0, "match", gold="not_match")])
    assert verification_metrics(rows).loc[0, "n_pairs"] == 1
    g = pd.DataFrame([_urow(f"u{i}", "random_same_surname", k, "match") for i in range(3) for k in (0, 2)])
    assert paired_bootstrap(g, "headline", 0, 2, 20, 0)["n_pairs"].fillna(0).eq(0).all()


def test_unsure_outputs_written_only_when_present(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 6)
    out = _run(tiny_cfg, people, pairs)
    assert not (out / "summary_unsure.csv").exists() and "could not decide" not in (out / "report.md").read_text()
    pairs[0] = dataclasses.replace(pairs[0], label="unsure")
    out = _run(tiny_cfg, people, pairs, include_unsure=True)
    assert (out / "summary_unsure.csv").exists() and (out / "unsure_by_k.csv").exists()
    assert "could not decide" in (out / "report.md").read_text()
    assert len(pd.read_csv(out / "unsure_by_k.csv")) == 1


class Counting(FakeBackend):
    def __init__(self, die_on=None, fail_on=()):
        super().__init__()
        self.n, self.die_on, self.fail_on = 0, die_on, set(fail_on)

    def complete(self, system, user, seed=None):
        self.n += 1
        if self.n == self.die_on:
            raise KeyboardInterrupt
        if self.n in self.fail_on:
            raise ContextOverflowError("too long")
        return super().complete(system, user, seed)


def _summary(out):
    return pd.read_csv(out / "summary.csv")


def test_resume_after_interrupt(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 6)
    full = Counting()
    ref = _summary(_run(tiny_cfg, people, pairs, full))
    total = full.n
    n = 5
    with pytest.raises(KeyboardInterrupt):
        _run(tiny_cfg, people, pairs, Counting(die_on=n))
    out = tiny_cfg.run_dir / "rq2"
    assert len(_records(out)) == n - 1
    b = Counting()
    out = _run(tiny_cfg, people, pairs, b, resume=True)
    assert b.n == total - (n - 1)
    assert len(_records(out)) == total
    pd.testing.assert_frame_equal(_summary(out), ref)


def test_resume_reruns_changed_prompt_and_errors(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    _run(tiny_cfg, people, pairs, Counting(), ks=[0])
    b = Counting()
    _run(tiny_cfg, people, pairs, b, resume=True, ks=[0, 2])   # k=0 prompts unchanged, k=2 new
    assert b.n == len(pairs)
    # an overflow record is retried, the others reused
    _run(tiny_cfg, people, pairs, Counting(fail_on=[2]), ks=[0])
    out = tiny_cfg.run_dir / "rq2"
    assert sum(r["verdict"] == "overflow" for r in _records(out)) == 1
    b = Counting()
    _run(tiny_cfg, people, pairs, b, resume=True, ks=[0])
    assert b.n == 1
    assert not any(r["verdict"] == "overflow" for r in _records(out))
    assert len(_records(out)) == len(pairs)
    # a truncated last line is ignored and that record rerun
    path = out / "responses.jsonl"
    path.write_text(path.read_text()[:-20])
    b = Counting()
    _run(tiny_cfg, people, pairs, b, resume=True, ks=[0])
    assert b.n == 1 and len(_records(out)) == len(pairs)


# --- retry policy for broken replies ---------------------------------------------------------

def _recs(out):
    return pd.DataFrame(_records(out))


def test_retry_recovers_on_attempt_2(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 6)
    fake = FakeBackend(broken_first=1)
    rec = _recs(_run(tiny_cfg, people, pairs, fake))
    assert (rec["attempts"] == 2).all() and (rec["verdict_attempt1"] == "invalid").all()
    assert (rec["verdict"] != "invalid").all() and (rec["seed_used"] == 1).all()


def test_retry_gives_up_after_three_attempts(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    fake = FakeBackend(broken_first=99)
    out = _run(tiny_cfg, people, pairs, fake)
    rec = _recs(out)
    assert (rec["attempts"] == 3).all() and (rec["verdict"] == "invalid").all()
    assert (rec["seed_used"] == 2).all()
    assert set(fake.seeds_seen) == {0, 1, 2}
    s = pd.read_csv(out / "summary.csv")
    assert (s["invalid_rate"] == 1).all() and (s["first_attempt_invalid_rate"] == 1).all()
    assert (s["n_retried"] == s["n_pairs"]).all()


def test_overflow_never_retried(tiny_cfg):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 10)
    rec = _recs(_run(tiny_cfg, people, pairs, Overflowing()))
    over = rec[rec["verdict"] == "overflow"]
    assert len(over) and (over["attempts"] == 1).all()


def test_replay_never_loops(tiny_cfg, tmp_path):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    from acadian_er.config import BackendConfig
    from acadian_er.rq2 import ReplayBackend
    items = [json.loads(l) for l in (_run(tiny_cfg, people, pairs) / "responses.jsonl").read_text().splitlines()]
    path = tmp_path / "replay.jsonl"
    with open(path, "w") as f:
        for r in items:
            f.write(json.dumps({"prompt_sha1": r["prompt_sha1"], "reply": "", "attempts": 3,
                                "first_attempt_broken": True}) + "\n")
    be = ReplayBackend(BackendConfig(kind="replay", replay_path=str(path)))
    assert be.supports_retry is False
    rec = _recs(_run(tiny_cfg, people, pairs, be))
    assert (rec["verdict"] == "invalid").all() and (rec["attempts"] == 3).all()
    assert (rec["verdict_attempt1"] == "invalid").all()


def test_resume_retries_old_empty_record_but_not_a_spent_one(tiny_cfg):
    from acadian_er.experiments.rq2 import _is_error_record
    assert _is_error_record({"verdict": "invalid", "reply": ""})            # old run, no `attempts`
    assert _is_error_record({"verdict": "overflow", "reply": "", "attempts": 1})
    assert _is_error_record({"verdict": "invalid", "reply": "", "attempts": 2})
    assert not _is_error_record({"verdict": "invalid", "reply": "", "attempts": 3})
    assert not _is_error_record({"verdict": "invalid", "reply": "junk"})
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    out = _run(tiny_cfg, people, pairs)
    lines = _records(out)
    for r in lines:   # simulate an older run: empty replies, no retry fields
        r.update(verdict="invalid", reply="")
        for k in ("attempts", "verdict_attempt1", "seed_used"):
            del r[k]
    (out / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    rec = _recs(_run(tiny_cfg, people, pairs, resume=True))
    assert (rec["verdict"] != "invalid").all() and (rec["attempts"] == 1).all()


class OutOfCredit(FakeBackend):
    def complete(self, system, user, seed=None):
        raise RuntimeError("Client error '402 Payment Required'")


def test_backend_failure_recorded_and_retried_on_resume(tiny_cfg):
    from acadian_er.experiments.rq2 import _is_error_record
    assert _is_error_record({"verdict": "invalid", "reply": "", "attempts": 3, "backend_error": "x"})
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    rec = _recs(_run(tiny_cfg, people, pairs, OutOfCredit()))
    assert (rec["verdict"] == "invalid").all() and (rec["attempts"] == 3).all()
    assert rec["backend_error"].str.contains("402").all()
    rec = _recs(_run(tiny_cfg, people, pairs, resume=True))   # credit back: every prompt asked again
    assert (rec["verdict"] != "invalid").all() and (rec["attempts"] == 1).all()
    assert "backend_error" not in rec or rec["backend_error"].isna().all()


def test_metrics_retry_columns_and_old_rows():
    from acadian_er.rq2 import verification_metrics
    base = {"k": 0, "gold": "match", "n_cited": 0, "n_faithful": 0}
    df = pd.DataFrame([{**base, "verdict": "match", "verdict_attempt1": "invalid", "attempts": 2},
                       {**base, "verdict": "invalid", "verdict_attempt1": "invalid", "attempts": 3},
                       {**base, "verdict": "match", "verdict_attempt1": "match", "attempts": 1},
                       {**base, "verdict": "match", "verdict_attempt1": None, "attempts": None}])
    m = verification_metrics(df).iloc[0]
    assert m["invalid_rate"] == 0.25 and m["first_attempt_invalid_rate"] == 0.5 and m["n_retried"] == 2
    old = verification_metrics(df[["k", "gold", "n_cited", "n_faithful", "verdict"]]).iloc[0]
    assert old["first_attempt_invalid_rate"] == old["invalid_rate"] and old["n_retried"] == 0


def test_active_groups_pooled_only_with_batch2():
    from acadian_er.rq2 import active_groups
    b1 = pd.DataFrame({"source": ["shared_citation", "old_method"]})
    assert set(active_groups(b1)) == {"headline", "family_informed", "all"}
    both = pd.DataFrame({"source": ["shared_citation", "b2_same_name_year"]})
    assert set(active_groups(both)) == {"headline", "batch2", "pooled_main", "all"}


def test_resume_reparses_stored_replies(tiny_cfg):
    """Parsed fields are recomputed from the stored reply on resume (a parser fix applies to old
    replies without new calls); a stale stored n_cited is not kept."""
    people, pairs = synthetic_labelled_pairs(tiny_cfg, 4)
    out = _run(tiny_cfg, people, pairs, Counting(), ks=[0])
    path = out / "responses.jsonl"
    recs = _records(out)
    fresh = {(r["pair_id"], r["k"]): (r["verdict"], r["n_cited"], r["n_faithful"]) for r in recs}
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:   # corrupt the parsed fields, keep the reply
            f.write(json.dumps({**r, "n_cited": 99, "n_faithful": 0, "evidence": []}) + "\n")
    b = Counting()
    out = _run(tiny_cfg, people, pairs, b, resume=True, ks=[0])
    assert b.n == 0
    assert {(r["pair_id"], r["k"]): (r["verdict"], r["n_cited"], r["n_faithful"]) for r in _records(out)} == fresh
