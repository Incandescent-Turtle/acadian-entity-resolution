"""Bootstrap CIs on hand-built per-query tables (no real data)."""

import numpy as np
import pandas as pd

from acadian_er.evaluation import bootstrap_tables, write_ci_report


def _table(ranks_by_method: dict[str, list], tier="t1") -> pd.DataFrame:
    rows = []
    for m, ranks in ranks_by_method.items():
        for i, r in enumerate(ranks):
            rows.append({"method": m, "tier": tier, "query_tree": 1, "query_id": f"Q{i}",
                         "target_tree": 2, "target_id": f"T{i}", "n_candidates": 20,
                         "rank": r, "perturbation": "x"})
    return pd.DataFrame(rows)


def _data(n=60):
    rng = np.random.default_rng(3)
    good = rng.integers(1, 4, n).astype(float)
    bad = rng.integers(1, 30, n).astype(float)
    bad[:5] = np.nan                                  # misses count as 0
    return _table({"good": list(good), "bad": list(bad), "twin": list(good)})


def test_ci_contains_estimate_and_is_deterministic():
    pq = _data()
    ci, _ = bootstrap_tables(pq, [5, 10], n_resamples=300, seed=1)
    assert ((ci["lo"] <= ci["estimate"]) & (ci["estimate"] <= ci["hi"])).all()
    ci2, _ = bootstrap_tables(pq, [5, 10], n_resamples=300, seed=1)
    pd.testing.assert_frame_equal(ci, ci2)
    ci3, _ = bootstrap_tables(pq, [5, 10], n_resamples=300, seed=2)
    assert not ci["lo"].equals(ci3["lo"])


def test_estimates_match_summarise():
    from acadian_er.evaluation import summarise

    pq = _data()
    ci, _ = bootstrap_tables(pq, [5], n_resamples=50)
    s = summarise(pq, [5]).set_index(["method", "tier"])
    for (m, t, metric), e in ci.set_index(["method", "tier", "metric"])["estimate"].items():
        if t == "t1":
            assert abs(e - s.loc[(m, t), metric]) < 1e-12


def test_paired_difference_of_identical_methods_is_zero():
    _, paired = bootstrap_tables(_data(), [5], n_resamples=200,
                                 comparisons=[("good", "twin"), ("good", "bad")])
    same = paired[paired["b"] == "twin"].iloc[0]
    assert same["mrr_diff"] == same["lo"] == same["hi"] == 0 and not same["excludes_zero"]
    diff = paired[paired["b"] == "bad"].iloc[0]
    assert diff["excludes_zero"] and diff["lo"] > 0


def test_all_tier_and_report(tmp_path):
    pq = pd.concat([_data(), _data().assign(tier="t2")])
    ci, paired = bootstrap_tables(pq, [5], n_resamples=100, comparisons=[("good", "bad")])
    assert set(ci["tier"]) == {"t1", "t2", "all"} and len(paired) == 3
    path = write_ci_report(pq, tmp_path, "t", [5], 100, 0)
    assert "95% bootstrap intervals" in path.read_text()
    assert (tmp_path / "ci.csv").exists() and (tmp_path / "paired.csv").exists()
