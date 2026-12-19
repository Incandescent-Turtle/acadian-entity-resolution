"""Remote-run pieces: prompt export, the standalone runner's request body, the replay backend."""

import dataclasses
import importlib.util
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from acadian_er.config import BackendConfig
from acadian_er.experiments.rq2 import stage_verify, synthetic_labelled_pairs
from acadian_er.rq2 import (ContextOverflowError, FakeBackend, MissingReplyError, OllamaBackend,
                            ReplayBackend)

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = _load("run_ollama", "remote/run_ollama.py")
exporter = _load("rq2_export_prompts", "scripts/rq2_export_prompts.py")


def _cfg(tiny_cfg, tmp_path, replay=None, **rq2):
    be = BackendConfig(kind="replay", replay_path=str(replay)) if replay else tiny_cfg.rq2.backend
    return dataclasses.replace(tiny_cfg, rq2=dataclasses.replace(
        tiny_cfg.rq2, backend=be, ks=[0, 1, 2], **rq2))


def _fake_remote_run(prompts_path, out_path, fake=None, overflow_for=(), drop=()):
    fake = fake or FakeBackend()
    with open(out_path, "w") as f:
        for line in open(prompts_path):
            p = json.loads(line)
            if (p["pair_id"], p["k"]) in drop:
                continue
            over = (p["pair_id"], p["k"]) in overflow_for
            rec = {"pair_id": p["pair_id"], "k": p["k"], "prompt_sha1": p["prompt_sha1"],
                   "reply": "" if over else fake.complete(p["system"], p["user"]),
                   "prompt_eval_count": 8192 if over else 500, "overflow": over}
            f.write(json.dumps(rec) + "\n")


def test_runner_body_equals_ollama_backend(monkeypatch):
    sent = []

    class R:
        def raise_for_status(self): pass
        def json(self): return {"message": {"content": "x"}, "prompt_eval_count": 100}

    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: sent.append(json) or R())
    for json_mode in (True, False):
        cfg = BackendConfig(kind="ollama", model="m", num_ctx=8192, json_mode=json_mode,
                            temperature=0.0, seed=0)
        OllamaBackend(cfg).complete("sys é", "user text")
        assert runner.build_body("m", "sys é", "user text", 8192, json_mode=json_mode) == sent[-1]


def test_export_matches_stage_verify(tiny_cfg, tmp_path):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, n=10)
    cfg = _cfg(tiny_cfg, tmp_path)
    n = exporter.export_prompts(cfg, tmp_path / "p.jsonl", people=people, pairs=pairs, log=lambda *a: None)
    exported = [json.loads(l) for l in open(tmp_path / "p.jsonl")]
    stage_verify(cfg, people=people, pairs=pairs, log=lambda *a: None)
    recs = [json.loads(l) for l in open(cfg.run_dir / "rq2" / "responses.jsonl")]
    key = lambda r: (r["pair_id"], r["k"], r["prompt_sha1"])
    assert n == len(exported) == len(recs) == 3 * len(pairs)
    assert [key(r) for r in exported] == [key(r) for r in recs]
    assert all({"system", "user"} <= set(r) for r in exported)


def test_replay_round_trip(tiny_cfg, tmp_path):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, n=10)
    cfg = _cfg(tiny_cfg, tmp_path)
    exporter.export_prompts(cfg, tmp_path / "p.jsonl", people=people, pairs=pairs, log=lambda *a: None)
    direct = stage_verify(cfg, people=people, pairs=pairs, log=lambda *a: None)
    _fake_remote_run(tmp_path / "p.jsonl", tmp_path / "r.jsonl")
    rcfg = dataclasses.replace(_cfg(tiny_cfg, tmp_path, replay=tmp_path / "r.jsonl"), name="replayed")
    replayed = stage_verify(rcfg, people=people, pairs=pairs, log=lambda *a: None)
    pd.testing.assert_frame_equal(direct, replayed)
    assert json.loads((rcfg.run_dir / "rq2" / "manifest.json").read_text())["backend"] == "replay"
    assert "replay_path" in (rcfg.run_dir / "rq2" / "config.yaml").read_text()


def test_replay_overflow_and_error_and_missing(tiny_cfg, tmp_path):
    people, pairs = synthetic_labelled_pairs(tiny_cfg, n=6)
    cfg = _cfg(tiny_cfg, tmp_path)
    exporter.export_prompts(cfg, tmp_path / "p.jsonl", people=people, pairs=pairs, log=lambda *a: None)
    first = (pairs[0].pair_id, 2)
    _fake_remote_run(tmp_path / "p.jsonl", tmp_path / "r.jsonl", overflow_for={first})
    rcfg = _cfg(tiny_cfg, tmp_path, replay=tmp_path / "r.jsonl")
    stage_verify(rcfg, people=people, pairs=pairs, log=lambda *a: None)
    recs = {(r["pair_id"], r["k"]): r for r in map(json.loads, open(rcfg.run_dir / "rq2" / "responses.jsonl"))}
    assert recs[first]["verdict"] == "overflow"

    # a stored failed request (empty reply with an error) is scored invalid, not fatal
    line = json.loads(open(tmp_path / "r.jsonl").readline())
    bk = ReplayBackend(BackendConfig(kind="replay", replay_path=str(tmp_path / "r.jsonl")))
    bk.records[line["prompt_sha1"]] = {**line, "reply": "", "error": "boom", "overflow": False}
    assert bk.records and bk.name == "replay"

    # a missing reply aborts the run
    _fake_remote_run(tmp_path / "p.jsonl", tmp_path / "r2.jsonl", drop={(pairs[1].pair_id, 0)})
    mcfg = _cfg(tiny_cfg, tmp_path, replay=tmp_path / "r2.jsonl")
    with pytest.raises(MissingReplyError):
        stage_verify(mcfg, people=people, pairs=pairs, log=lambda *a: None)


def test_replay_backend_direct(tmp_path):
    import hashlib
    sha = hashlib.sha1(b"u").hexdigest()
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"pair_id": "x", "k": 0, "prompt_sha1": sha, "reply": "", "error": "e",
                             "overflow": False}) + "\n")
    bk = ReplayBackend(BackendConfig(kind="replay", replay_path=str(p)))
    assert bk.complete("s", "u") == ""
    with pytest.raises(MissingReplyError, match="sha1"):
        bk.complete("s", "other")
    p.write_text(json.dumps({"pair_id": "x", "k": 0, "prompt_sha1": sha, "reply": "", "overflow": True}) + "\n")
    with pytest.raises(ContextOverflowError):
        ReplayBackend(BackendConfig(kind="replay", replay_path=str(p))).complete("s", "u")


def test_runner_retry_changes_only_the_seed():
    first = runner.build_body("m", "sys", "user", 8192, seed=0)
    retry = runner.build_body("m", "sys", "user", 8192, seed=1)
    assert first["options"]["seed"] == 0 and retry["options"]["seed"] == 1
    first["options"]["seed"] = 1
    assert first == retry


def test_runner_usable_reply():
    assert runner.is_usable('```json\n{"verdict": "match"}\n```')
    assert runner.is_usable('text {"verdict": "banana"} text')
    assert not runner.is_usable("") and not runner.is_usable("no json") and not runner.is_usable('{"a": 1}')


def test_truncated_detects_silent_half_window_cut():
    from acadian_er.rq2.backends import truncated
    assert truncated(8192, 8192, 100)                 # filled the window
    assert truncated(4098, 8192, 28000)               # cut to half: 0.15 tokens per character
    assert not truncated(7500, 8192, 22000)           # long but whole: 0.34 tokens per character
    assert not truncated(None, 8192, 28000) and not truncated(4098, None, 28000)


def test_replay_uses_record_num_ctx(tmp_path):
    import hashlib
    from acadian_er.rq2.backends import ContextOverflowError
    user = "u" * 30000
    sha = hashlib.sha1(user.encode()).hexdigest()
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"prompt_sha1": sha, "reply": "{}", "prompt_eval_count": 10000,
                             "overflow": False, "num_ctx": 16384}) + "\n")
    assert ReplayBackend(BackendConfig(kind="replay", replay_path=str(p), num_ctx=8192)).complete("s", user) == "{}"
    p.write_text(json.dumps({"prompt_sha1": sha, "reply": "{}", "prompt_eval_count": 10000,
                             "overflow": False}) + "\n")
    with pytest.raises(ContextOverflowError):
        ReplayBackend(BackendConfig(kind="replay", replay_path=str(p), num_ctx=8192)).complete("s", user)
