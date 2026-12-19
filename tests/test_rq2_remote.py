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


# ---- remote runner: caps, timeouts, resume, budget, progress, garbage guard, replay statuses ----

GOOD = '{"verdict": "match", "evidence": [], "rationale": "x"}'


class FakeOllama:
    """Stands in for httpx.post to /api/chat. `script` maps a prompt's user text to a list of
    responses, one per call: a str reply, ("length", text), or an exception instance."""

    def __init__(self, script=None, default=GOOD):
        self.script, self.default, self.calls, self.bodies = script or {}, default, [], []

    def post(self, url, json=None, timeout=None):
        user = json["messages"][1]["content"]
        self.calls.append(user)
        self.bodies.append(json)
        queue = self.script.get(user)
        item = queue.pop(0) if queue else self.default
        if isinstance(item, Exception):
            raise item
        reason = "stop"
        if isinstance(item, tuple):
            reason, item = item
        data = {"message": {"content": item}, "prompt_eval_count": 500, "eval_count": 7,
                "done_reason": reason}

        class R:
            def raise_for_status(self): pass
            def json(self): return data
        return R()


def _prompts(tmp_path, n=3):
    path = tmp_path / "p.jsonl"
    rows = [{"pair_id": f"p{i}", "k": 0, "prompt_sha1": f"sha{i}", "system": "s" * 100,
             "user": f"user{i} " + "u" * 900} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, rows


def _run(tmp_path, monkeypatch, fake, *extra, resets=None):
    monkeypatch.setattr(httpx, "post", fake.post)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    resets = resets if resets is not None else []
    monkeypatch.setattr(runner, "reset_server", lambda url, model: resets.append(model) or "unload")
    out = tmp_path / "out" / "r.jsonl"
    code = runner.main(["--prompts", str(tmp_path / "p.jsonl"), "--out", str(out), "--model-tag", "m",
                        "--skip-setup", *extra])
    recs = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
    return code, recs, out


def test_runner_num_predict_cap_sets_status_length(tmp_path, monkeypatch):
    _, rows = _prompts(tmp_path, 1)
    fake = FakeOllama({rows[0]["user"]: [("length", '{"verdict": "ma')] * 5})
    code, recs, _ = _run(tmp_path, monkeypatch, fake, "--num-predict", "50")
    assert code == 0 and recs[0]["status"] == "length" and recs[0]["done_reason"] == "length"
    assert recs[0]["attempts"] == 3 and recs[0]["first_attempt_broken"]   # normal retry rule only
    assert recs[0]["eval_count"] == 7 and recs[0]["num_predict"] == 50
    assert all(b["options"]["num_predict"] == 50 for b in fake.bodies)


def test_runner_body_has_default_num_predict(tmp_path, monkeypatch):
    _prompts(tmp_path, 1)
    fake = FakeOllama()
    _, recs, _ = _run(tmp_path, monkeypatch, fake)
    assert fake.bodies[0]["options"]["num_predict"] == 2048 and recs[0]["status"] == "ok"
    assert runner.build_body("m", "s", "u", 8192, num_predict=1024)["options"]["num_predict"] == 1024
    assert "num_predict" not in runner.build_body("m", "s", "u", 8192)["options"]


def test_runner_timeout_is_one_try_then_server_reset(tmp_path, monkeypatch):
    _, rows = _prompts(tmp_path, 2)
    fake = FakeOllama({rows[0]["user"]: [httpx.ReadTimeout("slow")]})
    resets = []
    code, recs, out = _run(tmp_path, monkeypatch, fake, resets=resets)
    assert code == 0 and fake.calls.count(rows[0]["user"]) == 1
    assert recs[0]["status"] == "error" and "ReadTimeout" in recs[0]["error"] and recs[0]["attempts"] == 1
    assert resets == ["m"] and recs[1]["status"] == "ok"
    assert json.loads((out.parent / "progress.json").read_text())["last_error"]["pair_id"] == "p0"


def test_runner_connection_errors_retried_three_times(tmp_path, monkeypatch):
    _, rows = _prompts(tmp_path, 1)
    fake = FakeOllama({rows[0]["user"]: [httpx.ConnectError("x")] * 3})
    _, recs, _ = _run(tmp_path, monkeypatch, fake)
    assert len(fake.calls) == 3 and recs[0]["status"] == "error"


def test_runner_resume_retries_errors_up_to_limit(tmp_path, monkeypatch):
    _, rows = _prompts(tmp_path, 2)
    err = lambda: FakeOllama({rows[0]["user"]: [httpx.ReadTimeout("t")]})
    _, recs, out = _run(tmp_path, monkeypatch, err())              # run 1: p0 errors
    assert [r["status"] for r in recs] == ["error", "ok"]
    fake = err()
    _, recs, _ = _run(tmp_path, monkeypatch, fake)                 # run 2: only p0 retried
    assert fake.calls == [rows[0]["user"]] and len(recs) == 3
    fake = err()
    _, recs, _ = _run(tmp_path, monkeypatch, fake)                 # run 3: limit of 2 reached
    assert fake.calls == [] and len(recs) == 3
    summary = json.loads((out.parent / "summary.json").read_text())
    assert summary["skipped_errors"] == 1 and summary["error"] == 1 and summary["finished"] is True
    fake = FakeOllama()                                            # a higher limit retries again
    _, recs, _ = _run(tmp_path, monkeypatch, fake, "--max-error-runs", "3")
    assert len(fake.calls) == 1 and recs[-1]["status"] == "ok"


def test_runner_read_done_old_records_and_errors(tmp_path):
    p = tmp_path / "r.jsonl"
    recs = [{"pair_id": "a", "k": 0, "prompt_sha1": "1", "reply": "x"},               # old, done
            {"pair_id": "b", "k": 0, "prompt_sha1": "2", "reply": "", "error": "e"},  # old error
            {"pair_id": "c", "k": 0, "prompt_sha1": "3", "status": "length"},
            {"pair_id": "d", "k": 0, "prompt_sha1": "4", "status": "error"}]
    p.write_text("".join(json.dumps(r) + "\n" for r in recs) + "not json\n")
    assert runner.read_done(p) == {("a", 0, "1"), ("c", 0, "3")}
    assert runner.read_done(p, max_error_runs=1) == {("a", 0, "1"), ("b", 0, "2"), ("c", 0, "3"), ("d", 0, "4")}


def test_runner_time_budget_stops_cleanly(tmp_path, monkeypatch):
    _prompts(tmp_path, 4)
    clock = iter(range(0, 10000, 100))
    monkeypatch.setattr(runner.time, "time", lambda: next(clock))
    code, recs, out = _run(tmp_path, monkeypatch, FakeOllama(), "--max-minutes", "3")
    summary = json.loads((out.parent / "summary.json").read_text())
    assert code == 0 and 0 < len(recs) < 4
    assert summary["finished"] is False and summary["stopped_by"] == "budget"
    assert summary["done"] == len(recs) and summary["total"] == 4


def test_runner_progress_and_summary_contents(tmp_path, monkeypatch, capsys):
    _prompts(tmp_path, 10)
    code, recs, out = _run(tmp_path, monkeypatch, FakeOllama())
    text = capsys.readouterr().out
    assert "PROGRESS done=10 total=10 ok=10 invalid=0 length=0 overflow=0 error=0" in text
    prog = json.loads((out.parent / "progress.json").read_text())
    assert prog["done"] == 10 and prog["ok"] == 10 and prog["last_error"] is None and prog["timestamp"]
    s = json.loads((out.parent / "summary.json").read_text())
    assert s["finished"] is True and s["stopped_by"] == "done" and s["total"] == 10
    assert set(recs[0]) >= {"pair_id", "k", "prompt_sha1", "reply", "prompt_eval_count", "eval_count",
                            "done_reason", "overflow", "attempts", "first_attempt_broken", "num_ctx",
                            "num_predict", "elapsed_s", "status"}


def test_runner_garbage_guard(tmp_path, monkeypatch):
    assert runner.is_garbage("\n" * 300) and runner.is_garbage("\n".join(["loop"] * 8 + ["a", "b"]))
    assert runner.is_garbage(" " * 500 + GOOD)
    assert not runner.is_garbage(GOOD) and not runner.is_garbage("a\nb\nc\nd\ne\nf")
    _, rows = _prompts(tmp_path, 1)
    junk = GOOD + "\n" + "\n".join(["same line"] * 2000)
    fake = FakeOllama({rows[0]["user"]: [junk] * 3})
    _, recs, _ = _run(tmp_path, monkeypatch, fake)
    r = recs[0]
    assert r["status"] == "invalid" and r["attempts"] == 3
    assert len(r["reply"]) == 4000 and r["reply_chars"] == len(junk)


def test_runner_resume_from_copies_records(tmp_path, monkeypatch):
    _, rows = _prompts(tmp_path, 2)
    prev = tmp_path / "prev.jsonl"
    prev.write_text(json.dumps({"pair_id": "p0", "k": 0, "prompt_sha1": "sha0", "reply": GOOD,
                                "status": "ok"}) + "\n")
    fake = FakeOllama()
    monkeypatch.setattr(httpx, "post", fake.post)
    _, recs, _ = _run(tmp_path, monkeypatch, fake, "--resume-from", str(prev))
    assert len(recs) == 2 and fake.calls == [rows[1]["user"]]


def test_replay_statuses(tmp_path):
    import hashlib
    from acadian_er.experiments.rq2 import parse_response  # noqa: F401
    sha = lambda u: hashlib.sha1(u.encode()).hexdigest()
    recs = [{"prompt_sha1": sha("e"), "reply": "", "status": "error", "error": "ReadTimeout"},
            {"prompt_sha1": sha("l"), "reply": GOOD, "status": "length", "overflow": False},
            {"prompt_sha1": sha("o"), "reply": "", "status": "overflow", "overflow": True},
            {"prompt_sha1": sha("k"), "reply": GOOD, "status": "ok", "overflow": False},
            {"prompt_sha1": sha("i"), "reply": "junk", "status": "invalid", "overflow": False}]
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    bk = ReplayBackend(BackendConfig(kind="replay", replay_path=str(p)))
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        bk.complete("s", "e")
    assert bk.complete("s", "l") == ""
    with pytest.raises(ContextOverflowError):
        bk.complete("s", "o")
    assert bk.complete("s", "k") == GOOD and bk.complete("s", "i") == "junk"
