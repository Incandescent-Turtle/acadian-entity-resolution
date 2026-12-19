"""scripts/remote_runs.py: pure parts only (no network, no kaggle CLI)."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "remote_runs", Path(__file__).resolve().parents[1] / "scripts" / "remote_runs.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


def P(i, k=0):
    return {"pair_id": f"p{i}", "k": k, "prompt_sha1": f"s{i}{k}"}


def test_shards_skip_done_and_balance():
    prompts = [P(i) for i in range(10)]
    done = {rr.rkey(prompts[0]), rr.rkey(prompts[1])}
    shards = rr.make_shards(prompts, 3, done)
    assert sum(len(s) for s in shards) == 8
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert all(rr.rkey(p) not in done for s in shards for p in s)


def test_record_status_old_format():
    assert rr.record_status({"reply": "x"}) == "ok"
    assert rr.record_status({"error": "boom"}) == "error"
    assert rr.record_status({"status": "length", "error": "x"}) == "length"
    assert rr.done_keys([{**P(1), "error": "e"}, P(2)]) == {rr.rkey(P(2))}


def test_merge_prefers_non_error_then_newest():
    a_err = {**P(1), "status": "error", "reply": "old"}
    a_ok = {**P(1), "status": "ok", "reply": "good"}
    a_err2 = {**P(1), "status": "error", "reply": "newer error"}
    b1 = {**P(2), "status": "ok", "reply": "first"}
    b2 = {**P(2), "status": "invalid", "reply": "second"}
    best = rr.merge_records([a_err, a_ok, a_err2, b1, b2])
    assert best[rr.rkey(P(1))]["reply"] == "good"
    assert best[rr.rkey(P(2))]["reply"] == "second"
    c = rr.merge_records([{**P(3), "status": "error", "reply": "e1"}, {**P(3), "status": "error", "reply": "e2"}])
    assert c[rr.rkey(P(3))]["reply"] == "e2"


def test_merge_stats():
    best = rr.merge_records([{**P(1), "status": "ok"}, {**P(2), "status": "length"},
                             {**P(3), "status": "error"}, {**P(4), "status": "invalid"}])
    expected = {rr.rkey(P(i)) for i in range(1, 6)}
    st = rr.merge_stats(best, expected)
    assert st["done"] == 3 and len(st["missing"]) == 1 and len(st["errored"]) == 1
    assert st["length_share"] == 0.25 and st["invalid_share"] == 0.25


def test_parse_status_and_owner():
    assert rr.parse_status('someone/x has status "KernelWorkerStatus.RUNNING"') == "RUNNING"
    assert rr.parse_status('a/b has status "COMPLETE"') == "COMPLETE"
    assert rr.parse_status("Traceback ...") == "UNKNOWN"
    assert rr.parse_owner("Configuration values from ~/.kaggle\n- username: alice\n- path: x") == "alice"
    assert rr.parse_owner("nothing") is None


def test_template_renders_valid_python_without_account_details():
    settings = {"model_tag": "m", "hf_repo": "r/x", "hf_file": "f.gguf", "modelfile": "M.Modelfile",
                "num_ctx": 8192, "max_minutes": 60, "num_predict": 1024, "timeout": 300, "max_error_runs": 3}
    src = rr.render_kernel_script(["s1", "s2"], settings, "data", ["seed0.jsonl"])
    ast.parse(src)
    assert "--max-minutes" in src and "--resume-from" in src and "os.remove" in src
    assert "__PAYLOAD__" not in src
    meta = rr.render_metadata("owner1", "run-0", "t", ["owner1/run-data"], "NvidiaTeslaT4")
    assert meta["id"] == "owner1/run-0" and meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"]
    assert "owner1" not in src
    json.dumps(meta)


def test_table_format():
    t = rr.format_table([["a", "RUNNING", "-", "?"]], ["shard", "status", "p", "left"])
    assert t.splitlines()[0].startswith("shard") and "RUNNING" in t
