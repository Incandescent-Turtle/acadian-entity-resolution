"""Run exported RQ2 prompts through Ollama inside a GPU notebook. Standalone: stdlib + httpx.

    python run_ollama.py --prompts prompts.jsonl --out replies.jsonl --model-tag jellyfish-8b \
        --hf-repo <repo> --hf-file <file>.gguf --modelfile Jellyfish-8B.Modelfile --install-ollama

Appends one JSON line per prompt, flushed at once: {pair_id, k, prompt_sha1, reply, reply_chars,
prompt_eval_count, eval_count, done_reason, overflow, attempts, first_attempt_broken, num_ctx,
num_predict, elapsed_s, status[, error]}. status: ok | invalid (no usable reply after the retries) |
overflow (window filled / prompt silently cut) | length (hit --num-predict) | error (timeout or
connection failure). Re-running skips every (pair_id, k, prompt_sha1) already in --out except those
whose only records are errors (retried, at most --max-error-runs error records per prompt).
Records without `status` (older runs) are done unless they carry an `error` field.
Next to --out: progress.json (every 10 prompts) and summary.json (at the end). --max-minutes stops
cleanly (exit 0) so the notebook keeps its output; SIGTERM does the same. The request body mirrors
acadian_er.rq2.backends.OllamaBackend, plus options.num_predict (a test keeps them equal).
"""

from __future__ import annotations

import argparse
import json
import signal
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx


def build_body(model: str, system: str, user: str, num_ctx: int | None, temperature: float = 0.0,
               seed: int | None = 0, json_mode: bool = True, num_predict: int | None = None) -> dict:
    options = {"temperature": temperature}
    if seed is not None:
        options["seed"] = seed
    if num_ctx:
        options["num_ctx"] = num_ctx
    if num_predict:
        options["num_predict"] = num_predict
    body = {"model": model, "stream": False, "options": options,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    if json_mode:
        body["format"] = "json"
    return body


def is_usable(reply: str) -> bool:
    """A reply is usable when it holds a JSON object with a string "verdict" (any value; the
    parser in acadian_er judges the value). Mirrors, loosely, the project parser's first step."""
    text = reply.replace("```json", "").replace("```", "")
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            if isinstance(obj, dict) and isinstance(obj.get("verdict"), str):
                return True
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return False


def install_ollama() -> None:
    if shutil.which("ollama"):
        return
    subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)


MAX_STORED_CHARS = 4000
_SERVER: list = []   # the `ollama serve` process this script started, if any


def server_up(url: str) -> bool:
    try:
        return httpx.get(url, timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def start_ollama(url: str, wait_s: int = 60) -> None:
    if server_up(url):
        return
    _SERVER[:] = [subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)]
    for _ in range(wait_s):
        if server_up(url):
            return
        time.sleep(1)
    raise SystemExit("Ollama did not start")


def reset_server(url: str, model: str, wait_s: int = 30) -> str:
    """Make sure the server is not still generating for a request the client gave up on.
    Ollama keeps generating after the client's timeout, and the next request queues behind it.
    Step 1 (cheap): unload the model (`keep_alive: 0`) and wait until /api/ps no longer lists it.
    That is not enough when a runner is mid-generation (the unload waits for it), so step 2
    (robust): kill `ollama serve` (the one we started, else any process named exactly `ollama`) which kills its
    model runner too, and start it again. The model reloads on the next request. Returns the
    method used: "unload" or "restart"."""
    def loaded() -> bool:
        try:
            ps = httpx.get(f"{url}/api/ps", timeout=5).json()
            return any(m.get("name", "").split(":")[0] == model.split(":")[0]
                       or m.get("model") == model for m in ps.get("models", []))
        except Exception:
            return True
    try:
        httpx.post(f"{url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=10)
        for _ in range(wait_s):
            if not loaded():
                return "unload"
            time.sleep(1)
    except Exception:
        pass
    if _SERVER:
        _SERVER[0].terminate()
        try:
            _SERVER[0].wait(timeout=15)
        except subprocess.TimeoutExpired:
            _SERVER[0].kill()
    subprocess.run(["pkill", "-x", "ollama"], check=False)   # exact process name: serve and runner, never this script
    time.sleep(2)
    start_ollama(url)
    return "restart"


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)


def _key(r: dict) -> tuple:
    return (r["pair_id"], r["k"], r["prompt_sha1"])


def _status(r: dict) -> str:
    """Records of older runs have no status: done unless they carry an error."""
    return r.get("status") or ("error" if r.get("error") else "ok")


def read_records(path: Path) -> list[dict]:
    recs = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                _key(r)
                recs.append(r)
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
    return recs


def latest_status(recs: list[dict]) -> dict[tuple, str]:
    """Status of each prompt's last record, except that any non-error record wins over errors."""
    st: dict[tuple, str] = {}
    for r in recs:
        s, key = _status(r), _key(r)
        if s != "error" or st.get(key, "error") == "error":
            st[key] = s
    return st


def read_done(path: Path, max_error_runs: int = 2) -> set[tuple]:
    """Prompts not to run again: any status but error, or error records at the limit."""
    recs = read_records(path)
    errors = Counter(_key(r) for r in recs if _status(r) == "error")
    return {k for k, s in latest_status(recs).items() if s != "error"} | \
           {k for k, n in errors.items() if n >= max_error_runs}


def is_garbage(reply: str) -> bool:
    """Mostly whitespace (over 80% of at least 200 characters), or one line repeated: at least 5
    non-empty lines of which the most common one makes up over half."""
    if len(reply) >= 200 and sum(c.isspace() for c in reply) > 0.8 * len(reply):
        return True
    lines = [l.strip() for l in reply.splitlines() if l.strip()]
    return len(lines) >= 5 and Counter(lines).most_common(1)[0][1] > len(lines) / 2


def ask(url: str, body: dict, timeout: float, tries: int = 3) -> dict:
    """One request. A timeout is not retried (the server is still generating; the caller resets
    it); connection errors are, up to `tries` with backoff. Returns {reply, used, eval_count,
    done_reason, error, timed_out}."""
    out = {"reply": "", "used": None, "eval_count": None, "done_reason": None, "error": None,
           "timed_out": False}
    for i in range(tries):
        try:
            r = httpx.post(f"{url}/api/chat", json=body, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            out.update(reply=data["message"]["content"], used=data.get("prompt_eval_count"),
                       eval_count=data.get("eval_count"), done_reason=data.get("done_reason"),
                       error=None)
            return out
        except httpx.TimeoutException as exc:
            out.update(error=f"{type(exc).__name__}: {exc}", timed_out=True)
            return out
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
            if i < tries - 1:
                time.sleep(2 * 2 ** i)
    return out


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--gguf-url")
    ap.add_argument("--hf-repo")
    ap.add_argument("--hf-file")
    ap.add_argument("--modelfile")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--num-predict", type=int, default=2048,
                    help="output-token cap (Ollama num_predict); a reply cut by it has status length")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--install-ollama", action="store_true")
    ap.add_argument("--skip-setup", action="store_true",
                    help="server, model and files are ready already (tests)")
    ap.add_argument("--no-json-mode", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="seconds per request; a timeout is one try, then the server is reset")
    ap.add_argument("--retry-invalid", type=int, default=2,
                    help="extra attempts for a reply that is not a JSON object with a verdict; "
                         "attempt n uses seed n-1 (0 is the first attempt's seed)")
    ap.add_argument("--first-seed", type=int, default=0,
                    help="seed of the first attempt (attempt n uses first_seed + n - 1); 1 for a "
                         "second pass over replies whose seed-0 attempt was broken")
    ap.add_argument("--max-error-runs", type=int, default=2,
                    help="error records allowed per prompt before it is skipped on resume")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop cleanly (exit 0) after the prompt running when this is reached")
    ap.add_argument("--resume-from", nargs="+", default=[],
                    help="earlier replies files: their records are copied into --out first")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    url = a.ollama_url.rstrip("/")

    if not a.skip_setup:
        if a.install_ollama:
            install_ollama()
        start_ollama(url)
        gguf = a.gguf_url or (f"https://huggingface.co/{a.hf_repo}/resolve/main/{a.hf_file}"
                              if a.hf_repo and a.hf_file else None)
        if gguf:
            dest = Path(a.hf_file or gguf.rsplit("/", 1)[-1])
            print(f"downloading {gguf} -> {dest}", flush=True)
            download(gguf, dest)
        if a.modelfile:
            mf = Path(a.modelfile)
            # the Modelfile's FROM ./<file> is resolved relative to the Modelfile
            subprocess.run(["ollama", "create", a.model_tag, "-f", str(mf)], check=True,
                           cwd=str(mf.resolve().parent))

    prompts = [json.loads(l) for l in Path(a.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress_path, summary_path = out.parent / "progress.json", out.parent / "summary.json"

    if a.resume_from:   # seed the output with the records of earlier runs (not already in it)
        have = set(out.read_text(encoding="utf-8").splitlines()) if out.exists() else set()
        with open(out, "a", encoding="utf-8") as f:
            for src in a.resume_from:
                for line in Path(src).read_text(encoding="utf-8").splitlines():
                    if line.strip() and line not in have:
                        f.write(line + "\n")
                        have.add(line)

    recs = read_records(out)
    done = read_done(out, a.max_error_runs)
    status = latest_status(recs)           # prompt key -> status of its last record
    n_err_before = Counter(_key(r) for r in recs if _status(r) == "error")
    todo = [p for p in prompts if (p["pair_id"], p["k"], p["prompt_sha1"]) not in done]
    skipped = [k for k in done if status.get(k, "error") == "error"]
    print(f"{len(prompts)} prompts, {len(done)} already done, {len(todo)} to run"
          f"{f', {len(skipped)} skipped after {a.max_error_runs} error runs' if skipped else ''}",
          flush=True)

    stop = {"signal": False}
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("signal", True))
    except ValueError:   # not the main thread
        pass

    total, t0 = len(prompts), time.time()
    last_error: dict | None = None
    processed = 0

    def counts() -> dict:
        c = Counter(status.get(k, "pending") for k in
                    ((p["pair_id"], p["k"], p["prompt_sha1"]) for p in prompts))
        return {s: c.get(s, 0) for s in ("ok", "invalid", "length", "overflow", "error")}

    def snapshot(**extra) -> dict:
        c = counts()
        el = time.time() - t0
        return {"done": sum(v for s, v in c.items() if s != "error"), "total": total, **c,
                "skipped_errors": len(skipped), "elapsed_s": round(el, 1),
                "rate_s_per_prompt": round(el / processed, 2) if processed else None,
                "last_error": last_error, "timestamp": _now(), **extra}

    def report() -> None:
        s = snapshot()
        print(f"PROGRESS done={s['done']} total={s['total']} ok={s['ok']} invalid={s['invalid']} "
              f"length={s['length']} overflow={s['overflow']} error={s['error']} "
              f"elapsed_s={s['elapsed_s']} rate_s_per_prompt={s['rate_s_per_prompt']}", flush=True)
        _write_json(progress_path, s)

    stopped_by = "done"
    with open(out, "a", encoding="utf-8") as f:
        for p in todo:
            if stop["signal"]:
                stopped_by = "signal"
                break
            if a.max_minutes is not None and time.time() - t0 >= a.max_minutes * 60:
                stopped_by = "budget"
                break
            key = (p["pair_id"], p["k"], p["prompt_sha1"])
            t_p = time.time()
            attempts, first_broken = 0, False
            while True:
                attempts += 1
                body = build_body(a.model_tag, p["system"], p["user"], a.num_ctx,
                                  json_mode=not a.no_json_mode, seed=a.first_seed + attempts - 1,
                                  num_predict=a.num_predict)
                res = ask(url, body, a.timeout)
                reply, used = res["reply"], res["used"]
                if res["error"]:   # timeout or connection failure: no retry with another seed
                    st = "error"
                    break
                # a filled window, or far fewer tokens read than the prompt's length (Ollama can cut
                # a long prompt to about half the window silently); same rule as rq2/backends.py
                n_chars = len(p["system"]) + len(p["user"])
                overflow = bool(a.num_ctx and used is not None
                                and (used >= a.num_ctx or used < 0.2 * n_chars))
                capped = res["done_reason"] == "length"
                garbage = is_garbage(reply)
                broken = not overflow and (capped or garbage or not is_usable(reply))
                if attempts == 1:
                    first_broken = broken
                st = ("overflow" if overflow else "length" if capped else
                      "invalid" if broken else "ok")
                if not broken or attempts > a.retry_invalid:
                    break
            if st == "error":
                overflow = False
                last_error = {"pair_id": p["pair_id"], "k": p["k"], "error": res["error"],
                              "timestamp": _now()}
            rec = {"pair_id": p["pair_id"], "k": p["k"], "prompt_sha1": p["prompt_sha1"],
                   "reply": reply[:MAX_STORED_CHARS], "reply_chars": len(reply),
                   "prompt_eval_count": used, "eval_count": res["eval_count"],
                   "done_reason": res["done_reason"], "overflow": overflow,
                   "attempts": attempts, "first_attempt_broken": first_broken,
                   "num_ctx": a.num_ctx, "num_predict": a.num_predict,
                   "elapsed_s": round(time.time() - t_p, 2), "status": st}
            if st == "error":
                rec["error"] = res["error"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if st == "error":
                n_err_before[key] += 1
                if n_err_before[key] >= a.max_error_runs:
                    skipped.append(key)
                if status.get(key) is None:
                    status[key] = "error"
            else:
                status[key] = st
            processed += 1
            if res["timed_out"]:
                try:
                    how = reset_server(url, a.model_tag)
                    print(f"timeout on {p['pair_id']} k={p['k']}: server reset ({how})", flush=True)
                except BaseException as exc:   # keep going; the next request will fail visibly
                    print(f"server reset failed: {exc}", flush=True)
            if processed % 10 == 0:
                report()
    report()
    summary = snapshot(finished=stopped_by == "done", stopped_by=stopped_by)
    _write_json(summary_path, summary)
    print(f"finished={summary['finished']} stopped_by={stopped_by}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
