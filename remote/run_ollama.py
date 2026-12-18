"""Run exported RQ2 prompts through Ollama inside a GPU notebook. Standalone: stdlib + httpx.

    python run_ollama.py --prompts prompts.jsonl --out replies.jsonl --model-tag jellyfish-8b \
        --hf-repo <repo> --hf-file <file>.gguf --modelfile Jellyfish-8B.Modelfile --install-ollama

Appends one JSON line per prompt: {pair_id, k, prompt_sha1, reply, prompt_eval_count, overflow
[, error]}. Re-running skips (pair_id, k, prompt_sha1) already in --out. The request body mirrors
acadian_er.rq2.backends.OllamaBackend (a test keeps them equal).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import httpx


def build_body(model: str, system: str, user: str, num_ctx: int | None, temperature: float = 0.0,
               seed: int | None = 0, json_mode: bool = True) -> dict:
    options = {"temperature": temperature}
    if seed is not None:
        options["seed"] = seed
    if num_ctx:
        options["num_ctx"] = num_ctx
    body = {"model": model, "stream": False, "options": options,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    if json_mode:
        body["format"] = "json"
    return body


def install_ollama() -> None:
    if shutil.which("ollama"):
        return
    subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)


def start_ollama(url: str, wait_s: int = 60) -> None:
    def up() -> bool:
        try:
            return httpx.get(url, timeout=2).status_code == 200
        except httpx.HTTPError:
            return False
    if up():
        return
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(wait_s):
        if up():
            return
        time.sleep(1)
    raise SystemExit("Ollama did not start")


def download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)


def read_done(path: Path) -> set[tuple]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add((r["pair_id"], r["k"], r["prompt_sha1"]))
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def ask(url: str, body: dict, timeout: float, tries: int = 3) -> tuple[str, int | None, str | None]:
    err = None
    for _ in range(tries):
        try:
            r = httpx.post(f"{url}/api/chat", json=body, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            return data["message"]["content"], data.get("prompt_eval_count"), None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(2)
    return "", None, err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--gguf-url")
    ap.add_argument("--hf-repo")
    ap.add_argument("--hf-file")
    ap.add_argument("--modelfile")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--install-ollama", action="store_true")
    ap.add_argument("--no-json-mode", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args()
    url = a.ollama_url.rstrip("/")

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
    done = read_done(out)
    todo = [p for p in prompts if (p["pair_id"], p["k"], p["prompt_sha1"]) not in done]
    print(f"{len(prompts)} prompts, {len(done)} already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            body = build_body(a.model_tag, p["system"], p["user"], a.num_ctx,
                              json_mode=not a.no_json_mode)
            reply, used, err = ask(url, body, a.timeout)
            rec = {"pair_id": p["pair_id"], "k": p["k"], "prompt_sha1": p["prompt_sha1"],
                   "reply": reply, "prompt_eval_count": used,
                   "overflow": bool(a.num_ctx and used is not None and used >= a.num_ctx)}
            if err:
                rec["error"] = err
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done, {time.time() - t0:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    sys.exit(main())
