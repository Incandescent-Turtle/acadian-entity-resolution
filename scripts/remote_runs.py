"""Manage RQ2 model runs on remote Kaggle GPU notebooks: plan, status, fetch, merge, resume, watch.

    uv run python scripts/remote_runs.py plan --prompts data/rq2/remote/prompts.jsonl --shards 3 \
        --name b2-jf --model-tag jellyfish-8b --hf-repo mradermacher/Jellyfish-8B-GGUF \
        --hf-file Jellyfish-8B.Q4_K_M.gguf --modelfile data/rq2/remote/Jellyfish-8B.Modelfile
    uv run python scripts/remote_runs.py status b2-jf
    uv run python scripts/remote_runs.py fetch b2-jf
    uv run python scripts/remote_runs.py merge b2-jf --out data/rq2/remote/b2_jf_replies.jsonl
    uv run python scripts/remote_runs.py resume b2-jf        # next round; prints the push commands
    nohup uv run python scripts/remote_runs.py watch b2-jf --every 600 > watch.log 2>&1 &

Everything lives in data/rq2/remote/runs/<run>/ (gitignored). The pure functions (sharding, merge,
status parsing, template rendering) need no network; only `kaggle` subprocess calls do. This tool
never pushes or versions anything: `plan` and `resume` print the commands for you to run.
The Kaggle owner is read at runtime (KAGGLE_USERNAME or `kaggle config view`), never stored in code.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "rq2" / "remote" / "runs"
RUNNER = ROOT / "remote" / "run_ollama.py"
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED", "CANCELLED"}
DEFAULTS = {"model_tag": None, "hf_repo": None, "hf_file": None, "modelfile": None, "num_ctx": 8192,
            "max_minutes": 180, "num_predict": 2048, "timeout": 300, "max_error_runs": 2,
            "machine_shape": "NvidiaTeslaT4"}


# ---------------------------------------------------------------- pure helpers

def rkey(rec: dict) -> tuple:
    return (rec.get("pair_id"), rec.get("k"), rec.get("prompt_sha1"))


def record_status(rec: dict) -> str:
    """New-format records carry `status`; old ones are ok unless they have `error`."""
    if rec.get("status"):
        return rec["status"]
    return "error" if rec.get("error") else "ok"


def read_jsonl(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off by a cancelled notebook
    return out


def done_keys(records: list[dict]) -> set[tuple]:
    return {rkey(r) for r in records if record_status(r) != "error"}


def make_shards(prompts: list[dict], n: int, done: set[tuple] = frozenset()) -> list[list[dict]]:
    """Round-robin the not-done prompts into n shards (keeps long k=2 prompts spread evenly)."""
    todo = [p for p in prompts if rkey(p) not in done]
    shards = [[] for _ in range(max(1, n))]
    for i, p in enumerate(todo):
        shards[i % len(shards)].append(p)
    return [s for s in shards if s] or [[]]


def merge_records(sequence: list[dict]) -> dict[tuple, dict]:
    """One record per key. A non-error record beats an error one; among equals the later one wins
    (`sequence` is ordered oldest to newest)."""
    best: dict[tuple, dict] = {}
    for rec in sequence:
        key = rkey(rec)
        old = best.get(key)
        if old is None or not (record_status(rec) == "error" and record_status(old) != "error"):
            best[key] = rec
    return best


def merge_stats(best: dict[tuple, dict], expected: set[tuple]) -> dict:
    counts: dict[str, int] = {}
    for r in best.values():
        s = record_status(r)
        counts[s] = counts.get(s, 0) + 1
    got = {k for k, r in best.items() if record_status(r) != "error"}
    errored = {k for k, r in best.items() if record_status(r) == "error"} & expected
    missing = expected - set(best)
    n = len(best) or 1
    return {"counts": counts, "missing": sorted(missing, key=str), "errored": sorted(errored, key=str),
            "done": len(got & expected) if expected else len(got),
            "length_share": counts.get("length", 0) / n, "invalid_share": counts.get("invalid", 0) / n}


STATUS_RE = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"')


def parse_status(text: str) -> str:
    m = STATUS_RE.search(text)
    return m.group(1).upper() if m else "UNKNOWN"


def parse_owner(config_view: str) -> str | None:
    m = re.search(r"^\s*-?\s*username:\s*(\S+)", config_view, re.M)
    return m.group(1) if m else None


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", s.lower()).strip("-")


def render_kernel_script(shas: list[str], settings: dict, data_slug: str, seed_names: list[str]) -> str:
    """The notebook script for one shard. Selects its prompts by sha from the dataset's prompts.jsonl."""
    payload = {"shas": shas, "settings": settings, "seeds": seed_names}
    return KERNEL_TEMPLATE.replace("__PAYLOAD__", json.dumps(payload))


def render_metadata(owner: str, slug: str, title: str, dataset_ids: list[str], machine_shape: str) -> dict:
    return {"id": f"{owner}/{slug}", "title": title, "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": dataset_ids, "kernel_sources": [],
            "competition_sources": [], "machine_shape": machine_shape}


KERNEL_TEMPLATE = '''"""Kaggle GPU notebook (generated by scripts/remote_runs.py): one shard of RQ2 prompts via Ollama."""
import glob, json, os, shutil, subprocess, sys

P = json.loads(r"""__PAYLOAD__""")
S = P["settings"]
os.chdir("/kaggle/working")
runner = glob.glob("/kaggle/input/**/run_ollama.py", recursive=True)[0]
data = os.path.dirname(runner)
for name in ("run_ollama.py", os.path.basename(S["modelfile"])):
    shutil.copy(os.path.join(data, name), name)
shas = set(P["shas"])
lines = [l for l in open(os.path.join(data, "prompts.jsonl")).read().splitlines()
         if l.strip() and json.loads(l)["prompt_sha1"] in shas]
open("prompts.jsonl", "w").write("\\n".join(lines) + "\\n")
print(len(lines), "prompts in this shard (expected", len(shas), ")", flush=True)
subprocess.run("nvidia-smi -L; apt-get update -qq && apt-get install -y -qq zstd pciutils", shell=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "httpx"], check=False)
cmd = [sys.executable, "run_ollama.py", "--prompts", "prompts.jsonl", "--out", "replies.jsonl",
       "--model-tag", S["model_tag"], "--modelfile", os.path.basename(S["modelfile"]),
       "--num-ctx", str(S["num_ctx"]), "--num-predict", str(S["num_predict"]),
       "--timeout", str(S["timeout"]), "--max-minutes", str(S["max_minutes"]),
       "--max-error-runs", str(S["max_error_runs"]), "--install-ollama"]
if S.get("hf_repo"):
    cmd += ["--hf-repo", S["hf_repo"], "--hf-file", S["hf_file"]]
seeds = [os.path.join(data, "seed", n) for n in P["seeds"]]
if seeds:
    cmd += ["--resume-from"] + seeds
try:
    subprocess.run(cmd, check=False)
finally:
    # only the replies (and progress/summary) may stay in the output; prompts hold real names
    for name in glob.glob("*.gguf") + ["prompts.jsonl", "run_ollama.py", os.path.basename(S["modelfile"])]:
        if os.path.exists(name):
            os.remove(name)
'''


# ---------------------------------------------------------------- kaggle + files

def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, check=check)


def get_owner() -> str:
    owner = os.environ.get("KAGGLE_USERNAME")
    if owner:
        return owner
    owner = parse_owner(kaggle("config", "view", check=False).stdout)
    if not owner:
        sys.exit("cannot find the Kaggle username: set KAGGLE_USERNAME or run `kaggle config view`")
    return owner


def run_dir(name: str) -> Path:
    return RUNS_DIR / name


def load_manifest(name: str) -> dict:
    p = run_dir(name) / "manifest.json"
    if not p.exists():
        sys.exit(f"no run {name!r} ({p})")
    return json.loads(p.read_text())


def save_manifest(name: str, m: dict) -> None:
    (run_dir(name) / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_round(name: str, m: dict, rnd: int, shards: list[list[dict]], owner: str,
                prompts_path: Path, seed_files: list[Path]) -> list[str]:
    """Create dataset + kernel folders for round `rnd`; return the commands to run by hand."""
    rd = run_dir(name)
    data_slug = f"{slugify(name)}-data"
    ds = rd / "dataset"
    (ds / "seed").mkdir(parents=True, exist_ok=True)
    for old in (ds / "seed").glob("*.jsonl"):
        old.unlink()
    shutil.copy(prompts_path, ds / "prompts.jsonl")
    shutil.copy(RUNNER, ds / "run_ollama.py")
    shutil.copy(m["settings"]["modelfile_src"], ds / Path(m["settings"]["modelfile"]).name)
    seed_names = []
    for i, f in enumerate(seed_files):
        shutil.copy(f, ds / "seed" / f"seed{i}.jsonl")
        seed_names.append(f"seed{i}.jsonl")
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"{name} data", "id": f"{owner}/{data_slug}", "licenses": [{"name": "other"}]}, indent=1))
    suffix = "" if rnd == 1 else f"-r{rnd}"
    cmds = []
    for i, shard in enumerate(shards):
        slug = slugify(f"{name}{suffix}-{i}")
        kd = rd / "kernels" / slug
        kd.mkdir(parents=True, exist_ok=True)
        shas = [p["prompt_sha1"] for p in shard]
        settings = {k: m["settings"][k] for k in DEFAULTS if k != "machine_shape"}
        settings["modelfile"] = Path(m["settings"]["modelfile"]).name
        (kd / "script.py").write_text(render_kernel_script(shas, settings, data_slug, seed_names))
        (kd / "kernel-metadata.json").write_text(json.dumps(render_metadata(
            owner, slug, f"{name} r{rnd} shard {i}", [f"{owner}/{data_slug}"],
            m["settings"]["machine_shape"]), indent=1))
        m["shards"].append({"slug": slug, "kernel": f"{owner}/{slug}", "round": rnd, "index": i,
                            "keys": [list(rkey(p)) for p in shard], "dir": str(kd.relative_to(rd))})
        cmds.append(f"kaggle kernels push -p {kd}")
    first = rnd == 1 and not m.get("dataset_created")
    head = (f"kaggle datasets create -p {ds} --dir-mode zip" if first else
            f"kaggle datasets version -p {ds} -m 'round {rnd}' --dir-mode zip")
    m["dataset_created"] = True
    return [head, *cmds]


# ---------------------------------------------------------------- subcommands

def settings_from_args(a) -> dict:
    s = dict(DEFAULTS)
    if getattr(a, "settings", None):
        s.update(json.loads(Path(a.settings).read_text()))
    for k in DEFAULTS:
        v = getattr(a, k, None)
        if v is not None:
            s[k] = v
    if not s["model_tag"] or not s["modelfile"]:
        sys.exit("need --model-tag and --modelfile (or a --settings JSON with them)")
    s["modelfile_src"] = str(Path(s["modelfile"]).resolve())
    return s


def cmd_plan(a) -> None:
    rd = run_dir(a.name)
    if rd.exists():
        sys.exit(f"{rd} exists; pick another --name (or use `resume`)")
    prompts = read_jsonl(Path(a.prompts))
    done = set()
    for f in a.done or []:
        done |= done_keys(read_jsonl(Path(f)))
    shards = make_shards(prompts, a.shards, done)
    owner = get_owner()
    rd.mkdir(parents=True)
    m = {"name": a.name, "created": now(), "prompts": str(Path(a.prompts).resolve()),
         "settings": settings_from_args(a), "shards": [], "rounds": 1, "error_rounds": {},
         "total_prompts": len(prompts), "already_done": len(done)}
    m["settings"]["modelfile"] = Path(m["settings"]["modelfile"]).name
    cmds = write_round(a.name, m, 1, shards, owner, Path(a.prompts), [])
    save_manifest(a.name, m)
    print(f"{sum(len(s) for s in shards)} prompts to run in {len(shards)} shards ({len(done)} already done)")
    print("Run these yourself (nothing was pushed). Wait for the dataset to be ready before the kernels:")
    print("\n".join(cmds))


def shard_state_path(name: str, sh: dict) -> Path:
    return run_dir(name) / "fetched" / sh["slug"] / "state.json"


def latest_progress(name: str, sh: dict) -> dict | None:
    base = run_dir(name) / "fetched" / sh["slug"]
    for v in sorted(base.glob("v*"), reverse=True) if base.exists() else []:
        for fn in ("summary.json", "progress.json"):
            if (v / fn).exists():
                try:
                    return json.loads((v / fn).read_text())
                except json.JSONDecodeError:
                    pass
    return None


def current_shards(m: dict, all_rounds: bool = False) -> list[dict]:
    return m["shards"] if all_rounds else [s for s in m["shards"] if s["round"] == m["rounds"]]


def kernel_status(sh: dict) -> str:
    r = kaggle("kernels", "status", sh["kernel"], check=False)
    return parse_status(r.stdout + r.stderr)


def format_table(rows: list[list[str]], header: list[str]) -> str:
    w = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    return "\n".join("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) for r in [header, *rows])


def shard_row(name: str, sh: dict, status: str) -> list[str]:
    p = latest_progress(name, sh)
    total = len(sh["keys"])
    prog = "-" if not p else f"{p.get('done', '?')}/{p.get('total', total)} done"
    left = "?" if not p or "done" not in p else str(max(0, total - p["done"]))
    return [sh["slug"], status, prog, left]


def cmd_status(a) -> None:
    m = load_manifest(a.run)
    rows = [shard_row(a.run, sh, kernel_status(sh)) for sh in current_shards(m, a.all)]
    print(format_table(rows, ["shard", "status", "last known progress", "prompts left"]))


def fetch_terminal(name: str, m: dict, all_rounds: bool = False) -> tuple[list[dict], list[str]]:
    """Download output of every finished shard that has not been fetched. Returns (shards, statuses)."""
    shards, statuses = current_shards(m, all_rounds), []
    for sh in shards:
        sp = shard_state_path(name, sh)
        st = json.loads(sp.read_text()) if sp.exists() else {}
        if st.get("terminal"):
            statuses.append(st["terminal"])
            continue
        status = kernel_status(sh)
        statuses.append(status)
        if status not in TERMINAL:
            continue
        n = st.get("versions", 0) + 1
        out = sp.parent / f"v{n}"
        out.mkdir(parents=True, exist_ok=True)
        r = kaggle("kernels", "output", sh["kernel"], "-p", str(out), check=False)
        if r.returncode != 0:
            print(f"  fetch of {sh['slug']} failed: {r.stderr.strip()[:200]}", file=sys.stderr)
            continue
        sp.write_text(json.dumps({"terminal": status, "versions": n, "fetched": now()}))
        print(f"  fetched {sh['slug']} ({status}) -> {out}")
    return shards, statuses


def cmd_fetch(a) -> None:
    m = load_manifest(a.run)
    _, statuses = fetch_terminal(a.run, m, a.all)
    print("shard statuses:", ", ".join(statuses))


def collect_records(name: str, extra: list[str] | None = None) -> list[dict]:
    """All replies, oldest first: extra files, then fetched outputs ordered by fetch time."""
    seq: list[dict] = []
    for f in extra or []:
        seq += read_jsonl(Path(f))
    files = sorted((run_dir(name) / "fetched").glob("*/v*/**/replies*.jsonl"), key=lambda p: p.stat().st_mtime)
    for f in files:
        seq += read_jsonl(f)
    return seq


def expected_keys(m: dict) -> set[tuple]:
    return {tuple(k) for sh in m["shards"] for k in sh["keys"]}


def cmd_merge(a) -> dict[tuple, dict]:
    m = load_manifest(a.run)
    best = merge_records(collect_records(a.run, a.also))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in best.values()))
    st = merge_stats(best, expected_keys(m))
    print(f"wrote {len(best)} records to {out}")
    print("by status:", ", ".join(f"{k}={v}" for k, v in sorted(st["counts"].items())) or "none")
    print(f"expected {len(expected_keys(m))}: done {st['done']}, missing {len(st['missing'])}, "
          f"errored {len(st['errored'])}")
    print(f"garbage: length {st['length_share']:.1%}, invalid {st['invalid_share']:.1%}")
    for label in ("missing", "errored"):
        for k in st[label][:10]:
            print(f"  {label}: {k}")
    return best


def cmd_resume(a) -> None:
    m = load_manifest(a.run)
    rd = run_dir(a.run)
    best = merge_records(collect_records(a.run, a.also))
    expected = expected_keys(m)
    todo = []
    for k in sorted(expected, key=str):
        rec = best.get(k)
        if rec is not None and record_status(rec) != "error":
            continue
        n = m["error_rounds"].get("|".join(map(str, k)), 0)
        if rec is not None:
            n += 1
        if n >= a.max_error_rounds:
            continue
        todo.append((k, n))
    if not todo:
        print("nothing to resume: every prompt is done or out of error rounds")
        return
    for k, n in todo:
        m["error_rounds"]["|".join(map(str, k))] = n
    wanted = {k for k, _ in todo}
    prompts = [p for p in read_jsonl(Path(m["prompts"])) if rkey(p) in wanted]
    seed = rd / "seed_merged.jsonl"
    seed.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in best.values()))
    m["rounds"] += 1
    shards = make_shards(prompts, a.shards or len(current_shards(m, False)) or 1)
    cmds = write_round(a.run, m, m["rounds"], shards, get_owner(), Path(m["prompts"]), [seed])
    save_manifest(a.run, m)
    print(f"round {m['rounds']}: {len(prompts)} prompts in {len(shards)} shards (seeded with {len(best)} earlier replies)")
    print("Run these yourself (nothing was pushed):")
    print("\n".join(cmds))


def cmd_watch(a) -> None:
    m = load_manifest(a.run)
    while True:
        shards, statuses = fetch_terminal(a.run, m)
        best = merge_records(collect_records(a.run))
        st = merge_stats(best, {tuple(k) for sh in shards for k in sh["keys"]})
        tally = {s: statuses.count(s) for s in sorted(set(statuses))}
        print(f"{now()} shards {tally} done {st['done']}/{sum(len(s['keys']) for s in shards)} "
              f"length {st['length_share']:.0%} invalid {st['invalid_share']:.0%}", flush=True)
        if all(s in TERMINAL for s in statuses):
            print("all shards finished; run `merge` (and `resume` if prompts are missing)")
            return
        time.sleep(a.every)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="split prompts into shards and write kernel folders")
    p.add_argument("--prompts", required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--done", nargs="*", help="earlier replies files; their finished prompts are skipped")
    p.add_argument("--settings", help="JSON file with model settings (flags override it)")
    p.add_argument("--model-tag", dest="model_tag")
    p.add_argument("--hf-repo", dest="hf_repo")
    p.add_argument("--hf-file", dest="hf_file")
    p.add_argument("--modelfile")
    p.add_argument("--num-ctx", dest="num_ctx", type=int)
    p.add_argument("--max-minutes", dest="max_minutes", type=float)
    p.add_argument("--num-predict", dest="num_predict", type=int)
    p.add_argument("--timeout", type=float)
    p.add_argument("--max-error-runs", dest="max_error_runs", type=int)
    p.add_argument("--machine-shape", dest="machine_shape")
    p.set_defaults(func=cmd_plan)
    for name, fn, h in (("status", cmd_status, "kernel status table"),
                        ("fetch", cmd_fetch, "download outputs of finished shards"),
                        ("merge", cmd_merge, "merge fetched replies"),
                        ("resume", cmd_resume, "build the next round"),
                        ("watch", cmd_watch, "loop status+fetch until done")):
        q = sub.add_parser(name, help=h)
        q.add_argument("run")
        q.set_defaults(func=fn)
        if name in ("status", "fetch"):
            q.add_argument("--all", action="store_true", help="include earlier rounds")
        if name in ("merge", "resume"):
            q.add_argument("--also", nargs="*", help="earlier replies files to include (oldest first)")
        if name == "merge":
            q.add_argument("--out", required=True)
        if name == "resume":
            q.add_argument("--shards", type=int)
            q.add_argument("--max-error-rounds", dest="max_error_rounds", type=int, default=2)
        if name == "watch":
            q.add_argument("--every", type=float, default=600)
    return ap


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
