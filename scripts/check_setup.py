"""Check that this machine is ready for the real-data runs (no run is started).

    uv run python scripts/check_setup.py [--config configs/rq2_ollama.yaml]

Checks: GPU + CUDA torch, RAM, the Parquet export and snapshot, the cached
sentence-transformer model, and (for an `ollama` backend) the server, the model and
the context window. Exits 1 if anything required is missing; prints how to fix it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

from acadian_er.config import load_config

ROOT = Path(__file__).resolve().parents[1]
bad = 0


def report(ok: bool, what: str, fix: str = "", required: bool = True) -> None:
    global bad
    print(f"[{'ok' if ok else ('FAIL' if required else 'warn')}] {what}")
    if not ok:
        if fix:
            print(f"       fix: {fix}")
        bad += required


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rq2_ollama.yaml")
    cfg = load_config(ROOT / ap.parse_args().config)

    import torch
    cuda = torch.cuda.is_available()
    report(cuda, f"torch {torch.__version__}, CUDA available: {cuda}",
           "uv sync (needs the cu126 build, see docs/DECISIONS.md ADR 0002 and README, GPU and local LLM setup); on WSL2 check "
           "/usr/lib/wsl/lib/nvidia-smi")
    if cuda:
        free, total = torch.cuda.mem_get_info()
        print(f"       {torch.cuda.get_device_name(0)}, capability "
              f"{torch.cuda.get_device_capability(0)}, {free / 2**30:.1f}/{total / 2**30:.1f} GiB free")

    try:
        kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
        report(kb / 2**20 >= 10, f"RAM visible here: {kb / 2**20:.1f} GiB (>= 10 advised)",
               "WSL2: raise `memory=` under [wsl2] in C:\\Users\\<you>\\.wslconfig, then `wsl --shutdown`",
               required=False)
    except OSError:
        pass

    snap = ROOT / cfg.data.snapshot_dir
    report((snap / "personnes.parquet").exists(), f"snapshot {snap.relative_to(ROOT)}",
           "README 'Getting the real data' (steps 1-3)")
    pq = (ROOT / cfg.data.parquet_dir).resolve()
    report((pq / "manifeste.json").exists(), f"Parquet export {pq}",
           "README 'Getting the real data' (steps 1-2)", required=False)

    st = getattr(cfg, "text_embedding", None)
    if st and "sentence_transformer" in cfg.rq1.methods:
        hub = Path.home() / ".cache/huggingface/hub"
        name = "models--" + cfg.text_embedding.st_model.replace("/", "--")
        report((hub / name).exists(), f"sentence-transformer cached ({cfg.text_embedding.st_model})",
               "downloads on first `evaluate` (~470 MB); or run "
               "`uv run python -c \"from sentence_transformers import SentenceTransformer as S; "
               f"S('{cfg.text_embedding.st_model}')\"`", required=False)

    b = cfg.rq2.backend
    if b.kind == "ollama":
        url = (b.base_url or "http://localhost:11434").rstrip("/")
        try:
            tags = httpx.get(f"{url}/api/tags", timeout=3).json()
            report(True, f"Ollama server at {url}")
            have = {m["name"] for m in tags.get("models", [])}
            report(b.model in have or f"{b.model}:latest" in have, f"model {b.model} pulled",
                   f"ollama pull {b.model}")
        except httpx.HTTPError:
            report(False, f"Ollama server at {url}",
                   "install (needs sudo, in a real terminal): curl -fsSL https://ollama.com/install.sh | sh ; "
                   "then `ollama serve` if it is not running as a service")
        report(bool(b.num_ctx and b.num_ctx >= 4096), f"rq2.backend.num_ctx = {b.num_ctx}",
               "set num_ctx (>= 4096) in the config; Ollama's default truncates long prompts")
    print("\nAll required checks passed." if not bad else f"\n{bad} required check(s) failed.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
