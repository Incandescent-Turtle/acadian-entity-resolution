"""Pluggable LLM backends: `complete(system, user) -> str`.

  fake           deterministic rule-based stand-in (tests; no network)
  ollama         a local model through Ollama's /api/chat (e.g. a 4-bit 7-8B model, fits 8 GB)
  replay         replies a remote run produced for exported prompts (remote/run_ollama.py), looked
                 up by the sha1 of the user prompt; see docs/RQ2.md
  openai_compat  any OpenAI-compatible /chat/completions server: OpenRouter, or vLLM /
                 llama.cpp / TGI on a cluster. Key read from the env var `api_key_env`.

All real backends send temperature (default 0) and a seed when the server
accepts one, for reproducibility. `complete(..., seed=)` overrides the configured seed (used
for the retry of an unusable reply, see docs/RQ2.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Protocol

import httpx

from ..config import BackendConfig

_FACT_LINE = re.compile(r"^\[(?P<id>[AB](?:\.[a-z_0-9]+)+)\] (?P<value>.*)$", re.MULTILINE)


class ContextOverflowError(RuntimeError):
    """The prompt filled the whole context window (it was probably truncated)."""


# Ollama does not always fail loudly on a prompt longer than num_ctx: it can cut the prompt to about
# half the window (prompt_eval_count 4098 at num_ctx 8192) and answer anyway. Measured on the 570
# notebook prompts (2026-12-18): untruncated prompts report >= 0.25 tokens per character, the cut
# ones 0.13-0.17. Below MIN_TOKENS_PER_CHAR the prompt is taken as truncated.
MIN_TOKENS_PER_CHAR = 0.2


def truncated(used: int | None, num_ctx: int | None, n_chars: int) -> bool:
    """Did Ollama truncate a prompt of `n_chars` characters that it reports as `used` tokens?
    True when it filled the window, or when far fewer tokens were read than its length implies."""
    if not num_ctx or used is None:
        return False
    return used >= num_ctx or used < MIN_TOKENS_PER_CHAR * n_chars


class MissingReplyError(LookupError):
    """The replay file has no reply for a prompt. A bug (stale or partial file), never an answer."""


class LLMBackend(Protocol):
    name: str
    seed: int | None          # base seed; retry attempt n uses seed + n - 1
    supports_retry: bool      # False: the reply is stored, asking again would change nothing

    def complete(self, system: str, user: str, seed: int | None = None) -> str: ...


class FakeBackend:
    """Reads the facts back out of the prompt and applies simple rules:
    same name + an agreeing date -> match; a birth year more than 5 years apart
    -> not_match; otherwise insufficient. Cites the facts it used.

    `hallucinate=True` also cites one fact that does not exist (for testing the
    faithfulness check)."""

    name = "fake"
    supports_retry = True

    def __init__(self, hallucinate: bool = False, broken_first: int = 0):
        """`broken_first`: for every distinct prompt, the first this many calls return an empty
        (unparseable) reply, then good ones; `seeds_seen` lists the seed of every call (tests)."""
        self.hallucinate = hallucinate
        self.broken_first = broken_first
        self.seed = 0
        self.seeds_seen: list[int | None] = []
        self._calls: dict[str, int] = {}

    def complete(self, system: str, user: str, seed: int | None = None) -> str:
        self.seeds_seen.append(seed)
        n = self._calls[user] = self._calls.get(user, 0) + 1
        if n <= self.broken_first:
            return ""
        facts = {m["id"]: m["value"] for m in _FACT_LINE.finditer(user)}

        def year(v: str | None) -> int | None:
            ys = re.findall(r"\d{4}", v or "")
            return int(ys[-1]) if ys else None

        evidence, verdict = [], "insufficient"
        name_a, name_b = facts.get("A.name", ""), facts.get("B.name", "")
        ya, yb = year(facts.get("A.birth.date")), year(facts.get("B.birth.date"))
        if ya and yb and abs(ya - yb) > 5:
            verdict = "not_match"
            evidence = ["A.birth.date", "B.birth.date"]
        elif name_a.lower().split()[-1:] == name_b.lower().split()[-1:] and name_a:
            agreeing = [s for s in ("birth.date", "death.date", "marriage1.date",
                                    "father.name", "mother.name")
                        if f"A.{s}" in facts and f"B.{s}" in facts
                        and (year(facts[f"A.{s}"]) == year(facts[f"B.{s}"]) if s.endswith("date")
                             else facts[f"A.{s}"].lower() == facts[f"B.{s}"].lower())]
            if agreeing:
                verdict = "match"
                evidence = ["A.name", "B.name"] + [f"{x}.{s}" for s in agreeing for x in "AB"]
        cited = [{"id": i, "value": facts[i]} for i in evidence[:8]]
        if self.hallucinate:
            cited.append({"id": "A.godparent.name", "value": "Jean Untel"})
        return json.dumps({"verdict": verdict, "evidence": cited,
                           "rationale": "rule-based fake backend"})


class ReplayBackend:
    """Replays the replies of a remote run (JSONL of {prompt_sha1, reply, overflow, error}, and
    optionally num_ctx when the record was run with another window than the config's).
    An overflow record raises ContextOverflowError; a stored empty reply (a failed request)
    comes back as "" and is scored invalid, as a live HTTP failure would be. Newer records carry a
    `status`: error raises (a backend failure), length (output cap hit) is returned as "" (invalid),
    overflow raises ContextOverflowError, ok / invalid replay the stored reply."""

    name = "replay"
    supports_retry = False
    seed = None

    def __init__(self, cfg: BackendConfig):
        self.num_ctx = cfg.num_ctx
        if not cfg.replay_path:
            raise ValueError("replay backend needs rq2.backend.replay_path")
        self.records: dict[str, dict] = {}
        with open(cfg.replay_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["prompt_sha1"]] = rec
        self.last_meta: dict = {}

    def complete(self, system: str, user: str, seed: int | None = None) -> str:
        """The seed is ignored: the stored reply is the final one of the remote run's retries.
        `last_meta` holds `attempts` / `first_attempt_broken` of the stored record when present."""
        sha = hashlib.sha1(user.encode()).hexdigest()
        self.last_meta = {}
        rec = self.records.get(sha)
        if rec is None:
            raise MissingReplyError(f"no replayed reply for prompt sha1 {sha}")
        self.last_meta = {k: rec[k] for k in ("attempts", "first_attempt_broken") if k in rec}
        status = rec.get("status")   # absent in records of older runs: handled as before
        if status == "error":        # timeout / connection failure: a backend failure, retried on resume
            raise RuntimeError(f"the remote run failed on this prompt: {rec.get('error', 'error')}")
        if status == "length":       # hit the output cap: a truncated reply is never a verdict
            return ""
        if rec.get("overflow") or status == "overflow":
            raise ContextOverflowError("the remote run flagged this prompt as filling the context window")
        # a record may carry its own window (a long prompt rerun at a larger num_ctx)
        if truncated(rec.get("prompt_eval_count"), rec.get("num_ctx", self.num_ctx),
                     len(system) + len(user)):
            raise ContextOverflowError(f"the remote run read {rec.get('prompt_eval_count')} prompt tokens, "
                                       "far fewer than the prompt's length: Ollama truncated it")
        return rec.get("reply", "")


class OllamaBackend:
    name = "ollama"
    supports_retry = True

    def __init__(self, cfg: BackendConfig):
        self.cfg = cfg
        self.seed = cfg.seed
        self.url = (cfg.base_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")).rstrip("/")

    def complete(self, system: str, user: str, seed: int | None = None) -> str:
        options = {"temperature": self.cfg.temperature}
        seed = seed if seed is not None else self.cfg.seed
        if seed is not None:
            options["seed"] = seed
        if self.cfg.num_ctx:
            options["num_ctx"] = self.cfg.num_ctx
        body = {"model": self.cfg.model, "stream": False, "options": options,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if self.cfg.json_mode:
            body["format"] = "json"
        r = httpx.post(f"{self.url}/api/chat", json=body, timeout=self.cfg.timeout_s)
        r.raise_for_status()
        data = r.json()
        # Ollama silently truncates prompts longer than the context window; never let that
        # pass, it would change what the model saw.
        used = data.get("prompt_eval_count")
        if truncated(used, self.cfg.num_ctx, len(system) + len(user)):
            raise ContextOverflowError(f"prompt truncated: {used} tokens read at num_ctx "
                                       f"{self.cfg.num_ctx} for {len(system) + len(user)} characters")
        return data["message"]["content"]


class OpenAICompatBackend:
    name = "openai_compat"
    supports_retry = True

    def __init__(self, cfg: BackendConfig):
        if not cfg.base_url:
            raise ValueError("openai_compat backend needs rq2.backend.base_url")
        self.cfg = cfg
        self.seed = cfg.seed
        self.url = cfg.base_url.rstrip("/")
        self.key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else ""

    def complete(self, system: str, user: str, seed: int | None = None) -> str:
        body = {"model": self.cfg.model, "temperature": self.cfg.temperature,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        seed = seed if seed is not None else self.cfg.seed
        if seed is not None:
            body["seed"] = seed
        if self.cfg.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        r = httpx.post(f"{self.url}/chat/completions", json=body, headers=headers,
                       timeout=self.cfg.timeout_s)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def make_backend(cfg: BackendConfig) -> LLMBackend:
    if cfg.kind == "fake":
        return FakeBackend()
    if cfg.kind == "ollama":
        return OllamaBackend(cfg)
    if cfg.kind == "openai_compat":
        return OpenAICompatBackend(cfg)
    if cfg.kind == "replay":
        return ReplayBackend(cfg)
    raise ValueError(f"unknown rq2.backend.kind {cfg.kind!r} (fake | ollama | openai_compat | replay)")
