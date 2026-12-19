"""RQ2 stages.

  stage_candidates  propose pairs to hand-label from six sources with quotas
                    (`rq2.candidate_sources`), label = null, to `rq2.candidates_out`.
  stage_verify      for every labelled pair and every k in `rq2.ks`: build the
                    context, prompt the backend, parse, check faithfulness.
                    Writes results/<name>/rq2/{responses.jsonl, summary.csv, report.md}.

`synthetic_labelled_pairs` builds labelled pairs from the synthetic generator's
ground truth, for development and tests only (never mixed with real labels).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from genealogie_acadienne import Personne
from genealogie_acadienne.commun.candidats import IndexCandidats
from genealogie_acadienne.commun.synthetique import generer_population
from genealogie_acadienne.commun.voisinage import Cle, indexer

from ..config import Config, seed_everything
from ..data import load_population
from ..evaluation.report import markdown_table, write_manifest
from ..rq2 import sources
from ..rq2 import (GROUPS, active_groups, ContextOverflowError, LabelledPair, build_context, group_rows,
                   min_correct_k, paired_bootstrap, build_prompt, check_faithfulness, make_backend,
                   parse_response, read_labels, verification_metrics, write_labels)
from ..rq2 import unsure_by_k, unsure_summary
from ..rq2.backends import LLMBackend, MissingReplyError


RECORD_COLUMNS = ["pair_id", "k", "gold", "source", "other_sources", "name_relation",
                  "family_decisive", "same_tree", "verdict", "n_facts", "n_cited", "n_faithful",
                  "unsupported", "evidence", "rationale", "parse_error", "prompt_sha1", "reply",
                  "attempts", "verdict_attempt1", "seed_used"]


def rq2_dir(cfg: Config) -> Path:
    return cfg.run_dir / "rq2"


def _ordered(a: Cle, b: Cle) -> tuple[Cle, Cle]:
    return (a, b) if a <= b else (b, a)


def load_citation_pairs(cfg: Config) -> pd.DataFrame:
    """Same-source/page/fact/date pairs from the Parquet export, through the library."""
    from genealogie_acadienne.donnees.source_parquet import TABLES_PAR_DEFAUT, ouvrir_connexion
    from genealogie_acadienne.pipeline.trouver_erreurs import paires_meme_citation

    with ouvrir_connexion(cfg.data.parquet_dir, tuple(TABLES_PAR_DEFAUT) + ("sources",)) as conn:
        return paires_meme_citation(conn, memes_arbres=False)  # same-tree shared citations are mostly siblings and spouses on one register page


def load_old_method_pairs(cfg: Config) -> pd.DataFrame:
    return pd.read_parquet(Path(cfg.data.parquet_dir) / "person_comparisons.parquet")


def stage_candidates(cfg: Config, log=print, people: list[Personne] | None = None,
                     citation_pairs: pd.DataFrame | None = None,
                     old_pairs: pd.DataFrame | None = None, dry_run: bool = False
                     ) -> list[LabelledPair]:
    """Six pair sources with quotas (see `rq2.sources`). `citation_pairs` / `old_pairs` default
    to the Parquet export when `data.source` is `snapshot`, and to nothing for synthetic data."""
    seed_everything(cfg.seed)
    rc = cfg.rq2
    if Path(rc.candidates_out).exists() and not dry_run:
        raise SystemExit(f"{rc.candidates_out} already exists and is FROZEN as the labelled set "
                         "(labels are keyed to it). Move it aside to regenerate.")
    people = people if people is not None else load_population(cfg)
    index = indexer(people)
    real = cfg.data.source == "snapshot"
    if citation_pairs is None and real:
        citation_pairs = load_citation_pairs(cfg)
    if old_pairs is None and real:
        old_pairs = load_old_method_pairs(cfg)
    wanted = {s.name for s in rc.candidate_sources}
    pools: dict[str, list] = {}
    if "shared_citation" in wanted and citation_pairs is not None:
        pools["shared_citation"] = sources.pool_shared_citation(index, citation_pairs)
    if "tfidf_names_differ" in wanted:
        pools["tfidf_names_differ"] = sources.pool_tfidf_names_differ(
            people, random.Random(f"{cfg.seed}/tfidf_queries"), rc.n_queries, rc.top_n)
    if "old_method" in wanted and old_pairs is not None:
        pools["old_method"] = sources.pool_old_method(index, old_pairs, rc.old_method_min_criteria)
    if "same_name_year_diff_parents" in wanted:
        pools["same_name_year_diff_parents"] = sources.pool_same_name_year_diff_parents(people)
    if "random_same_surname" in wanted:
        n = 10 * max(s.quota for s in rc.candidate_sources)
        pools["random_same_surname"] = sources.pool_random_same_surname(
            people, random.Random(f"{cfg.seed}/surname"), n)
    if "tfidf_family_only" in wanted:       # same seeded query sample as tfidf_names_differ
        pools["tfidf_family_only"] = sources.pool_tfidf_family_only(
            people, random.Random(f"{cfg.seed}/tfidf_queries"), rc.n_queries, rc.top_n)
    if "b2_shared_citation" in wanted and citation_pairs is not None:
        pools["b2_shared_citation"] = sources.pool_shared_citation(index, citation_pairs)
    if "b2_same_name_year" in wanted:
        pools["b2_same_name_year"] = sources.pool_same_name_year(people)
    if "b2_same_marriage_date" in wanted:
        pools["b2_same_marriage_date"] = sources.pool_same_marriage_date(
            people, rc.marriage_group_cap)
    excluded = {_ordered(p.a, p.b) for path in rc.exclude_pairs_from for p in read_labels(path)}
    if rc.exclude_pairs_from:
        log(f"excluding {len(excluded)} pairs from {rc.exclude_pairs_from}")
        pools = sources.exclude_pairs(pools, excluded)
    pairs, stats = sources.select_pairs(pools, rc.candidate_sources, cfg.seed, rc.pair_id_start)
    for p in pairs:
        p.name_relation = sources.name_relation(index[p.a], index[p.b])
    if not dry_run:
        write_labels(pairs, rc.candidates_out)
    log(f"{'source':30s} {'quota':>5} {'target':>6} {'available':>9} {'proposed':>8} {'kept':>5} {'same-tree':>9}")
    for s in stats:
        log(f"{s.name:30s} {s.quota:5d} {s.target:6d} {s.available:9d} {s.proposed:8d} {s.kept:5d} {s.same_tree:9d}")
    for s in stats:
        c = Counter(p.name_relation for p in pairs if p.source == s.name)
        log(f"  name_relation {s.name}: {dict(sorted(c.items()))}")
    log(f"{len(pairs)} candidate pairs " + ("(dry run: nothing written)" if dry_run
        else f"written to {rc.candidates_out} (fill in `label`)"))
    return pairs


def retagged_path(path: str | Path) -> Path:
    """`x.jsonl` -> `x.retagged.jsonl`, next to the original."""
    path = Path(path)
    return path.with_name(f"{path.stem}.retagged{path.suffix}")


def retag_pairs(pairs: list[LabelledPair], index: dict[Cle, Personne]) -> tuple[list[LabelledPair], int]:
    """Copies of `pairs` with `name_relation` recomputed by the graded comparison; every other
    field (pairs, labels, notes) is untouched. Returns (copies, number of pairs whose people are
    not in the population; their old tag is kept)."""
    out, missing = [], 0
    for p in pairs:
        q = dataclasses.replace(p)
        if p.a in index and p.b in index:
            q.name_relation = sources.name_relation(index[p.a], index[p.b])
        else:
            missing += 1
        out.append(q)
    return out, missing


def stage_retag(cfg: Config, log=print, people: list[Personne] | None = None) -> list[Path]:
    """Recompute `name_relation` for the frozen candidates file (and the labels file, when it
    exists) WITHOUT regenerating pairs. Each result goes to a new `<name>.retagged.jsonl` next to
    its source; the frozen file and the labels are never overwritten."""
    rc = cfg.rq2
    people = people if people is not None else load_population(cfg)
    index = indexer(people)
    written = []
    for src in (rc.candidates_out, rc.labels_path):
        if not Path(src).exists():
            log(f"  {src}: not found, skipped")
            continue
        pairs, missing = retag_pairs(read_labels(src), index)
        dest = retagged_path(src)
        write_labels(pairs, dest)
        c = Counter(p.name_relation for p in pairs)
        log(f"{src} -> {dest}: {dict(sorted(c.items()))}" + (f" ({missing} pairs not in the population)" if missing else ""))
        written.append(dest)
    return written


def synthetic_labelled_pairs(cfg: Config, n: int) -> tuple[list[Personne], list[LabelledPair]]:
    """Synthetic people + labelled pairs (half true duplicates across trees,
    half hard negatives from the same relaxed-name candidate lists)."""
    s = cfg.data.synthetic
    pop = generer_population(cfg.seed, s.n_fondateurs, s.n_generations, s.n_arbres, s.profondeur_arbre)
    rng = random.Random(cfg.seed)
    by_true: dict[int, list[Cle]] = {}
    for k, t in sorted(pop.identites.items()):
        by_true.setdefault(t, []).append(k)
    positives = [_ordered(ks[0], ks[1]) for ks in by_true.values()
                 if len(ks) > 1 and ks[0][0] != ks[1][0]]
    index = IndexCandidats(pop.personnes)
    negatives = []
    for a, _ in positives:
        others = [c for c in index.candidats(index.personnes[a], exclure_meme_arbre=True)
                  if pop.identites[c] != pop.identites[a]]
        if others:
            negatives.append(_ordered(a, rng.choice(others)))
    rng.shuffle(positives)
    rng.shuffle(negatives)
    half = n // 2
    chosen = [(p, "match") for p in positives[:half]] + [(p, "not_match") for p in negatives[: n - half]]
    pairs = [LabelledPair(f"s{i + 1:04d}", a[0], a[1], b[0], b[1], label=label, source="synthetic")
             for i, ((a, b), label) in enumerate(chosen)]
    return pop.personnes, pairs


def _is_error_record(rec: dict, retry_invalid: int = 2) -> bool:
    """A stored answer that must be retried on resume: overflow, or no reply at all. A record that
    already used every attempt of the retry policy (`attempts` > retry_invalid) is final, unless its
    last attempt failed in the backend (network, HTTP error such as 402 out of credit): that is no
    answer from the model, so it is always asked again."""
    if rec.get("backend_error"):
        return True
    if rec.get("attempts", 0) > retry_invalid:
        return False
    return rec.get("verdict") == "overflow" or (rec.get("verdict") == "invalid" and not rec.get("reply"))


def _read_stored(path, log) -> dict:
    stored = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            stored[(rec["pair_id"], rec["k"])] = rec
        except (json.JSONDecodeError, KeyError, TypeError):
            log(f"  ignoring corrupt or truncated line {n} of {path.name}")
    return stored


def select_verify_pairs(cfg: Config, pairs: list[LabelledPair] | None, log=print) -> list[LabelledPair]:
    """The pairs `stage_verify` runs: labelled, unsure ones only if `include_unsure`, first `max_pairs`."""
    rc = cfg.rq2
    if pairs is None:
        pairs = read_labels(rc.labels_path)
        for path in rc.extra_labels_paths:          # e.g. batch 2 next to batch 1 (ADR 0019)
            pairs += read_labels(path)
        ids = [p.pair_id for p in pairs]
        if len(ids) != len(set(ids)):
            raise SystemExit("duplicate pair_id across rq2.labels_path and rq2.extra_labels_paths")
    pairs = [p for p in pairs if p.label is not None]
    if not rc.include_unsure:
        n_unsure = sum(p.label == "unsure" for p in pairs)
        pairs = [p for p in pairs if p.label in ("match", "not_match")]
        log(f"  {n_unsure} unsure pairs not sent to the model (rq2.include_unsure is false)")
    return pairs[: rc.max_pairs]


def build_prompt_items(cfg: Config, people: list[Personne], pairs: list[LabelledPair] | None,
                       index: dict[Cle, Personne], log=print) -> list[tuple]:
    """Select the pairs (`select_verify_pairs`) and build, in the order pairs then k, one
    (pair, k, ctx, system, user, sha1(user)) per prompt. Shared by `stage_verify` and the prompt
    export for remote runs, so the two cannot drift apart. `people` is unused beyond `index`."""
    items = []
    for pair in select_verify_pairs(cfg, pairs, log):
        if pair.a not in index or pair.b not in index:
            log(f"  skipping {pair.pair_id}: person not in population")
            continue
        for k in cfg.rq2.ks:
            ctx = build_context(index[pair.a], index[pair.b], index, k)
            system, user = build_prompt(ctx)
            items.append((pair, k, ctx, system, user, hashlib.sha1(user.encode()).hexdigest()))
    return items


def _reparse(old: dict, ctx) -> dict:
    """A stored record with its verdict, citations and faithfulness recomputed from its reply.
    Overflow and backend-error records have no reply to parse and are returned as they are."""
    if old.get("verdict") == "overflow" or old.get("backend_error"):
        return old
    v = parse_response(old.get("reply") or "")
    faith = check_faithfulness(v.evidence, ctx)
    return {**old, "verdict": v.verdict, "n_facts": len(ctx.facts), "n_cited": faith.n_cited,
            "n_faithful": faith.n_faithful, "unsupported": faith.unsupported,
            "evidence": v.evidence, "rationale": v.rationale, "parse_error": v.error}


def stage_verify(cfg: Config, people: list[Personne] | None = None,
                 pairs: list[LabelledPair] | None = None, backend: LLMBackend | None = None,
                 log=print) -> pd.DataFrame:
    seed_everything(cfg.seed)
    rc = cfg.rq2
    people = people if people is not None else load_population(cfg)
    pairs = select_verify_pairs(cfg, pairs, log)
    backend = backend or make_backend(rc.backend)
    index = indexer(people)
    out = rq2_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "responses.jsonl"
    # (pair, k, ctx, system, user, prompt hash), in the order pairs then k
    items = build_prompt_items(cfg, people, pairs, index, log)
    stored = _read_stored(path, log) if rc.resume and path.exists() else {}
    slots: list[dict | None] = []
    for pair, k, _ctx, _system, _user, sha in items:
        old = stored.get((pair.pair_id, k))
        slots.append(old if old is not None and old.get("prompt_sha1") == sha
                     and not _is_error_record(old, rc.backend.retry_invalid) else None)
    # parsed fields are derived, never trusted from the file: re-parse each reused reply, so a parser
    # fix applies when stored replies are rescored (no new calls)
    slots = [_reparse(old, item[2]) if old is not None else None for old, item in zip(slots, items)]
    n_reused = sum(r is not None for r in slots)
    with open(path, "w", encoding="utf-8") as f:
        # a resumed run keeps only the reused lines (retried or changed ones are dropped), then appends
        for old, (pair, *_rest) in zip(slots, items):
            if old is not None:
                old = {**old, "gold": pair.label, "source": pair.source,
                       "other_sources": pair.other_sources, "name_relation": pair.name_relation,
                       "family_decisive": pair.family_decisive, "same_tree": pair.same_tree}
                f.write(json.dumps(old, ensure_ascii=False) + "\n")
        f.flush()
    rows = []
    with open(path, "a", encoding="utf-8") as f:
        for i, (pair, k, ctx, system, user, sha) in enumerate(items):
            if slots[i] is not None:
                rows.append({**slots[i], "gold": pair.label, "source": pair.source,
                             "other_sources": pair.other_sources, "name_relation": pair.name_relation,
                             "family_decisive": pair.family_decisive, "same_tree": pair.same_tree})
                continue
            base = backend.seed
            max_attempts = 1 + (rc.backend.retry_invalid if backend.supports_retry else 0)
            attempts, first_verdict = 0, None
            while True:
                attempts += 1
                # secondary seed: attempt n uses base + n - 1, temperature unchanged
                seed_used = base + attempts - 1 if base is not None else None
                overflow, backend_error = False, None
                try:
                    reply = backend.complete(system, user, seed=seed_used)
                except ContextOverflowError as exc:   # no answer: counted apart, in no metric, never retried
                    reply, overflow = "", True
                    log(f"  context overflow on {pair.pair_id} k={k}: {exc}")
                except MissingReplyError:   # a prompt the replay file lacks is a bug, not a reply
                    raise
                except Exception as exc:  # network / server errors: recorded, not fatal
                    reply, backend_error = "", f"{type(exc).__name__}: {exc}"
                    log(f"  backend error on {pair.pair_id} k={k}: {exc}")
                v = parse_response(reply)
                if overflow:
                    v = dataclasses.replace(v, verdict="overflow", error="context overflow")
                if first_verdict is None:
                    first_verdict = v.verdict
                if v.verdict != "invalid" or attempts >= max_attempts:
                    break
            meta = getattr(backend, "last_meta", None) or {}
            if not backend.supports_retry:   # replay: what the remote run recorded, if anything
                attempts = meta.get("attempts", 1)
                if meta.get("first_attempt_broken"):
                    first_verdict = "invalid"
            faith = check_faithfulness(v.evidence, ctx)
            # pair metadata is for the analysis only; it never reaches the prompt
            record = {"pair_id": pair.pair_id, "k": k, "gold": pair.label,
                      "source": pair.source, "other_sources": pair.other_sources,
                      "name_relation": pair.name_relation,
                      "family_decisive": pair.family_decisive, "same_tree": pair.same_tree,
                      "verdict": v.verdict, "n_facts": len(ctx.facts),
                      "n_cited": faith.n_cited, "n_faithful": faith.n_faithful,
                      "unsupported": faith.unsupported, "evidence": v.evidence,
                      "rationale": v.rationale, "parse_error": v.error,
                      "prompt_sha1": sha, "reply": reply,
                      "attempts": attempts, "verdict_attempt1": first_verdict,
                      "seed_used": seed_used}
            if backend_error:   # the final attempt got no answer; retried on resume (_is_error_record)
                record["backend_error"] = backend_error
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()   # a killed run leaves only complete lines
            rows.append(record)
    log(f"  responses: {n_reused} reused from a previous run, {len(rows) - n_reused} run")
    n_failed = sum(bool(r.get("backend_error")) for r in rows)
    if n_failed:
        log(f"  WARNING: {n_failed} prompts got no answer from the backend (scored invalid); "
            "rerun with rq2.resume: true to ask them again")
    df = pd.DataFrame(rows, columns=RECORD_COLUMNS)
    summary = verification_metrics(df)
    summary.to_csv(out / "summary.csv", index=False)
    groups = active_groups(df)
    by_group = verification_metrics(group_rows(df, groups), by=["group"])
    by_source = verification_metrics(df, by=["source"])
    by_relation = verification_metrics(df, by=["name_relation"])
    by_decisive = verification_metrics(
        df.assign(family_decisive=df["family_decisive"].map({True: "true", False: "false"}).fillna("unlabelled")),
        by=["family_decisive"])
    by_group.to_csv(out / "summary_by_group.csv", index=False)
    by_source.to_csv(out / "summary_by_source.csv", index=False)
    by_relation.to_csv(out / "summary_by_name_relation.csv", index=False)
    by_decisive.to_csv(out / "summary_by_family_decisive.csv", index=False)
    min_k = min_correct_k({backend.name: rows}).merge(
        df[["pair_id", "source"]].drop_duplicates("pair_id"), on="pair_id")
    min_k[["pair_id", "source", "min_correct_k"]].to_csv(out / "min_correct_k.csv", index=False)
    sections = [f"# RQ2 verification — {cfg.name} ({backend.name})", markdown_table(summary),
                "## By group (see docs/RQ2.md, Analysis plan)", markdown_table(by_group),
                "## By source", markdown_table(by_source),
                "## By name relation (exploratory)", markdown_table(by_relation),
                "## By family decisive (exploratory; the labeller's rough judgement)",
                markdown_table(by_decisive)]
    if rc.bootstrap_resamples and {0, 2} <= set(rc.ks):
        paired = pd.concat([paired_bootstrap(df, g, 0, 2, rc.bootstrap_resamples, cfg.seed)
                            for g in groups],
                           ignore_index=True)
        paired.to_csv(out / "paired_k_comparison.csv", index=False)
        sections += ["## Paired k=2 minus k=0 (bootstrap over pairs with a scored row at both k)",
                     markdown_table(paired)]
    if (df["gold"] == "unsure").any():
        un_sum = unsure_summary(df)
        un_sum.to_csv(out / "summary_unsure.csv", index=False)
        unsure_by_k(df, list(rc.ks)).to_csv(out / "unsure_by_k.csv", index=False)
        sections += ["## Pairs the labeller could not decide (exploratory; verdicts are not scored)",
                     markdown_table(un_sum),
                     "These pairs have no ground truth, so the verdicts above are not evidence of correctness."]
    (out / "report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    write_manifest(cfg, out, stage="rq2", backend=backend.name, n_pairs=len(pairs))
    log(f"RQ2 report written to {out / 'report.md'}")
    return summary
