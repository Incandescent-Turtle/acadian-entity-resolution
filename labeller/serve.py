"""Barebones local web app for hand-labelling RQ2 candidate pairs (stdlib only).

  uv run python labeller/serve.py --config configs/rq2_ollama.yaml [--port 8765]
"""
from __future__ import annotations

import argparse
import dataclasses
import html
import json
import re
import os
import shutil
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from genealogie_acadienne.commun.variantes import NiveauNom, comparer_noms
from acadian_er.rq2.labels import LABELS, LabelledPair, read_labels

FACTS = (("BIRT", "Birth"), ("CHR", "Baptism"), ("DEAT", "Death"), ("BURI", "Burial"))
FORM_LABELS = {"m": "match", "n": "not_match", "u": "unsure"}


# ---- data ----------------------------------------------------------------
def merge_labels(candidates: list[LabelledPair], labels_path: Path) -> list[LabelledPair]:
    """Candidates, with saved labels overriding them. Order: candidates.
    A saved label is matched by pair_id AND both people; a mismatch (candidates regenerated
    after labelling) is an error rather than a label silently attached to another pair."""
    saved = {p.pair_id: p for p in read_labels(labels_path)} if labels_path.is_file() else {}
    known = {p.pair_id for p in candidates}
    orphans = sorted(set(saved) - known)
    if orphans:
        raise SystemExit(f"{labels_path}: {len(orphans)} saved label(s) have pair_ids absent from the "
                         f"candidates file (e.g. {', '.join(orphans[:5])}); starting would drop them. "
                         "The candidates file is frozen: restore it, or move the labels file aside.")
    out = []
    for p in candidates:
        s = saved.get(p.pair_id)
        if s is not None and {s.a, s.b} != {p.a, p.b}:
            raise SystemExit(f"{labels_path}: {p.pair_id} is a different pair than in the candidates "
                             "file (regenerated?). Move the labels file aside first.")
        out.append(s or p)
    return out


def backup_labels(path: Path) -> Path | None:
    """One-time copy of an existing labels file next to it (`<name>.bak-<timestamp>`)."""
    if not path.is_file():
        return None
    dst = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(path, dst)
    return dst


def first_unlabelled(pairs: list[LabelledPair]) -> int:
    for i, p in enumerate(pairs):
        if p.label is None:
            return i
    return max(len(pairs) - 1, 0)


def save_labels(pairs: list[LabelledPair], path: Path) -> None:
    """Atomic write: temp file in the same folder, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(dataclasses.asdict(p), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def set_label(pairs: list[LabelledPair], i: int, label: str, family_decisive: bool, notes: str) -> None:
    if label not in LABELS:
        raise ValueError(f"bad label {label!r}")
    p = pairs[i]
    p.label, p.family_decisive, p.notes = label, family_decisive, notes.strip()


def progress(pairs: list[LabelledPair]) -> str:
    return f"{sum(p.label is not None for p in pairs)} / {len(pairs)} labelled"


# ---- display -------------------------------------------------------------
def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _years(naissance, deces=None) -> str:
    return f"{naissance if naissance else '?'}" + (f"–{deces}" if deces else "")


def _rel(r: dict, index: dict) -> str:
    q = index.get((int(r.get("tree_id", 0)), r.get("person_id"))) if r.get("person_id") else None
    death = q.faits.get("DEAT") if q else None
    return f"{_e(r.get('nom'))} ({_years(r.get('naissance'), death)})"


def _rels(p, index) -> dict[str, list[str]]:
    """Family of p as {role: [display strings]}; grandparents via parents found in the index."""
    def look(r):
        return index.get((int(p.tree_id), r.get("person_id")))
    gp = []
    for par in p.parents:
        q = look(par)
        if q:
            gp += [_rel({**g, "tree_id": q.tree_id}, index) for g in q.parents]
    sibs, seen = [], {p.person_id}
    for par in p.parents:
        q = look(par)
        if q:
            for c in q.enfants:
                if c.get("person_id") not in seen:
                    seen.add(c.get("person_id"))
                    sibs.append(_rel({**c, "tree_id": p.tree_id}, index))
    mk = lambda lst: [_rel({**r, "tree_id": p.tree_id}, index) for r in lst]
    return {"Parents": mk(p.parents), "Spouses": mk(p.conjoints), "Children": mk(p.enfants),
            "Siblings": sibs, "Grandparents": gp}


NO_DATA = '<i style="color:#999">NO DATA</i>'


def person_rows(p, tree_names: dict, index: dict, n_marriages: int = 1) -> list[tuple[str, str]]:
    """(row label, HTML-escaped value) rows for one person.

    The rows are the same for every person, so two people line up side by side: a missing fact
    shows NO DATA instead of dropping its row. `n_marriages` is the larger marriage count of the
    two people being shown (at least 1), so marriage rows line up as well.
    """
    rows = [("Tree / xref", f"{_e(tree_names.get(p.tree_id, p.tree_id))} / {_e(p.person_id)}"),
            ("Name", _e(p.nom_complet)), ("Sex", _e(p.sexe) or NO_DATA),
            ("Other names", _e("; ".join(p.noms_alternatifs)) if p.noms_alternatifs else NO_DATA)]
    for k, lab in FACTS:
        d, pl, y = p.dates.get(k), p.lieux.get(k), p.faits.get(k)
        txt = " — ".join(x for x in (d or (str(y) if y else ""), pl) if x)
        rows.append((lab, _e(txt) if txt else NO_DATA))
    for i in range(max(n_marriages, 1)):
        m = p.mariages[i] if i < len(p.mariages) else None
        txt = " — ".join(x for x in (m.get("conjoint"), m.get("date") or (
            str(m["annee"]) if m.get("annee") else None), m.get("lieu")) if x) if m else ""
        rows.append((f"Marriage {i + 1}" if n_marriages > 1 else "Marriage", _e(txt) if txt else NO_DATA))
    for role, items in _rels(p, index).items():
        rows.append((role, "<br>".join(items) if items else NO_DATA))
    return rows


FAMILY_ROWS = {"Parents", "Spouses", "Children", "Siblings", "Grandparents"}
NAME_ROWS = FAMILY_ROWS | {"Name", "Other names"}
PALETTE = ("#c8f0c8", "#ffe0a8", "#bfe0ff", "#f5c6ea", "#fff3a0", "#c9f2ef", "#ffc9c0", "#dcd2ff")


def _name_part(item: str) -> str:
    """Name of a display item such as 'Marie Doucet (1700–1750)' (HTML-unescaped, years dropped)."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", html.unescape(item)).strip()


def _name_score(x: str, y: str) -> int:
    """0 when no name part is shared; else higher is closer. Uses the library's graded name
    comparison with variants, and a single shared given name or surname is enough."""
    r = comparer_noms(_name_part(x), None, _name_part(y), None)
    if r.prenoms < NiveauNom.PARTIEL and r.noms_famille < NiveauNom.VARIANTE:
        return 0
    years = lambda t: re.findall(r"\d{4}", html.unescape(t))
    return 1 + 10 * int(r.prenoms) + int(r.noms_famille) + (5 if years(x) and years(x) == years(y) else 0)


def _pair_items(la: str, xs: list[str], ys: list[str]) -> list[tuple[int, int]]:
    """One-to-one pairs of corresponding items, best first (greedy)."""
    if la in NAME_ROWS:
        cand = [(_name_score(x, y), i, j) for i, x in enumerate(xs) for j, y in enumerate(ys)]
    else:
        cand = [(1, i, j) for i, x in enumerate(xs) for j, y in enumerate(ys)
                if x.strip().lower() == y.strip().lower()]
    out, ui, uj = [], set(), set()
    for sc, i, j in sorted((c for c in cand if c[0] > 0), key=lambda c: -c[0]):
        if i not in ui and j not in uj:
            out.append((i, j)); ui.add(i); uj.add(j)
    return out


def _mark_rows(ra: list, rb: list) -> int:
    """Colour the corresponding items of aligned rows in place: each pair gets its own colour,
    on both sides. Name rows match by name variants (even one shared name); the rest by exact text."""
    n = 0
    for k, (x, y) in enumerate(zip(ra, rb)):
        la, va, vb = x[0], x[1], y[1]
        if NO_DATA in (va, vb) or not va or not vb or la == "Tree / xref":
            continue
        sep = "<br>" if la in FAMILY_ROWS else ("; " if la == "Other names" else
                                                 (" — " if la in {f[1] for f in FACTS} or la.startswith("Marriage") else None))
        xs, ys = (va.split(sep), vb.split(sep)) if sep else ([va], [vb])
        wa, wb = list(xs), list(ys)
        for i, j in _pair_items(la, xs, ys):
            c = PALETTE[n % len(PALETTE)]; n += 1
            wa[i] = f'<span style="background:{c}">{xs[i]}</span>'
            wb[j] = f'<span style="background:{c}">{ys[j]}</span>'
        ra[k], rb[k] = (x[0], (sep or "").join(wa)), (y[0], (sep or "").join(wb))
    return n


def render_pair(pairs: list[LabelledPair], i: int, people: dict, tree_names: dict) -> str:
    pr = pairs[i]
    pa, pb = people.get(pr.a), people.get(pr.b)
    nm = max(len(pa.mariages) if pa else 0, len(pb.mariages) if pb else 0, 1)
    ra = person_rows(pa, tree_names, people, nm) if pa else [("Missing", _e(pr.a))]
    rb = person_rows(pb, tree_names, people, nm) if pb else [("Missing", _e(pr.b))]
    if pa and pb:  # same rows on both sides: drop a row only when both have no data for it
        keep = [not (x[1] == NO_DATA and y[1] == NO_DATA) for x, y in zip(ra, rb)]
        ra = [r for r, k in zip(ra, keep) if k]
        rb = [r for r, k in zip(rb, keep) if k]
    n = max(len(ra), len(rb))
    ra += [("", "")] * (n - len(ra))
    rb += [("", "")] * (n - len(rb))
    if pa and pb:
        _mark_rows(ra, rb)
    table = "".join(f"<tr><th>{_e(x[0])}</th><td>{x[1]}</td><th>{_e(y[0])}</th><td>{y[1]}</td></tr>"
                    for x, y in zip(ra, rb))
    fd = " checked" if pr.family_decisive else ""
    cur = f"<p>Saved: <b>{_e(pr.label)}</b></p>" if pr.label else ""
    prev_, next_ = max(i - 1, 0), min(i + 1, len(pairs) - 1)
    return f"""<!doctype html><meta charset="utf-8"><title>Labeller</title>
<style>body{{font:15px sans-serif;margin:1em 2em}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:3px 6px;vertical-align:top;text-align:left}}th{{background:#f4f4f4;width:8%}}
button{{font-size:1.1em;margin-right:.5em}}</style>
<p>{_e(progress(pairs))} · pair {i + 1} of {len(pairs)} ({_e(pr.pair_id)}) ·
<a href="/?i={prev_}" id="prev">&larr; prev</a> <a href="/?i={next_}" id="next">next &rarr;</a></p>
<table>{table}</table>{cur}
<form method="post" action="/label" id="f"><input type="hidden" name="i" value="{i}">
<input type="hidden" name="label" id="label">
<p><label><input type="checkbox" name="family_decisive" value="1"{fd}> family decided it</label>
 notes: <input name="notes" id="notes" size="60" value="{_e(pr.notes)}"></p>
<button name="b" value="match" onclick="L('match')">Match (m)</button>
<button name="b" value="not_match" onclick="L('not_match')">Not a match (n)</button>
<button name="b" value="unsure" onclick="L('unsure')">Unsure (u)</button></form>
<script>
function L(v){{document.getElementById('label').value=v}}
document.addEventListener('keydown',function(e){{
 if(e.target.id==='notes')return;
 var m={{m:'match',n:'not_match',u:'unsure'}}[e.key];
 if(m){{L(m);document.getElementById('f').submit()}}
 if(e.key==='ArrowLeft')location=document.getElementById('prev').href;
 if(e.key==='ArrowRight')location=document.getElementById('next').href}});
</script>"""


# ---- server --------------------------------------------------------------
def make_handler(pairs, labels_path: Path, people, tree_names):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body="", loc=None):
            self.send_response(code)
            if loc:
                self.send_header("Location", loc)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def do_GET(self):
            u = urlparse(self.path)
            if u.path != "/" or not pairs:
                return self._send(404, "nothing here")
            q = parse_qs(u.query)
            if "i" not in q:
                return self._send(302, loc=f"/?i={first_unlabelled(pairs)}")
            try:
                i = min(max(int(q["i"][0]), 0), len(pairs) - 1)
            except ValueError:
                return self._send(400, "bad index")
            self._send(200, render_pair(pairs, i, people, tree_names))

        def do_POST(self):
            if urlparse(self.path).path != "/label":
                return self._send(404, "nothing here")
            f = parse_qs(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            try:
                i = int(f["i"][0])
            except (KeyError, ValueError):
                return self._send(400, "bad index")
            if not 0 <= i < len(pairs):
                return self._send(400, "index out of range")
            if f.get("label", [""])[0] not in LABELS:
                return self._send(400, "bad label")
            set_label(pairs, i, f["label"][0], "family_decisive" in f, f.get("notes", [""])[0])
            save_labels(pairs, labels_path)
            self._send(303, loc=f"/?i={min(i + 1, len(pairs) - 1)}")

        def log_message(self, *a):
            pass
    return H


def load_tree_names(parquet_dir: str) -> dict[int, str]:
    try:
        import pandas as pd
        g = pd.read_parquet(Path(parquet_dir) / "wt_gedcom.parquet", columns=["gedcom_id", "gedcom_name"])
        return {int(a): str(b) for a, b in zip(g["gedcom_id"], g["gedcom_name"])}
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    from acadian_er.config import load_config
    from acadian_er.data import load_population
    from genealogie_acadienne.commun.voisinage import indexer
    cfg = load_config(a.config)
    rc = cfg.rq2
    cands = read_labels(rc.candidates_out)
    labels_path = Path(rc.labels_path)
    pairs = merge_labels(cands, labels_path)
    bak = backup_labels(labels_path)
    if bak:
        print(f"backup of existing labels: {bak}")
    print("loading snapshot ...")
    people = indexer(load_population(cfg))
    names = load_tree_names(cfg.data.parquet_dir)
    srv = HTTPServer(("127.0.0.1", a.port), make_handler(pairs, labels_path, people, names))
    print(f"{progress(pairs)}; open http://127.0.0.1:{a.port}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
