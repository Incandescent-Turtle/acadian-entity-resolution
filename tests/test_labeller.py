import importlib.util
import sys
from pathlib import Path

import pytest

from genealogie_acadienne import Personne
from genealogie_acadienne.commun.voisinage import indexer

from acadian_er.rq2.labels import LabelledPair, read_labels

spec = importlib.util.spec_from_file_location("labeller_serve", Path(__file__).parents[1] / "labeller" / "serve.py")
srv = importlib.util.module_from_spec(spec)
sys.modules["labeller_serve"] = srv
spec.loader.exec_module(srv)


def person(tree, xref, name, parents=()):
    return Personne(tree_id=tree, person_id=xref, nom_complet=name, nom_norm=name.lower(), sexe="M",
                    faits={"BIRT": 1700}, dates={"BIRT": "ABT 1700"}, lieux={"BIRT": "Port-Royal"},
                    parents=list(parents))


def pairs3():
    return [LabelledPair(f"p{i}", 1, f"I{i}", 2, f"J{i}", source="s") for i in range(3)]


def test_save_resume_overwrite(tmp_path):
    path = tmp_path / "labels.jsonl"
    ps = pairs3()
    srv.set_label(ps, 0, "match", True, " ok ")
    srv.save_labels(ps, path)
    again = srv.merge_labels(pairs3(), path)
    assert again[0].label == "match" and again[0].family_decisive and again[0].notes == "ok"
    srv.set_label(again, 0, "not_match", False, "")
    srv.save_labels(again, path)
    assert read_labels(path)[0].label == "not_match"
    assert not list(tmp_path.glob("*.tmp"))


def test_unlabelled_first_and_progress():
    ps = pairs3()
    ps[0].label = "match"
    assert srv.first_unlabelled(ps) == 1
    assert srv.progress(ps) == "1 / 3 labelled"


def test_render_contains_both():
    mother = person(1, "I9", "Marie Mere")
    a = person(1, "I0", "Jean Alpha", parents=[{"nom": "Marie Mere", "nom_norm": "m", "naissance": 1670, "person_id": "I9"}])
    b = person(2, "J0", "Jehan Beta")
    idx = indexer([a, b, mother])
    html = srv.render_pair(pairs3(), 0, idx, {1: "Tree One"})
    for s in ("Jean Alpha", "Jehan Beta", "Tree One", "Marie Mere", "Port-Royal"):
        assert s in html


def test_orphan_saved_labels_refuse_start(tmp_path):
    path = tmp_path / "labels.jsonl"
    ps = pairs3()
    srv.set_label(ps, 2, "match", False, "")
    srv.save_labels(ps, path)
    with pytest.raises(SystemExit, match="1 saved label"):
        srv.merge_labels(ps[:2], path)


def test_backup_labels(tmp_path):
    path = tmp_path / "labels.jsonl"
    assert srv.backup_labels(path) is None
    srv.save_labels(pairs3(), path)
    bak = srv.backup_labels(path)
    assert bak.read_text() == path.read_text() and ".bak-" in bak.name


def test_post_index_validation(tmp_path):
    import io
    ps = pairs3()
    path = tmp_path / "labels.jsonl"
    H = srv.make_handler(ps, path, {}, {})

    def post(i):
        h = object.__new__(H)           # no socket: drive do_POST directly
        body = f"i={i}&label=match".encode()
        h.path, h.headers = "/label", {"Content-Length": str(len(body))}
        h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
        codes = []
        h.send_response = codes.append
        h.send_header = lambda *a: None
        h.end_headers = lambda: None
        h.do_POST()
        return codes[0]
    assert post(-1) == 400 and post(3) == 400 and post("x") == 400
    assert all(p.label is None for p in ps) and not path.exists()
    assert post(1) == 303 and ps[1].label == "match" and path.exists()


def test_render_is_blind():
    a, b = person(1, "I0", "Jean Alpha"), person(2, "J0", "Jehan Beta")
    ps = [LabelledPair("p0", 1, "I0", 2, "J0", source="SECRETSRC", other_sources=["OTHERSRC"],
                       same_tree=True, name_relation="LEVELX")]
    html = srv.render_pair(ps, 0, indexer([a, b]), {1: "Tree One", 2: "Tree Two"})
    assert "Tree One" in html and "Tree Two" in html
    for hidden in ("same tree", "same_tree", "SECRETSRC", "OTHERSRC", "LEVELX"):
        assert hidden not in html


def test_rows_align_when_a_fact_is_missing():
    a = person(1, "I0", "Jean Alpha")
    b = person(2, "J0", "Jehan Beta")
    b.mariages = [{"conjoint": "Anne X", "date": "1720", "lieu": "Beaubassin"},
                  {"conjoint": "Rose Y", "date": "1730"}]
    ra = srv.person_rows(a, {}, indexer([a, b]), 2)
    rb = srv.person_rows(b, {}, indexer([a, b]), 2)
    assert [r[0] for r in ra] == [r[0] for r in rb]
    marriages = [v for lab, v in ra if lab.startswith("Marriage")]
    assert len(marriages) == 2 and all("NO DATA" in v for v in marriages)
    assert any("NO DATA" in v for lab, v in ra if lab == "Death")


def test_row_missing_on_both_sides_is_dropped():
    a = person(1, "I0", "Jean Alpha")
    b = person(2, "J0", "Jehan Beta")
    b.faits["DEAT"] = 1760
    html = srv.render_pair(pairs3(), 0, indexer([a, b]), {})
    assert "<th>Burial</th>" not in html and "<th>Marriage</th>" not in html
    assert "<th>Death</th>" in html and "NO DATA" in html
