import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codelab.data import Dataset, Record, Span


def make():
    code = "x = 5\ny = x + 1\n"
    spans = [Span("variable", 0, 1, name="x", id=0, occurrence=0),
             Span("variable", 6, 7, name="y", id=1, occurrence=0),
             Span("variable", 10, 11, name="x", id=0, occurrence=1),
             Span("statement", 6, 15, id=1)]
    return Record(code, spans, meta={"source": "test"})


def test_rename_keeps_spans():
    r = make()
    edits = [(s.start, s.end, "alpha" if s.id == 0 else "b") for s in r.spans_of("variable")]
    new = r.replace(edits)
    assert new.code == "alpha = 5\nb = alpha + 1\n"
    for s in new.spans_of("variable"):
        assert s.text(new.code) == ("alpha" if s.id == 0 else "b")
    stmt = new.spans_of("statement")[0]
    assert stmt.text(new.code) == "b = alpha + 1"   # enclosing span grows


def test_partial_overlap_is_error():
    r = make()
    try:
        r.replace([(5, 8, "zz")])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_dataset_roundtrip_and_split(tmp_path):
    ds = Dataset([make() for _ in range(10)])
    path = ds.save(tmp_path / "records.jsonl.gz")
    back = Dataset.open(tmp_path)
    assert len(back) == 10 and back[0].spans == ds[0].spans and back.store_key == ds.store_key
    keyed = Dataset([Record(str(i), meta={"skeleton": i // 2}) for i in range(10)])
    a, b = keyed.split([0.6, 0.4], key=lambda r: r.meta["skeleton"])
    assert len(a) + len(b) == 10
    assert not ({r.meta["skeleton"] for r in a} & {r.meta["skeleton"] for r in b})
    assert len(ds.sample(5, stride=True)) == 5
