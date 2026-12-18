"""halfvar and highdiv in parallel: same output for any number of workers, unique names, same behaviour."""
import json
import re
from pathlib import Path

import pytest

SOURCE = '''def total{i}(values, scale):
    result = 0
    for item in values:
        result += item * scale
    return result


def outer{i}(text):
    parts = text.split()
    def inner(size):
        return [p for p in parts if len(p) > size]
    return inner(2)
'''


def write(path, n):
    with open(path, "w") as f:
        for i in range(n):
            f.write(json.dumps(dict(id=i, code=SOURCE.format(i=i))) + "\n")
            if i == 5:
                f.write("\n")                       # blank lines are skipped


def call(code, i):
    space = {}
    exec(code, space)                               # noqa: S102 (our own fixture)
    return space[f"total{i}"]([1, 2, 3], 4), space[f"outer{i}"]("a bbb cccc")


@pytest.mark.parametrize("mode", ["halfvar", "highdiv"])
@pytest.mark.parametrize("n", [3, 150])             # fewer and more rows than blocks
def test_workers_do_not_change_the_output(tmp_path, mode, n):
    from transform import transform

    source = tmp_path / "in.jsonl"
    write(source, n)
    texts = []
    for workers in (1, 3):
        out = tmp_path / f"out{workers}.jsonl"
        report = transform(source, out, mode, seed=2, workers=workers)
        assert report["rows"] == report["changed"] == n
        texts.append(out.read_text())
    assert texts[0] == texts[1]
    assert not list(tmp_path.glob("*.part*")) and not list(tmp_path.glob("*.tmp"))


def test_rows_order_names_and_behaviour(tmp_path):
    from transform import transform

    source, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write(source, 150)
    transform(source, out, "highdiv", workers=2)
    rows = [json.loads(line) for line in open(out)]
    assert [r["id"] for r in rows] == list(range(150))
    known = set(re.findall(r"\w+", SOURCE))
    seen = set()
    for r in rows:
        assert call(r["code"], r["id"]) == call(SOURCE.format(i=r["id"]), r["id"])
        new = {w for w in re.findall(r"[a-z]+", r["code"]) if w not in known and w not in ("total", "outer")}
        assert new and not new & seen               # no name is given in two documents
        seen |= new


def test_halfvar_renames_about_half(tmp_path):
    from transform import transform

    source = tmp_path / "in.jsonl"
    write(source, 150)
    half = transform(source, tmp_path / "half.jsonl", "halfvar")["renamed_bindings"]
    full = transform(source, tmp_path / "full.jsonl", "highdiv")["renamed_bindings"]
    assert 0.4 < half / full < 0.65


def test_plain_copies_the_code(tmp_path):
    from transform import transform

    source, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write(source, 4)
    assert transform(source, out, "plain")["changed"] == 0
    assert [json.loads(x)["code"] for x in open(out)] == [SOURCE.format(i=i) for i in range(4)]
    with pytest.raises(ValueError):
        transform(source, source, "halfvar")
