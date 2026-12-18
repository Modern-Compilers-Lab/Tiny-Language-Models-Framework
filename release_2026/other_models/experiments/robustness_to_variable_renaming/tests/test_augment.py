"""Tests of the training conditions that differ only in the new names (augment.py)."""

import ast
import json
import random

import pytest

SOURCES = [
    '''
def outer(values, scale):
    total = 0
    factor = scale * 2
    def inner(item):
        total = item * factor
        return total + 1
    for item in values:
        total += inner(item)
    result = [item * factor for item in values]
    pairs = {key: key * factor for key in range(3)}
    return total, result, factor, sorted(pairs.items())
''',
    '''
def mean_of(rows, column, default=None):
    count = 0
    acc = 0.0
    for row in rows:
        cell = row[column]
        if cell is None:
            continue
        acc += cell
        count += 1
    ratio = acc / count if count else default
    return ratio, count, acc


def scale_all(items, by):
    out = []
    for entry in items:
        out.append(entry * by)
    helper = lambda entry: entry + by
    return out, [helper(x) for x in out]
''',
]
CALLS = [("outer", ([1, 2, 3], 3)), ("mean_of", ([{"a": 1}, {"a": None}, {"a": 4}], "a")),
         ("scale_all", ([1, 2], 5))]


def run_all(code):
    space = {}
    exec(compile(code, "<test>", "exec"), space)
    return [space[name](*args) for name, args in CALLS if name in space]


POOL = ["value", "data", "name", "result", "index", "key", "node", "args", "path", "text", "size", "item2",
        "first", "last", "line", "word", "temp", "flag"]


def chooser(mode, seed=2):
    from augment import Chooser

    return Chooser(mode, seed, POOL if mode == "familiar" else None)


def changed_spans(original, treated):
    """Byte spans of the identifiers that differ."""
    import env

    C = env.lib_module("corpus")
    _, before, _ = C._scan(original.encode())
    _, after, _ = C._scan(treated.encode())
    assert len(before) == len(after)
    return [i for i, (x, y) in enumerate(zip(before, after)) if x[2] != y[2]]


@pytest.mark.parametrize("seed", [0, 1, 2, 7])
def test_random_condition_is_the_library_high_diversity_corpus(seed):
    import env
    from augment import Chooser, document_stream, rename_document

    C = env.lib_module("corpus")
    for code in SOURCES:
        ours = rename_document(code, Chooser("random", seed), document_stream(code, seed), exclude_nested=False)
        theirs = C.rename_document_halfvar(code, C.FreshNames(key=seed), document_stream(code, seed))
        assert ours == theirs


@pytest.mark.parametrize("mode", ["random", "exchange", "familiar"])
@pytest.mark.parametrize("mix", [0.5, 1.0])
def test_every_condition_keeps_what_the_program_does(mode, mix):
    from augment import document_stream, rename_document

    for seed in range(12):
        for code in SOURCES:
            new, status, names, sites = rename_document(code, chooser(mode, seed), document_stream(code, seed), mix)
            assert status in ("renamed", "no_names")
            ast.parse(new)
            assert run_all(new) == run_all(code)


def test_conditions_rename_the_same_variables():
    from augment import document_stream, rename_document

    for seed in range(12):
        for code in SOURCES:
            spans = {}
            for mode in ("random", "exchange", "familiar"):
                new, _, _, _ = rename_document(code, chooser(mode, seed), document_stream(code, seed))
                spans[mode] = set(changed_spans(code, new))
            assert spans["random"] == spans["familiar"]
            # The exchange may pair a single chosen local with a second one.
            assert spans["random"] <= spans["exchange"]


def test_exchange_only_moves_the_function_own_names_and_familiar_names_are_new():
    from augment import document_stream, rename_document

    def words(code):
        tree = ast.parse(code)
        return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {
            n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}

    for seed in range(12):
        for code in SOURCES:
            new, _, _, _ = rename_document(code, chooser("exchange", seed), document_stream(code, seed))
            assert words(new) == words(code)
            new, _, names, _ = rename_document(code, chooser("familiar", seed), document_stream(code, seed))
            added = words(new) - words(code)
            assert added and added <= set(POOL)
            # Every familiar name of a document is new to it, and used for one variable only.
            assert not added & set(__import__("re").findall(r"[A-Za-z_][A-Za-z0-9_]*", code))


def test_locals_bound_again_in_a_nested_function_are_never_chosen_outside_it():
    from augment import document_stream, rename_document

    code = SOURCES[0]
    for seed in range(12):
        for mode in ("random", "exchange", "familiar"):
            new, _, _, _ = rename_document(code, chooser(mode, seed), document_stream(code, seed), 1.0)
            outer = ast.parse(new).body[0]
            # "total" and "item" are bound again by the inner function: in the outer one they keep
            # their names (the first statement and the loop target).
            assert outer.body[0].targets[0].id == "total"
            loop = next(s for s in outer.body if isinstance(s, ast.For))
            assert loop.target.id == "item"
            assert run_all(new) == run_all(code)


def test_exchange_keeps_names_that_are_not_ascii():
    from augment import document_stream, rename_document

    code = "def f(año, mes):\n    total = año * 12 + mes\n    return total, año\n"
    for seed in range(8):
        new, status, _, _ = rename_document(code, chooser("exchange", seed), document_stream(code, seed), 1.0)
        assert status == "renamed" and "año" in new
        space = {}
        exec(compile(new, "<test>", "exec"), space)
        exec(compile(code, "<test>", "exec"), space.setdefault("_orig", {}))
        assert space["f"](2, 3) == space["_orig"]["f"](2, 3)


def test_derangement():
    from augment import derangement

    for seed in range(20):
        mapping = derangement(["a", "b", "c"], random.Random(seed))
        assert sorted(mapping.values()) == ["a", "b", "c"] and all(k != v for k, v in mapping.items())
    assert derangement(["a", "b"], random.Random(0)) == {"a": "b", "b": "a"}


@pytest.mark.parametrize("mode", ["plain", "random", "exchange", "familiar"])
def test_transform_writes_the_first_rows_and_a_manifest(tmp_path, mode):
    from augment import transform

    source = tmp_path / "in.jsonl"
    with open(source, "w") as f:
        for i in range(6):
            f.write(json.dumps(dict(id=i, code=SOURCES[i % 2])) + "\n")
    lexicon = tmp_path / "lexicon"
    lexicon.mkdir()
    (lexicon / "variables.json").write_text(json.dumps(
        {"value": 90, "data": 80, "name": 70, "result": 60, "print": 50, "self": 40, "index": 30}))
    out = tmp_path / "out.jsonl"
    report = transform(source, out, mode, rows=4, seed=2, lexicon=lexicon if mode == "familiar" else None)
    rows = [json.loads(line) for line in open(out)]
    assert [r["id"] for r in rows] == [0, 1, 2, 3] and report["rows"] == 4
    assert json.loads(open(str(out) + ".manifest.json").read())["mode"] == mode
    if mode == "plain":
        assert all(r["code"] == SOURCES[r["id"] % 2] for r in rows) and report["changed"] == 0
    else:
        assert report["changed"] == 4 and report["renamed_bindings"] > 0
        for r in rows:
            assert run_all(r["code"]) == run_all(SOURCES[r["id"] % 2])


@pytest.mark.parametrize("mode", ["plain", "random", "exchange", "familiar"])
def test_parallel_blocks_give_the_same_corpus(tmp_path, mode):
    """Workers on blocks of rows: the same rows in the same order and the same renamed
    variables; only the random strings differ (each worker has its own shard of names)."""
    from augment import transform

    source = tmp_path / "in.jsonl"
    with open(source, "w") as f:
        for i in range(7):
            f.write(json.dumps(dict(id=i, code=SOURCES[i % 2].replace("outer", "outer%d" % i))) + "\n")
            if i == 3:
                f.write("\n")
    lexicon = tmp_path / "lexicon"
    lexicon.mkdir()
    (lexicon / "variables.json").write_text(json.dumps({n: 100 - i for i, n in enumerate(POOL)}))
    outputs = {}
    for workers in (1, 3):
        out = tmp_path / ("out%d.jsonl" % workers)
        report = transform(source, out, mode, rows=6, seed=2, lexicon=lexicon if mode == "familiar" else None,
                           workers=workers)
        assert report["rows"] == 6 and report["workers"] == workers
        outputs[workers] = [json.loads(line) for line in open(out)]
        assert not list(tmp_path.glob("out%d.part*" % workers))
    one, three = outputs[1], outputs[3]
    assert [r["id"] for r in one] == [r["id"] for r in three] == list(range(6))
    if mode == "random":
        for a, b in zip(one, three):
            original = SOURCES[a["id"] % 2].replace("outer", "outer%d" % a["id"])
            assert changed_spans(original, a["code"]) == changed_spans(original, b["code"])
        fresh = [set(__import__("re").findall(r"\b[a-z]{5,8}\b", r["code"])) for r in three]
        # Names given in different blocks never coincide.
        assert not (fresh[0] & fresh[5]) - set(__import__("re").findall(r"\b[a-z]{5,8}\b", SOURCES[0] + SOURCES[1]))
    else:
        assert one == three


def test_frequent_pool_skips_builtins_and_special_names(tmp_path):
    from augment import frequent_pool

    (tmp_path / "variables.json").write_text(json.dumps({"self": 9, "print": 8, "data": 7, "__x__": 6, "os": 5,
                                                          "value": 4}))
    assert frequent_pool(tmp_path, 10) == ["data", "value"]
