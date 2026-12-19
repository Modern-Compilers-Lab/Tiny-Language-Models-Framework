"""Name policies and transforms, checked against the original code they reproduce.

The originals are imported from originals/ with importlib (none of them has side effects
at import time beyond imports of tqdm/numpy/pandas):
  RQ2 generator     research_question_2/data_generation/tinypy_code_tracing_generator_parallel.py
  RQ2 renamer       research_question_2/evaluation/semantic_preserving_edits_scripts/
                    indistrebution_perturbator.py
  Aziz's generator  dry_framework_new/01_data/generate_training_snippets.py
  Zakaria + library other_models/experiments/robustness_to_variable_renaming/augment.py and
                    its lib/corpus.py (rename_document_halfvar, FreshNames), via its env.py
"""
import ast
import contextlib
import copy
import importlib.util
import io
import random
import sys
import sysconfig
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tinylm.data import Dataset, Record  # noqa: E402
from tinylm.data import names  # noqa: E402
from tinylm.data import transforms as T  # noqa: E402

RELEASE = Path(__file__).resolve().parents[1] / "originals"
RQ2 = RELEASE / "research_question_2"
OTHER_MODELS = RELEASE / "other_models/experiments/robustness_to_variable_renaming"


def load(path, name):
    if not path.exists():
        pytest.skip(f"original not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rq2_gen():
    return load(RQ2 / "data_generation/tinypy_code_tracing_generator_parallel.py", "orig_rq2_gen")


@pytest.fixture(scope="module")
def rq2_renamer():
    return load(RQ2 / "evaluation/semantic_preserving_edits_scripts/indistrebution_perturbator.py",
                "orig_rq2_renamer")


@pytest.fixture(scope="module")
def aziz():
    return load(RELEASE / "dry_framework_new/01_data/generate_training_snippets.py", "orig_aziz")


@pytest.fixture(scope="module")
def zakaria():
    """(augment module, library corpus module)."""
    if not OTHER_MODELS.exists():
        pytest.skip("Zakaria's experiments not found")
    sys.path.insert(0, str(OTHER_MODELS))
    try:
        import augment
        import env
        return augment, env.lib_module("corpus")
    finally:
        sys.path.remove(str(OTHER_MODELS))


def original_generator(module, q, workers=1, worker=0):
    module.rarity = q                                  # the original's module-level knob
    parallel = module.ParallelTinyPyCodeTracingGenerator(10)
    return module.TinyPyGenerator2(copy.deepcopy(parallel.arr), parallel.cte, 5, workers, worker)


def tinypy_programs(module, n, q=0.8, seed=11):
    """n (code, trace) pairs from the original RQ2 generator and tracer."""
    random.seed(seed)
    gen, tracer, out = original_generator(module, q), module.TinyPyCodeTracer(), []
    while len(out) < n:
        code = gen.generate_code_snippet().strip("\n")
        full, error, _ = tracer.trace_snippet(code)
        if error is None:
            out.append((code, full[len(code) + 1:]))
    return out


# ================================================================== coverage = RQ2 generator
def test_lcg_multiplier_is_the_originals(rq2_gen):
    parallel = rq2_gen.ParallelTinyPyCodeTracingGenerator(10)
    for L in range(2, 6):
        assert names.lcg_multiplier(26 ** L) == 53 == parallel.arr[L - 1][2]


@pytest.mark.parametrize("q,workers,worker", [
    (0.001, 1, 0), (0.01, 1, 0), (0.1, 1, 0), (0.8, 1, 0), (0.1, 4, 3), (0.001, 64, 5),
    (0.01, 64, 63), (0.4, 64, 17)])
def test_coverage_matches_rq2_generator(rq2_gen, q, workers, worker):
    original = original_generator(rq2_gen, q, workers, worker)
    random.seed(7)
    expected = [original.generate_string(list(names.ALPHABET), list(names.TINYPY_RESERVED), 0)
                for _ in range(4000)]
    policy = names.coverage(q, lengths=(1, 2, 3, 4, 5), rng=random.Random(7),
                            workers=workers, worker=worker)
    assert [policy.choose(i, {}) for i in range(4000)] == expected


def test_coverage_names_are_the_first_share_of_the_orbit():
    q, L = 0.01, 3
    limit = int(26 ** L * q)                                       # 175 names of length 3
    policy = names.coverage(q, lengths=(L,), seed=0)
    drawn = {policy.choose(i, {}) for i in range(2000)}
    expected = {names.orbit_name(L, k) for k in range(limit)} - names.TINYPY_RESERVED
    assert drawn == expected
    assert all(policy.produces(n) for n in drawn)
    assert sum(policy.produces(names.int_to_string(x, L)) for x in range(26 ** L)) == len(expected)


def test_coverage_skips_used_names():
    used = {names.orbit_name(2, k) for k in range(1, 5)}
    policy = names.coverage(0.5, lengths=(2,), seed=0)
    assert policy.choose(0, {"used": used}) == names.orbit_name(2, 5)


# ================================================================== reserved = RQ2 renamer
def test_reserved_start_state_is_the_renamers_template(rq2_renamer):
    template = rq2_renamer.VariableRenamer().arr
    policy = names.reserved()
    for L in range(2, 6):
        assert policy.state[L] == template[L - 1][:2]
        assert names.RQ2_RENAMER_START[L] == policy.starts[L]


def test_reserved_matches_rq2_renamer(rq2_renamer):
    original = rq2_renamer.VariableRenamer(mode="all")
    random.seed(564)
    with contextlib.redirect_stdout(io.StringIO()):        # the original prints every call
        expected = [original.generate_string(original.reserved_words) for _ in range(3000)]
    policy = names.reserved(rng=random.Random(564))
    assert [policy.choose(i, {}) for i in range(3000)] == expected   # wraps for length 2


def test_reserved_is_disjoint_from_coverage_up_to_85_percent():
    train, test = names.coverage(0.85), names.reserved()
    for L in (2, 3):
        all_names = [names.int_to_string(x, L) for x in range(26 ** L)]
        assert not any(train.produces(n) and test.produces(n) for n in all_names)
    names.coverage(0.85).reserved()
    with pytest.raises(ValueError):
        names.coverage(0.86).reserved()


def test_rename_reproduces_test_prep_names(rq2_gen, rq2_renamer):
    """test_prep.py: one VariableRenamer for the whole set, global random seeded with 564,
    ast rename + unparse. Ours gives every snippet the same new names; which variable gets which
    name differs, because the original walks a set (order depends on PYTHONHASHSEED) and we use
    first appearance."""
    programs = tinypy_programs(rq2_gen, 150)
    original = rq2_renamer.VariableRenamer(mode="all")
    policy = names.reserved(rng=random.Random(564))
    random.seed(564)
    for code, trace in programs:
        tree = ast.parse(code)
        old = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})
        with contextlib.redirect_stdout(io.StringIO()):
            renamed_tree = original.rename(tree)
        theirs = {n.id for n in ast.walk(renamed_tree) if isinstance(n, ast.Name)}
        record = T.python_record(code, target=trace)
        ours = T.rename(record, policy)
        new = sorted({s.name for s in ours.spans})
        assert set(new) == theirs and len(new) == len(old)
        # same program up to the name assignment: rename the original with our mapping
        mapping = {s.name: t.name for s, t in zip(record.spans, ours.spans)}
        for node in ast.walk(tree := ast.parse(code)):
            if isinstance(node, ast.Name):
                node.id = mapping[node.id]
        assert ast.unparse(tree) == ast.unparse(ast.parse(ours.code))


def test_rename_updates_the_trace_exactly(rq2_gen):
    """Renaming code + trace with spans gives the trace the tracer makes for the renamed code."""
    tracer = rq2_gen.TinyPyCodeTracer()
    policy = names.coverage(0.3, seed=1)
    for code, trace in tinypy_programs(rq2_gen, 200, seed=5):
        out = T.rename(T.python_record(code, target=trace), policy)
        full, error, _ = tracer.trace_snippet(out.code)
        assert error is None and full == out.code + "\n" + out.target
        for s in out.spans + out.target_spans:
            assert s.text(out.target if s in out.target_spans else out.code) == s.name


# ================================================================== window = Aziz
@pytest.mark.parametrize("q,part", [(0.005, "id"), (0.1, "id"), (0.8, "id"), (None, "ood")])
def test_window_matches_aziz(aziz, q, part):
    sampler = aziz.NameSampler(q if q else 0.1, kind=part)
    lengths = random.Random(3)
    for snippet in range(300):
        lens = [lengths.randint(2, 5) for _ in range(lengths.randint(1, 8))]
        if any(lens.count(L) > sampler.capacity[L] for L in lens):
            continue                                   # Aziz's skeletons never need this
        expected = aziz.assign_names(lens, sampler, random.Random(snippet))
        policy = names.window(q, part, rng=random.Random(snippet))
        used, got = set(), []
        for L in lens:
            got.append(policy.choose(0, {"length": L, "used": used}))
            used.add(got[-1])
        assert got == expected


def test_aziz_ood_window_is_the_rq2_reserve_minus_one_position():
    """Aziz's OOD names = orbit positions [m - floor(.15m), m); the RQ2 renamer's also include
    position m - floor(.15m) - 1 (its start state, returned after the first wrap)."""
    ood, rq2 = names.window(part="ood"), names.reserved()
    for L in (2, 3):
        m = 26 ** L
        start = names.RQ2_RENAMER_START[L]
        extra = names.orbit_name(L, start)
        both = [names.int_to_string(x, L) for x in range(m)]
        assert {n for n in both if rq2.produces(n)} - {n for n in both if ood.produces(n)} \
            == ({extra} - names.TINYPY_RESERVED)


# ================================================================== fresh = library FreshNames
@pytest.mark.parametrize("key,shard,n_shards", [(0xC0FFEE, 0, 1), (2, 0, 1), (7, 3, 8)])
def test_fresh_matches_library(zakaria, key, shard, n_shards):
    _, corpus = zakaria
    original, ours = corpus.FreshNames(shard, n_shards, key), names.fresh(key, shard, n_shards)
    u = random.Random(key)
    for _ in range(3000):
        x = u.random()
        assert ours.choose(0, {"u": x}) == original.next(x)


# ================================================================== halfvar = library + Zakaria
HALFVAR_FIXTURES = [
    '''def f(a, b):
    total = a + b
    for i in range(b):
        total += i
    return total
''',
    '''import os
from math import sqrt as root

GLOBAL = 3

def outer(path, depth=2):
    values = [root(v) for v in range(depth)]
    def inner(x):
        y = x * depth
        return y + len(values)
    class Box:
        size = 4
        def get(self, k):
            return self.size + k
    lam = lambda q: q + depth
    result = inner(path) + lam(1) + Box().get(GLOBAL)
    return os.path.join(str(result), "%s" % path)

def caller(width, height):
    area = width * height
    return outer(path=area)

async def fetch(url, retries=3):
    attempt = 0
    while attempt < retries:
        attempt += 1
        async with session(url) as resp:
            data = await resp.read()
    return data
''',
    '''def g(n):
    global GLOBAL
    GLOBAL = n
    count = 0
    def h():
        nonlocal count
        count += 1
        n = 5
        return n
    try:
        h()
    except ValueError as err:
        print(err)
    with open("f") as fh, open("g") as gh:
        line = fh.read() + gh.read()
    return f"{count} {line!r}"

def année(x):
    año = x + 1
    return año
''',
    '''def single(only):
    return only

def two(a):
    def a_inner():
        a = 1
        return a
    return a
''',
    "def broken(:\n    pass\n",
    "x = 1\ny = x + 2\n",
]


def stdlib_fixtures():
    """Real files: a few modules of the Python standard library."""
    root = Path(sysconfig.get_paths()["stdlib"])
    files = ["textwrap.py", "string/__init__.py", "json/decoder.py", "json/encoder.py", "glob.py",
             "fnmatch.py", "shlex.py", "colorsys.py", "heapq.py", "bisect.py", "base64.py",
             "difflib.py", "ast.py"]
    return [(root / f).read_text() for f in files if (root / f).exists()]


@pytest.mark.parametrize("mix_frac", [0.5, 0.2, 1.0])
def test_halfvar_matches_library(zakaria, mix_frac):
    _, corpus = zakaria
    for k, code in enumerate(HALFVAR_FIXTURES + stdlib_fixtures()):
        expected = corpus.rename_document_halfvar(code, corpus.FreshNames(key=k),
                                                  random.Random(k).random, mix_frac=mix_frac)
        out = T.rename_halfvar(code, names.fresh(key=k), random.Random(k).random, mix_frac)
        got = (out.code, out.meta["rename_status"], out.meta["renamed_variables"],
               out.meta["renamed_sites"])
        assert got == expected, f"fixture {k}"


@pytest.mark.parametrize("mode", ["random", "exchange", "familiar"])
def test_halfvar_matches_zakaria_conditions(zakaria, mode):
    augment, _ = zakaria
    pool = [w for w in names.NATURAL_WORDS if len(w) > 1]
    for seed in (2, 5):
        for k, code in enumerate(HALFVAR_FIXTURES + stdlib_fixtures()):
            chooser = augment.Chooser(mode, seed, pool if mode == "familiar" else None)
            expected = augment.rename_document(code, chooser, augment.document_stream(code, seed))
            policy = names.condition(mode, seed, pool)
            out = T.rename_halfvar(code, policy, T.document_stream(code, seed),
                                   exclude_nested=True)
            got = (out.code, out.meta["rename_status"], out.meta["renamed_variables"],
                   out.meta["renamed_sites"])
            assert got == expected, f"{mode} seed {seed} fixture {k}"


def test_document_stream_matches_zakaria(zakaria):
    augment, _ = zakaria
    code = HALFVAR_FIXTURES[0]
    a, b = augment.document_stream(code, 2), T.document_stream(code, 2)
    assert [a() for _ in range(10)] == [b() for _ in range(10)]


def test_function_variables_spans_point_at_names():
    for code in HALFVAR_FIXTURES[:4] + stdlib_fixtures()[:3]:
        record, status = T.python_function_variables(code)
        assert status == "ok"
        for s in record.spans:
            assert s.text(code) == s.name == record.meta["variable_names"][s.id]


# ================================================================== transforms on plain Python
def test_python_variable_spans_skip_non_variables():
    code = ("import os\nfrom m import k as kk\n"
            "def f(a, b=1):\n    c = a + b + kk\n    return os.path.join(c.real, print(a))\n"
            "for i in range(3):\n    f(i, b=2)\n")
    found = {s.name for s in T.python_variable_spans(code)}
    assert found == {"a", "c", "i"}       # b is a keyword argument at a call site


def test_rename_is_consistent_and_does_not_collide():
    rec = T.python_record("ab = 1\ncd = ab + 2\nif cd > ab:\n\tef = cd - ab\n")
    used = {"ab", "cd", "ef"}
    for seed in range(20):
        out = T.rename(rec, names.pool(4, seed=seed))
        new = {s.id: s.name for s in out.spans}
        assert len(set(new.values())) == 3
        for s in out.spans:
            assert s.text(out.code) == new[s.id]
        assert not (set(new.values()) & used) or out.code == rec.code


def test_rename_which_and_exchange():
    rec = T.python_record("a = 1\nb = a + 2\nc = b\n")
    assert T.rename(rec, names.from_list(["zz"], seed=0), which=[1]).code == "a = 1\nzz = a + 2\nc = zz\n"
    out = T.rename(rec, names.exchange(seed=2))
    assert sorted(s.name for s in out.spans if s.occurrence == 0) == ["a", "b", "c"]
    assert all(s.name != t.name for s, t in zip(rec.spans, out.spans))


def test_rename_dataset_and_string():
    data = Dataset([T.python_record("x = 1\n"), T.python_record("y = 2\nz = y\n")])
    out = T.rename(data, names.coverage(0.5, seed=0))
    assert len(out) == 2 and all(r.code != d.code for r, d in zip(out, data))
    assert T.rename("q = 3\n", names.from_list(["w"])).code == "w = 3\n"


def test_unseen_pool_natural():
    train = names.coverage(0.2, lengths=(2, 3))
    test = names.unseen(of=train, seed=0)
    for i in range(200):
        n = test.choose(i, {"old_name": "abc"})
        assert len(n) == 3 and not train.produces(n)
    fixed = names.pool(5, seed=1)
    assert fixed.names == names.pool(5, seed=1).names and len(fixed.names) == 5
    assert all(fixed.choose(i, {}) in fixed.names for i in range(20))
    nat = names.natural(seed=0)
    assert nat.choose(0, {"used": {"count"}}) in names.NATURAL_WORDS
    assert names.unseen(of={"ab"}, same_length=True, seed=0).choose(0, {"old_name": "xy"}) != "ab"


def test_change_literals():
    rec = T.python_record("x = 5\ny = x + 120\nz = -7\n")
    out = T.change_literals(rec, 0)
    old = [s.text(rec.code) for s in T.python_literal_spans(rec.code)]
    new = [s.text(out.code) for s in T.python_literal_spans(out.code)]
    assert [len(a) for a in old] == [len(b) for b in new] and all(a != b for a, b in zip(old, new))
    assert [s.text(out.code) for s in out.spans] == [s.text(rec.code) for s in rec.spans]
    with pytest.raises(ValueError):
        T.change_literals(Record("x = 1\n", target="x?1"), 0)


# ================================================================== robustness of policies
def test_coverage_raises_when_every_name_is_used():
    policy = names.coverage(0.001, lengths=(2,), seed=0)      # one name of length 2
    first = policy.choose(0, {})
    with pytest.raises(RuntimeError):
        policy.choose(1, {"used": {first}})


def test_window_without_length_draws_one():
    policy = names.window(0.1, seed=0)
    n = policy.choose(0, {})
    assert 2 <= len(n) <= 5 and policy.produces(n)


def test_exchange_needs_old_names():
    with pytest.raises(ValueError):
        names.exchange().choose_all([0, 1], {"used": set()})


def test_policies_work_with_the_tinypy_generator():
    """tinylm.data.tinypy.generate passes no old names; every policy that can name a fresh
    skeleton must work with its context."""
    tinypy = pytest.importorskip("tinylm.data.tinypy")
    policies = [names.coverage(0.1, seed=0), names.reserved(seed=0), names.window(0.1, seed=0),
                names.pool(50, seed=0), names.natural(seed=0), names.fresh(key=1),
                names.familiar([w for w in names.NATURAL_WORDS if len(w) > 1]),
                names.unseen(of=names.coverage(0.1), seed=0)]
    for policy in policies:
        ds = tinypy.generate("alpha", n=20, seed=3, names=policy)
        assert len(ds) == 20


def test_read_all_joins_runs_with_the_old_and_the_new_column_name(monkeypatch):
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "questions" / "names"))
    import runner
    from tinylm import profile, results
    both = pd.DataFrame(dict(run=["a", "b"], analysis=["gate", None], experiment=[None, "gate"], value=[1, 2]))
    tables = {"both.csv": both, "old.csv": both[["run", "analysis", "value"]].head(1)}
    monkeypatch.setattr(results, "read", lambda name, which: tables[name].copy())
    monkeypatch.setattr(profile, "smoke", lambda: False)
    table = runner.read_all(["both.csv", "old.csv"])
    assert table.experiment.tolist() == ["gate"] * 3 and "analysis" not in table
