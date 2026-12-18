"""TinyPy: legacy generators reproduce the original scripts byte for byte (G-D1), measured
diversity equals the original's printed numbers (G-D4), and the native generator keeps its three
stages apart. CPU only; the whole file runs in well under a minute."""
import ast
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from codelab.data import Dataset  # noqa: E402
from codelab.data import tinypy as tp  # noqa: E402
from codelab.data.tinypy.grammar import number_team  # noqa: E402
from codelab.data.tinypy import legacy  # noqa: E402

PYTHON = sys.executable
N, PROCS = 200, 4


def run_script(args, cwd, prelude=None):
    """Run an original script (unchanged) in its own process, as its authors did."""
    if prelude is None:
        command = [PYTHON] + [str(a) for a in args]
    else:
        command = [PYTHON, "-c", prelude]
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600)
    return done.stdout


def joined(ds):
    return "".join(tp.to_texts(ds, "trace"))


# ------------------------------------------------------------------ G-D1: Ibrahim
@pytest.mark.parametrize("script,rarity", [("alpha", 0.8), ("beta", 0.01),
                                           ("deeper_nesting", None), ("mixed_ops", None)])
def test_rq_matches_original_script(tmp_path, script, rarity):
    """The script itself (real multiprocessing pool) vs generate_rq: same bytes."""
    run_script([legacy.rq_script(script), "--num-processes", PROCS, "--num-snippets", N], tmp_path)
    original = (tmp_path / "data" / "raw_ID.txt").read_text()
    ds = legacy.generate_rq(N, rarity=rarity, num_processes=PROCS, script=script)
    assert len(ds) >= N
    assert joined(ds) == original


def test_rq_other_rarity_matches_original(tmp_path):
    """rarity is a module global of the script: set it, then run the original create_corpus
    with a real (fork) pool, as the sweep did for each q."""
    path = legacy.rq_script("alpha")
    prelude = (f"import multiprocessing as mp, sys\nmp.set_start_method('fork')\n"
               f"sys.path.insert(0, {str(path.parent)!r})\n"
               f"import tinypy_code_tracing_generator_parallel as m\nm.rarity = 0.01\n"
               f"m.ParallelTinyPyCodeTracingGenerator(num_snippets={N}).create_corpus({PROCS})\n")
    run_script(None, tmp_path, prelude)
    ds = legacy.generate_rq(N, rarity=0.01, num_processes=PROCS)
    assert joined(ds) == (tmp_path / "data" / "raw_ID.txt").read_text()
    assert ds.meta["stats"]["generated"] >= N


def test_rq_seed_and_random_state():
    state = random.getstate()
    a = legacy.generate_rq(50, num_processes=2)
    assert random.getstate() == state                     # caller's random untouched
    b = legacy.generate_rq(50, seed=legacy.RQ_BASE_SEED + 10**6, num_processes=2)
    assert joined(a) != joined(b)
    assert joined(a) == joined(legacy.generate_rq(50, num_processes=2))


# ------------------------------------------------------------------ G-D4
def test_measured_diversity_equals_printed(tmp_path):
    stdout = run_script([legacy.rq_script("alpha"), "--num-processes", PROCS,
                         "--num-snippets", N], tmp_path)
    printed = {}
    for key, label in [("unique", "unique apparent strings of length  5  :"),
                       ("estimated_actual", "total estimated actual strings :"),
                       ("saturation_achievable_pct", "saturation percentage (possibly"),
                       ("saturation_theory_pct", "saturation percentage to theory")]:
        line = next(l for l in stdout.splitlines() if l.startswith(label))
        printed[key] = re.findall(r"[-+0-9.e]+(?= *%?$)", line.strip())[-1]
    ds = legacy.generate_rq(N, rarity=0.8, num_processes=PROCS)
    report = legacy.rq_saturation_report(ds)
    print("printed:", printed, "\nours:   ", report)
    assert str(tp.measured_diversity(ds)[5]["distinct"]) == printed["unique"]
    for key in printed:
        assert str(report[key]) == printed[key]


def test_measured_diversity_per_length():
    rec = tp.parse_trace("ab = 1\nc = ab\n#STEP\n@ab = 1$\nc = ab\n#STEP\nab = 1\n@c = ab$ab?1"
                         "\n#STEP\nab = 1\nc = ab\n@^$ab?1;c?1")
    div = tp.measured_diversity([rec, rec], lengths=[1, 2, 3])
    assert div[1]["distinct"] == 1 and div[2]["distinct"] == 1 and div[3]["distinct"] == 0
    assert div[2]["coverage"] == 1 / 676


# ------------------------------------------------------------------ G-D1: Aziz
def test_skeleton_matches_original_script(tmp_path):
    data = tmp_path / "data"
    run_script([legacy.SKELETON_SCRIPT, "--stage", "all", "--min-pct", "0.5", "--percentages",
                "10", "--num-train", N, "--num-test", 64, "--num-processes", PROCS,
                "--data-dir", data], tmp_path)
    cases = [(dict(n=N), "24M_10_snippets_train.txt"),
             (dict(n=64, seed=909091), "64_10_snippets_test_ID.txt"),
             (dict(n=64, seed=909091, kind="ood"), "64_snippets_test_OOD.txt")]
    for kwargs, filename in cases:
        ds = legacy.generate_skeleton(num_processes=PROCS, **kwargs)
        assert joined(ds) == (data / filename).read_text(), filename
    # ID and OOD rows pair by skeleton
    test_id = legacy.generate_skeleton(64, seed=909091, num_processes=PROCS)
    assert [r.meta["skeleton"] for r in test_id] == [r.meta["skeleton"] for r in ds]
    assert all(len(s.name) in (2, 3, 4, 5) for r in ds for s in r.spans)


# ------------------------------------------------------------------ records and formats
def test_legacy_records_have_spans_and_formats():
    ds = legacy.generate_rq(40, num_processes=2)
    for r in ds:
        names = tp.variable_names(r.code)
        for s in r.spans + r.target_spans:
            if s.kind == "variable":
                assert s.text(r.target if s in r.target_spans else r.code) == s.name
                assert names[s.id] == s.name
        firsts = [s.id for s in r.spans if s.occurrence == 0]
        assert firsts == sorted(firsts) == list(range(len(names)))
        steps = r.spans_of("trace_step", in_target=True)
        assert len(steps) == r.meta["steps"] and steps[0].text(r.target).startswith("#STEP")
        assert tp.to_text(r, "code") == r.code + "\n\n"
        assert tp.to_text(r, "output").endswith("@^$" + tp.final_state(r) + "\n\n")
        assert tp.parse_trace(tp.to_text(r)[:-2]).target == r.target


def test_native_tracer_equals_original_tracer():
    """The native execution stage writes the original trace format exactly."""
    for script in ("alpha", "beta"):
        for r in legacy.generate_rq(150, num_processes=2, script=script, rarity=0.8):
            assert tp.trace_program(r.code) == r.target


def numbers(dataset):
    """Every integer literal of the programs (a unary minus belongs to its literal)."""
    out = []
    for r in dataset:
        tree = ast.parse(r.code)
        negated = {id(n.operand) for n in ast.walk(tree)
                   if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub)}
        out += [(-n.value if id(n) in negated else n.value) for n in ast.walk(tree)
                if isinstance(n, ast.Constant)]
    return out


def test_number_teams():
    """Half of the numbers (one hash 'team') never appear in alpha; hidden_numbers uses them."""
    assert {number_team(v) for v in numbers(legacy.generate_rq(60, num_processes=2))} == {0}
    assert {number_team(v) for v in numbers(tp.generate("alpha", 200, seed=3))} == {0}
    assert {number_team(v) for v in numbers(tp.generate("hidden_numbers", 200, seed=3))} == {1}


# ------------------------------------------------------------------ native generator
class ListPolicy:
    """Toy name policy: draws from a fixed list, avoiding names already used."""

    def __init__(self, names, seed=0):
        self.names, self.rng = names, random.Random(seed)

    def choose(self, variable, context):
        return self.rng.choice([n for n in self.names if n not in context["used"]])


def test_native_generate_stages_and_names():
    a = tp.generate("alpha", 300, seed=7)
    b = tp.generate("alpha", 300, seed=7, names=ListPolicy(["qq", "rst", "uvwx", "yzabc", "k",
                                                            "mm", "nop", "ab", "cd", "ef"]))
    assert joined(a) == joined(tp.generate("alpha", 300, seed=7))          # deterministic
    for ra, rb in zip(a, b):
        assert ra.meta["skeleton"] == rb.meta["skeleton"]                  # same programs
        assert [s.id for s in ra.spans] == [s.id for s in rb.spans]
        for r in (ra, rb):
            for s in r.spans:
                assert s.text(r.code) == s.name
            for s in r.spans_of("variable", in_target=True):
                assert s.text(r.target) == s.name
            assert tp.trace_program(r.code) == r.target                    # trace re-runs
    assert len({r.meta["skeleton"] for r in a}) == len(a)                  # dedup by skeleton
    train, test = tp.split_by_skeleton(Dataset(a.records + b.records), [0.8, 0.2])
    assert not {r.meta["skeleton"] for r in train} & {r.meta["skeleton"] for r in test}


def test_native_filters():
    spec = tp.LANGUAGES["alpha"]
    ds = tp.generate(spec, 200, seed=1, max_length=400)
    worst = lambda r: len(re.sub(r"\b[a-z]+\b", lambda m: m.group() if m.group() == "if"
                                 else "zzzzz", tp.to_text(r)))
    assert all(worst(r) <= 400 for r in ds)
    for r in ds:
        for v in re.findall(r"\?(-?\d+)", r.target):
            assert -999 <= int(v) <= 999
        assert r.meta["lines"] <= spec.max_lines
    deep = tp.generate("deeper_nesting", 30, seed=1)
    assert all(r.meta["depth"] >= 3 for r in deep)
    longer = tp.generate("longer_snippets", 30, seed=1)
    assert all(11 <= r.meta["lines"] <= 20 for r in longer)
    beta = tp.generate("beta", 100, seed=1)
    assert any("for " in r.code for r in beta)
    mixed = tp.generate("mixed_ops", 30, seed=1)
    assert all(re.search(r"^@\t*\S+ = \S+ \+ ", r.target, re.M) and
               re.search(r"^@\t*\S+ = \S+ - ", r.target, re.M) for r in mixed)


def test_native_alpha_statistics_match_legacy():
    """Native ALPHA vs Ibrahim's generator on ~2000 programs: loose agreement only."""
    native = tp.program_stats(tp.generate("alpha", 2000, seed=454647))
    original = tp.program_stats(legacy.generate_rq(2000, num_processes=PROCS))
    print(f"\n{'':22}{'native':>10}{'legacy':>10}")
    for key in ("lines", "steps", "trace_chars", "variables"):
        print(f"{key:22}{native[key]:10.3f}{original[key]:10.3f}")
    for kind in ("assign", "if"):
        print(f"share {kind:16}{native['statement_kinds'][kind]:10.3f}"
              f"{original['statement_kinds'][kind]:10.3f}")
    for d in (0, 1, 2):
        print(f"depth {d:<16}{native['depth'].get(d, 0):10.3f}{original['depth'].get(d, 0):10.3f}")
    for key in ("lines", "steps", "variables"):
        assert abs(native[key] - original[key]) / original[key] < 0.1
    for kind in ("assign", "if"):
        assert abs(native["statement_kinds"][kind] - original["statement_kinds"][kind]) < 0.05
    assert abs(native["depth"][2] - original["depth"][2]) < 0.1
    # traces are longer in the legacy data because its names are longer (1-5 letters vs a, b..)
    assert 0.6 < native["trace_chars"] / original["trace_chars"] < 1.2


def test_native_with_coverage_policy():
    """Stage 3 with the library's name policy (data/names.py, written in parallel)."""
    names = pytest.importorskip("codelab.data.names")
    low = tp.generate("alpha", 300, seed=5, names=names.coverage(0.02, seed=0))
    high = tp.generate("alpha", 300, seed=5, names=names.coverage(0.5, seed=0))
    assert [r.meta["skeleton"] for r in low] == [r.meta["skeleton"] for r in high]
    d_low, d_high = tp.measured_diversity(low), tp.measured_diversity(high)
    print("\ndistinct names per length, q=0.02 vs q=0.5:",
          {L: (d_low[L]["distinct"], d_high[L]["distinct"]) for L in (2, 3, 4, 5)})
    assert d_low[2]["distinct"] <= int(0.02 * 26 ** 2) < d_high[2]["distinct"]
    for r in low:
        assert tp.trace_program(r.code) == r.target
