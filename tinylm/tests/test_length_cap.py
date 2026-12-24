"""Per-program budgets and the reference-length cap of trace_exact_match (max_length), used for
the beta deep sets of tracing/nesting_depth."""
import importlib.util
from pathlib import Path

import pytest
import torch

from tinylm.data import tinypy
from tinylm.evaluate import kinds as K
from tinylm.evaluate import tinypy_tasks as T
from tinylm.models.tinytracer import TinyTracer, TinyTracerConfig


def tiny(position):
    torch.manual_seed(5)
    return TinyTracer(TinyTracerConfig(vocab_size=52, n_layer=2, n_head=4, n_embd=48,
                                       position=position, block_size=512)).eval()


@pytest.mark.parametrize("position", ["alibi", "ape"])
@pytest.mark.parametrize("stop", [None, 7])
def test_per_prompt_budgets_equal_generating_each_prompt_alone(position, stop):
    model = tiny(position)
    prompts = [[1 + (i * j) % 50 for j in range(3 + i)] for i in range(5)]
    budgets = [5, 130, 64, 1, 70]
    together = K.greedy_generate(model, prompts, budgets, select="softmax_max", stop=stop)
    alone = [K.greedy_generate(model, [p], b, select="softmax_max", stop=stop)[0] for p, b in zip(prompts, budgets)]
    cut = (lambda t: t[:t.index(stop, 1)] if stop in t[1:] else t) if stop else (lambda t: t)
    assert [cut(t) for t in together] == [cut(a) for a in alone]
    assert all(len(t) <= b for t, b in zip(together, budgets))
    if stop is None:
        assert [len(t) for t in together] == budgets


def test_split_wrapper_slices_per_prompt_budgets():
    seen = []

    def generate(model, tok, prompts, n_new, edits, device):
        seen.append((list(prompts), list(n_new)))
        if len(prompts) > 2:
            raise torch.OutOfMemoryError("too big")
        return [[p] * b for p, b in zip(prompts, n_new)]

    out = K.split_when_out_of_memory(generate)(None, None, list("abcd"), [1, 2, 3, 4], (), None)
    assert out == [["a"], ["b", "b"], ["c"] * 3, ["d"] * 4]
    assert seen[1:] == [(["a", "b"], [1, 2]), (["c", "d"], [3, 4])]


@pytest.fixture(scope="module")
def data():
    return list(tinypy.generate("alpha", n=12, seed=454647))


def test_over_length_programs_are_failures_and_reported(data):
    model = tiny("alibi")
    lengths = sorted(len(T.TinyPyTokenizer(1).tokenize(T.prompt_and_output(r)[1])) for r in data)
    cap = lengths[8]                                         # the 3 longest (or so) are over
    full = T.trace_exact_match(model, data, batch_size=4)
    capped = T.trace_exact_match(model, data, batch_size=4, max_length=cap)
    over = capped.per_item.over_length
    assert capped["n_over_length"] == int(over.sum()) == sum(n > cap for n in lengths) > 0
    assert capped["max_length"] == cap and capped.n == full.n == len(data)
    assert not capped.per_item[over].correct.any() and not capped.per_item[over].soft.any()
    assert list(capped.per_item.id) == list(full.per_item.id)
    kept = ~over
    # exact match of the programs within the cap is the same as with the batch budget
    assert list(capped.per_item[kept].correct) == list(full.per_item[kept].correct)


def test_cap_above_every_length_changes_no_exact_match(data):
    model = tiny("ape")
    full = T.trace_exact_match(model, data, batch_size=4)
    capped = T.trace_exact_match(model, data, batch_size=6, max_length=10**9, split_on_oom=True)
    assert capped["n_over_length"] == 0 and not capped.per_item.over_length.any()
    assert list(capped.per_item.correct) == list(full.per_item.correct)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nesting_depth_caps_beta_deep_sets_only():
    root = Path(__file__).resolve().parents[1] / "questions" / "tracing"
    ex = _module(root / "nesting_depth" / "experiment.py", "nesting_depth_under_test")
    sets = {"ID": [], "D7": [], "ibD9": []}
    assert ex.caps("beta", sets) == {"D7": 20_000, "ibD9": 20_000}
    assert ex.caps("alpha", sets) == {}


def test_score_sets_reports_the_cap(monkeypatch, data):
    tl = _module(Path(__file__).resolve().parents[1] / "questions" / "tracing" / "tinylm_tracers.py", "tl_cap_test")
    rows = tl.score_sets(tiny("alibi"), {"ID": data, "D7": data}, "alpha", max_length={"D7": 1}, model="m")
    assert "max_length" not in rows[0] and rows[1]["max_length"] == 1
    assert rows[1]["n_over_length"] == len(data) and rows[1]["hard"] == 0


def test_data_scaling_can_start_at_a_checkpoint(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "questions" / "tracing" / "data_scaling_300m"
    monkeypatch.setenv("TINYLM_FROM_CHECKPOINT", "3")
    ex = _module(root / "experiment.py", "data_scaling_from_test")
    assert ex.FROM_CHECKPOINT == 3
    loaded, rows = [], []
    monkeypatch.setattr(ex.tl, "trained", lambda *a, **k: Path("."))
    monkeypatch.setattr(ex.tl, "snapshots", lambda folder: ["s1", "s2", "s3", "s4"])
    monkeypatch.setattr(ex.tl, "load_snapshot", lambda p: loaded.append(p) or p)
    monkeypatch.setattr(ex.tinypy, "read_trace_file", lambda p: [])
    monkeypatch.setattr(ex.tl, "ood_test_sets", lambda *a, **k: {})
    monkeypatch.setattr(ex.tl, "score_sets", lambda m, sets, lang, **row: [dict(row, model=m)])
    monkeypatch.setattr(ex.results, "add", lambda name, **row: rows.append(row))
    monkeypatch.setattr(ex.profile, "smoke", lambda: False)
    ex.run("alpha", "retrain")
    assert loaded == ["s3", "s4"] and [r["checkpoint"] for r in rows] == [3, 4]
