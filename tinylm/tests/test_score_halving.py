"""score()'s out-of-memory fallback (trace_exact_match split_on_oom): only a batch that does not
fit is split in halves, with that batch's token budget; the per-item records equal an unsplit run."""
import pytest
import torch

from tinylm.data import tinypy
from tinylm.evaluate import kinds as K
from tinylm.evaluate import tinypy_tasks as T
from tinylm.models.tinytracer import TinyTracer, TinyTracerConfig


def test_split_keeps_order_and_budget_and_leaves_fitting_batches_alone():
    calls = []

    def generate(model, tok, prompts, n_new, edits, device):
        calls.append((list(prompts), n_new))
        if len(prompts) > 2:
            raise torch.OutOfMemoryError("too big")
        return [[p, n_new] for p in prompts]

    run = K.split_when_out_of_memory(generate)
    assert run(None, None, ["a", "b"], 4, (), None) == [["a", 4], ["b", 4]]
    assert calls == [(["a", "b"], 4)]                       # a batch that fits: one call
    calls.clear()
    prompts = list("abcdefg")
    assert run(None, None, prompts, 9, (), None) == [[p, 9] for p in prompts]
    assert all(n == 9 for _, n in calls)
    assert [p for ps, _ in calls if len(ps) <= 2 for p in ps] == prompts


def test_a_single_prompt_that_does_not_fit_still_raises():
    def generate(model, tok, prompts, n_new, edits, device):
        raise torch.OutOfMemoryError("too big")

    with pytest.raises(torch.OutOfMemoryError):
        K.split_when_out_of_memory(generate)(None, None, ["a"], 3, (), None)


@pytest.mark.parametrize("position", ["alibi", "ape"])
def test_split_and_unsplit_scores_are_equal(monkeypatch, position):
    torch.manual_seed(7)
    model = TinyTracer(TinyTracerConfig(vocab_size=52, n_layer=2, n_head=4, n_embd=48,
                                        position=position)).eval()
    test = tinypy.generate("alpha", n=10, seed=454647)
    real, calls = T.greedy_generate, []

    def gpu(model, prompts, n_new, *args, fits=4, **kw):
        calls.append((len(prompts), n_new))
        if len(prompts) > fits:
            raise torch.OutOfMemoryError("too big")
        return real(model, prompts, n_new, *args, **kw)

    monkeypatch.setattr(T, "greedy_generate", gpu)
    unsplit = T.trace_exact_match(model, test, batch_size=4)
    whole = list(calls)                                     # batches of 4, 4, 2 with their budgets
    assert [n for n, _ in whole] == [4, 4, 2]
    calls.clear()
    monkeypatch.setattr(T, "greedy_generate", lambda *a, **kw: gpu(*a, fits=1, **kw))
    split = T.trace_exact_match(model, test, batch_size=4, split_on_oom=True)
    assert split.per_item.equals(unsplit.per_item)
    assert (split.correct, split["soft_correct"], split["failures"]) == (
        unsplit.correct, unsplit["soft_correct"], unsplit["failures"])
    # each batch keeps its own budget, and every program is generated once, alone (fits=1)
    alone = [budget for n, budget in calls if n == 1]
    assert alone == [budget for n, budget in whole for _ in range(n)]
    # a size that did not fit is not tried again: at most one failure at 4 and one at 2 per budget drop
    failed = [n * budget for n, budget in calls if n > 1]
    assert failed == sorted(failed, reverse=True)
    assert len(calls) < 7 + 7 + 3                           # what trying every batch whole again would take


def test_a_size_that_failed_is_remembered_for_the_model():
    calls = []

    def generate(model, tok, prompts, n_new, edits, device):
        calls.append((len(prompts), n_new))
        if len(prompts) * n_new > 40:
            raise torch.OutOfMemoryError("too big")
        return [[p, n_new] for p in prompts]

    model, other = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    eight = list("abcdefgh")
    assert K.split_when_out_of_memory(generate)(model, None, eight, 10, (), None) == [[p, 10] for p in eight]
    assert calls == [(8, 10), (4, 10), (4, 10)]
    calls.clear()
    run = K.split_when_out_of_memory(generate)              # the next test set, same model
    assert run(model, None, eight, 10, (), None) == [[p, 10] for p in eight]
    assert calls == [(4, 10), (4, 10)]                      # 8 is not tried again
    calls.clear()
    run(model, None, eight, 5, (), None)
    assert calls == [(8, 5)]                                # a shorter batch goes whole
    calls.clear()
    run(other, None, eight, 10, (), None)
    assert calls[0] == (8, 10)                              # another model starts afresh


def test_without_split_on_oom_the_error_propagates(monkeypatch):
    def no_gpu(*args, **kw):
        raise torch.OutOfMemoryError("too big")

    monkeypatch.setattr(T, "greedy_generate", no_gpu)
    model = TinyTracer(TinyTracerConfig(vocab_size=52, n_layer=1, n_head=2, n_embd=16)).eval()
    with pytest.raises(torch.OutOfMemoryError):
        T.trace_exact_match(model, tinypy.generate("alpha", n=2, seed=1), batch_size=2)


def test_score_asks_for_the_split_and_keeps_batch_64(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "questions" / "tracing" / "tinylm_tracers.py"
    spec = importlib.util.spec_from_file_location("tinylm_tracers_score_under_test", path)
    tracers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tracers)
    seen = {}
    monkeypatch.setattr(tracers.evaluate, "trace_exact_match", lambda model, data, **kw: seen.update(kw))
    tracers.score(None, range(3))
    assert seen == dict(definition="rq2", batch_size=64, split_on_oom=True)
