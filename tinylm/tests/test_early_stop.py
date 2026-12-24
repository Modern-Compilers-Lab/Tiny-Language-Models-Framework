"""greedy_generate(stop=...): a batch ends when every sequence has produced the stop token; up to
it the tokens equal the full run, and the trace scores are the same."""
import pytest
import torch

from tinylm.data import tinypy
from tinylm.evaluate import kinds as K
from tinylm.evaluate import tinypy_tasks as T
from tinylm.models.tinytracer import TinyTracer, TinyTracerConfig


def tiny(position, seed=3):
    torch.manual_seed(seed)
    return TinyTracer(TinyTracerConfig(vocab_size=52, n_layer=2, n_head=4, n_embd=48,
                                       position=position, block_size=512)).eval()


def upto(tokens, stop):
    """Up to the first stop token that is not the very first token (that one does not count)."""
    return tokens[:tokens.index(stop, 1)] if stop in tokens[1:] else tokens


@pytest.mark.parametrize("position", ["alibi", "ape", "rope", "rpb"])
@pytest.mark.parametrize("select", ["argmax", "softmax_max"])
def test_tokens_before_the_stop_token_are_the_same(position, select):
    model = tiny(position)
    prompts = [[1 + (i * j) % 50 for j in range(3 + i)] for i in range(6)]
    full = K.greedy_generate(model, prompts, 200, select=select)
    assert all(len(f) == 200 for f in full)
    some = {t for f in full for t in f}
    for stop in sorted(some)[:6] + [51]:                    # 51 may never come: the full budget
        cut = K.greedy_generate(model, prompts, 200, select=select, stop=stop)
        assert [upto(c, stop) for c in cut] == [upto(f, stop) for f in full]
        assert all(len(c) == 200 for c, f in zip(cut, full) if stop not in f[1:])


class Scripted(torch.nn.Module):
    """A TinyTracer stand-in whose rows write a fixed text: row r (its first prompt token) emits
    7 until step 70 * r, then the stop token 9, then 7 again. Records the batch sizes."""
    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, ids, attention_mask=None, past_key_values=None):
        first = ids[:, :1] if past_key_values is None else past_key_values[0][0][:, 0, :1, 0]
        k = torch.cat(([] if past_key_values is None else [past_key_values[0][0]])
                      + [torch.cat((first,) + (ids[:, 1:],) if past_key_values is None else (ids,), 1)
                         [:, None, :, None]], dim=2)
        self.sizes.append(len(ids))
        written = k.shape[2] - 1
        token = torch.where(first[:, 0] * 70 == written, 9, 7)
        logits = torch.nn.functional.one_hot(token, 10).float()[:, None, :]
        return type("Out", (), dict(logits=logits, past_key_values=[(k, k)]))()


def test_finished_sequences_leave_the_batch():
    model = Scripted()
    out = K._tinytracer_cached_loop(model, [[4], [1], [3], [2]], 1000, "cpu", "argmax", stop=9)
    assert [o.index(9) for o in out] == [280, 70, 210, 140]
    assert model.sizes[0] == 4 and sorted(set(model.sizes)) == [1, 2, 4]
    assert len(model.sizes) < 400                           # not the budget of 1,000


def test_a_stop_token_that_comes_first_does_not_count():
    """Row 0 writes the stop token at once and again at step 300: simple_arch.py keeps the text up
    to the second one, so the batch must go on until then."""
    class First(Scripted):
        def forward(self, ids, attention_mask=None, past_key_values=None):
            out = super().forward(ids, attention_mask, past_key_values)
            if past_key_values is not None and out.past_key_values[0][0].shape[2] - 1 == 300:
                out.logits = torch.nn.functional.one_hot(torch.full((len(ids), 1), 9), 10).float()
            return out

    out = K._tinytracer_cached_loop(First(), [[0], [1]], 1000, "cpu", "argmax", stop=9)
    assert out[0][0] == 9 and out[0].index(9, 1) == 300 and len(out[0]) < 1000


@pytest.mark.parametrize("definition", ["rq2", "dry"])
@pytest.mark.parametrize("position", ["alibi", "ape"])
def test_trace_scores_are_the_same_as_with_the_full_budget(monkeypatch, position, definition):
    model = tiny(position)
    with torch.no_grad():                                   # make blank lines common enough
        model.lm_head.bias[T.BLANK_ID] += 1.0
    data = tinypy.generate("alpha", n=12, seed=454647)
    real, stops = K.greedy_generate, []

    def full(*args, stop=None, **kw):
        stops.append(stop)
        return real(*args, **kw)

    early = T.trace_exact_match(model, data, definition=definition, batch_size=6)
    monkeypatch.setattr(T, "greedy_generate", full)
    late = T.trace_exact_match(model, data, definition=definition, batch_size=6)
    assert stops and set(stops) == {T.BLANK_ID}
    assert early.per_item.equals(late.per_item)
