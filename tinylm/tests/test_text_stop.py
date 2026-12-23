"""score_text stops a sequence once its decoded text holds a blank line (greedy_generate with a
function as `stop`). The scores must equal those of the full budget."""
import importlib.util
from pathlib import Path

import pytest
import torch

from tinylm.data import tinypy
from tinylm.evaluate import kinds as K
from tinylm.models.tinytracer import TinyTracer, TinyTracerConfig

_PATH = Path(__file__).resolve().parents[1] / "questions" / "tracing" / "tinylm_tracers.py"


@pytest.fixture(scope="module")
def tracers():
    spec = importlib.util.spec_from_file_location("tinylm_tracers_text_stop", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny(position, vocab=52, seed=3):
    torch.manual_seed(seed)
    return TinyTracer(TinyTracerConfig(vocab_size=vocab, n_layer=2, n_head=4, n_embd=48,
                                       position=position, block_size=512)).eval()


def first(tokens, pair):
    """Index just after the first occurrence of two consecutive ids `pair`, or None."""
    return next((i + 2 for i in range(len(tokens) - 1) if tuple(tokens[i:i + 2]) == pair), None)


@pytest.mark.parametrize("position", ["alibi", "ape"])
def test_a_function_stop_keeps_the_tokens_before_it(position):
    model = tiny(position)
    prompts = [[1 + (i * j) % 50 for j in range(3 + i)] for i in range(6)]
    full = K.greedy_generate(model, prompts, 300)
    pairs = {tuple(f[i:i + 2]) for f in full for i in range(0, 280, 37)}
    for pair in sorted(pairs)[:5]:
        calls = []

        def stop(ids):
            calls.append(len(ids))
            return first(ids, pair) is not None
        cut = K.greedy_generate(model, prompts, 300, stop=stop)
        assert calls
        for c, f in zip(cut, full):
            k = first(f, pair)
            assert c == f[:len(c)] and (k is None and len(c) == 300 or k is not None and len(c) >= k)


@pytest.mark.parametrize("kind", ["bbpe", "sp"])
@pytest.mark.parametrize("language", ["alpha", "beta"])
def test_decoding_a_prefix_gives_a_prefix_of_the_text(tracers, kind, language):
    """The stop looks at the decoded text of the ids so far; a blank line found there must be in
    the final text at the same place."""
    try:
        tok = tracers.Subword(kind, language)
    except Exception as e:                  # tokenizer files or the sentencepiece package missing
        pytest.skip(f"no {kind} tokenizer: {e}")
    torch.manual_seed(0)
    for r in list(tinypy.generate(language, n=20, seed=7)):
        ids = tok.encode(r.code + "\n\n" + r.code)
        text = tok.decode(ids)
        for k in range(1, len(ids), 7):
            assert text.startswith(tok.decode(ids[:k]).rstrip("\ufffd"))
        noise = torch.randint(0, tok.vocab_size, (300,)).tolist()     # what a bad model writes
        text = tok.decode(noise)
        for k in range(1, 300, 3):
            prefix = tok.decode(noise[:k])
            assert text.startswith(prefix.rstrip("\ufffd"))
            if "\n\n" in prefix:
                assert text.split("\n\n")[0] == prefix.split("\n\n")[0]


class Chars:
    """Character tokenizer over ids 0..51: 10 = newline, others printable."""
    vocab_size = 52

    def encode(self, text):
        return [10 if c == "\n" else 32 + (ord(c) % 20) for c in text]

    def decode(self, ids):
        return "".join("\n" if i == 10 else chr(65 + i % 26) for i in ids)


@pytest.mark.parametrize("position", ["alibi", "ape"])
def test_score_text_is_the_same_with_and_without_the_stop(tracers, monkeypatch, position):
    model = tiny(position)
    with torch.no_grad():                    # newlines common enough to make blank lines
        model.lm_head.bias[10] += 2.0
    data = list(tinypy.generate("alpha", n=12, seed=454647))
    real, stops = K.greedy_generate, []

    def full(net, prompts, n, stop=None):
        stops.append(stop)
        return real(net, prompts, n)

    early = tracers.score_text(model, data, Chars(), batch_size=6)
    monkeypatch.setattr(K, "greedy_generate", full)
    late = tracers.score_text(model, data, Chars(), batch_size=6)
    assert stops and all(callable(s) for s in stops)
    assert early == late
