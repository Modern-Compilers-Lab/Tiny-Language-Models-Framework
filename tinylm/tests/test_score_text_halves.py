"""score_text's out-of-memory fallback: a batch that does not fit is split in halves."""
import importlib.util
from pathlib import Path

import pytest
import torch

from tinylm.data import tinypy
from tinylm.evaluate import kinds as K
from tinylm.evaluate.tinypy_tasks import prompt_and_output

_PATH = Path(__file__).resolve().parents[1] / "questions" / "tracing" / "tinylm_tracers.py"


@pytest.fixture(scope="module")
def tracers():
    spec = importlib.util.spec_from_file_location("tinylm_tracers_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Chars:
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))


def _generator(data, calls, fits):
    """Answers every second program with its reference trace, the others with nothing."""
    answers = {}
    for i, record in enumerate(data):
        prompt, output = prompt_and_output(record)
        answers[prompt] = output if i % 2 == 0 else ""

    def generate(net, prompts, n_new, stop=None):
        calls.append((len(prompts), n_new))
        if len(prompts) > fits:
            raise torch.OutOfMemoryError("too big")
        return [Chars().encode(answers[Chars().decode(p)]) for p in prompts]
    return generate


def test_split_and_unsplit_scores_are_equal(tracers, monkeypatch):
    data, calls = list(tinypy.generate("alpha", n=10, seed=454647)), []
    monkeypatch.setattr(K, "greedy_generate", _generator(data, calls, fits=4))
    unsplit = tracers.score_text(None, data, Chars(), batch_size=4)
    whole = list(calls)
    assert [n for n, _ in whole] == [4, 4, 2]
    assert unsplit[0] == 0.5 and unsplit[2] == 10
    calls.clear()
    monkeypatch.setattr(K, "greedy_generate", _generator(data, calls, fits=1))
    assert tracers.score_text(None, data, Chars(), batch_size=4) == unsplit
    assert [b for n, b in calls if n == 1] == [b for n, b in whole for _ in range(n)]


def test_a_single_prompt_that_does_not_fit_still_raises(tracers, monkeypatch):
    data = list(tinypy.generate("alpha", n=2, seed=1))
    monkeypatch.setattr(K, "greedy_generate", _generator(data, [], fits=0))
    with pytest.raises(torch.OutOfMemoryError):
        tracers.score_text(None, data, Chars(), batch_size=2)
