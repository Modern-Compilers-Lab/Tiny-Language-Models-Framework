"""score_text's out-of-memory fallback: a batch that does not fit is split in halves."""
import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parents[1] / "questions" / "tracing" / "tinylm_tracers.py"


@pytest.fixture(scope="module")
def tracers():
    spec = importlib.util.spec_from_file_location("tinylm_tracers_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batches_that_do_not_fit_are_split_and_keep_order_and_budget(tracers):
    calls = []

    def generate(net, prompts, budget):
        calls.append((len(prompts), budget))
        if len(prompts) > 2:
            raise torch.OutOfMemoryError("too big")
        return [[p[0], budget] for p in prompts]

    prompts = [[i] for i in range(7)]
    out = tracers._generate_in_halves(generate, None, prompts, 9)
    assert out == [[i, 9] for i in range(7)]
    assert all(b == 9 for _, b in calls)
    assert max(n for n, _ in calls if n <= 2) <= 2


def test_a_single_prompt_that_does_not_fit_still_raises(tracers):
    def generate(net, prompts, budget):
        raise torch.OutOfMemoryError("too big")

    with pytest.raises(torch.OutOfMemoryError):
        tracers._generate_in_halves(generate, None, [[1]], 3)
