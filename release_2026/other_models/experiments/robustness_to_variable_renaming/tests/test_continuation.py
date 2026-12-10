"""Tests of the continuation experiment: the two queries of an item, the summary, a planted
head that matches the first token, and a complete run."""

import json
from types import SimpleNamespace

import pytest
import torch

from test_followup import SOURCE
from test_pointer import run_experiment, small_checkpoint, toy_tokenizer

NAMES = ["path", "handle", "index", "line", "total", "value", "items", "word", "rest"]


def toy_scene():
    """Two functions, one character per token: every name has as many tokens as letters."""
    import env
    from circuits import Scene

    DM = env.lib_module("decmech")
    tok = toy_tokenizer()
    sources = [SOURCE, SOURCE.replace("load", "read")]
    texts = {"identity": dict(enumerate(sources))}
    occs = {f: {"identity": DM.occurrences(src, src, NAMES)} for f, src in enumerate(sources)}
    scene = Scene(tok, DM, texts, occs, [0, 1], ("identity",), SimpleNamespace(max_len=320, split_seed=0), "cpu")
    return scene, tok


def test_queries_are_the_token_before_and_the_first_token_of_the_name():
    from continuation import queries

    scene, tok = toy_scene()
    text, ids = scene.texts["identity"][0], scene.ids["identity"][0]
    assert len(ids) == len(text)  # one character per token, so positions are character offsets
    checked = 0
    for oi in scene.items[0]:
        x, y, key = scene.occs[0]["identity"][oi]
        pair = queries(scene, "identity", 0, oi)
        assert pair is not None and y - x >= 2
        first, second = pair["first"], pair["second"]
        assert first["q"] == x - 1 and second["q"] == x
        assert tok.decode([first["gold"]]) == key[0] and tok.decode([second["gold"]]) == key[1]
        earlier = [(a, k) for a, _, k in scene.occs[0]["identity"][:oi]]
        # Candidates: every variable written earlier; positions: its first, or second, letters.
        assert sorted(p for c in first["cands"] for p in c) == sorted(a for a, _ in earlier)
        assert sorted(p for c in second["cands"] for p in c) == sorted(a + 1 for a, _ in earlier)
        assert first["cands"][first["gold_c"]] == [a for a, k in earlier if k == key]
        assert second["cands"][second["gold_c"]] == [a + 1 for a, k in earlier if k == key]
        checked += 1
    assert checked > 5


def test_a_head_that_matches_the_first_letter_is_right_at_the_second_token_only():
    """A hand-made attention row: at the second token it looks after earlier copies of the
    token just written; before the name it has nothing to match and looks at the last name."""
    from continuation import masses, queries

    scene, _ = toy_scene()
    ids = scene.ids["identity"][0]
    right = {"first": [], "second": []}
    for oi in scene.items[0]:
        pair = queries(scene, "identity", 0, oi)
        earlier = [a for a, _, _ in scene.occs[0]["identity"][:oi]]
        for place, x in pair.items():
            row = torch.zeros(1, 1, len(ids))
            if place == "second":
                for p in range(x["q"]):
                    if ids[p] == ids[x["q"]]:
                        row[0, 0, p + 1] += 1.0
            else:
                row[0, 0, earlier[-1]] = 1.0
            score = masses(row, x)[:, 0, 0]
            right[place].append(int(score.argmax()) == x["gold_c"] and float(score.sum()) > 0)
    # Names of SOURCE that share a first letter (index, items) keep it from being perfect.
    assert sum(right["second"]) / len(right["second"]) > 0.8
    assert sum(right["first"]) / len(right["first"]) < 0.6


def test_summary():
    from continuation import summarize

    rows = [
        dict(n_cand=2, right=True, first_choice=True, first_share=0.75, first_copy_score=0.5,
             first_on_candidates=0.6, second_choice=False, second_share=0.25, second_copy_score=0.1,
             second_on_candidates=0.2),
        dict(n_cand=4, right=False, first_choice=False, first_share=0.25, first_copy_score=0.1,
             first_on_candidates=0.4, second_choice=False, second_share=0.25, second_copy_score=0.3,
             second_on_candidates=0.4),
    ]
    s = summarize(rows)
    assert s["n"] == 2 and s["accuracy"] == 0.5 and s["chance"] == pytest.approx(0.375)
    assert s["heads"]["first"] == dict(first_choice=0.5, share=0.5, copy_score=pytest.approx(0.3),
                                       attention_on_candidates=0.5)
    assert s["heads"]["second"]["first_choice"] == 0.0
    assert summarize([]) == dict(n=0)


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama"])
def test_continuation_runs_on_a_small_model(tmp_path, arch):
    run, options = small_checkpoint(tmp_path, arch)
    run_experiment(options + ["--experiments", "continuation", "--qk-heads", "2"])
    out = json.loads((run / "results" / "continuation.json").read_text())
    assert out["architecture"] == arch
    assert len(out["heads"]["first"]) == 2 == len(out["heads"]["second"])
    assert set(out["views"]) == {"identity", "familiar", "samelen"}
    for view, cell in out["views"].items():
        # The same items at both places.
        assert cell["first"]["n"] == cell["second"]["n"] > 0
        for place in ("first", "second"):
            s = cell[place]
            assert 0 <= s["accuracy"] <= 1 and 0 < s["chance"] <= 1
            for heads in s["heads"].values():
                assert 0 <= heads["copy_score"] <= heads["attention_on_candidates"] <= 1.0001
                assert 0 <= heads["first_choice"] <= 1 and 0 <= heads["share"] <= 1
        # A variable counts at the second token only if it has an earlier two-token occurrence.
        assert cell["second"]["candidates"] <= cell["first"]["candidates"] + 1e-9
    # One record per item and place, the same items at both places, grouped by the variables
    # written before the name.
    import numpy as np

    z = dict(np.load(run / "results" / "continuation_items.npz"))
    for view, cell in out["views"].items():
        first, second = ("%s.%s." % (view, p) for p in ("first", "second"))
        assert len(z[first + "right"]) == cell["first"]["n"] == len(z[second + "right"])
        for key in ("fn", "occ", "n_first"):
            assert (z[first + key] == z[second + key]).all()
        assert (z[first + "n_first"] == z[first + "n_cand"]).all()
        assert (z[second + "n_cand"] <= z[second + "n_first"]).all()
        assert z[first + "right"].mean() == pytest.approx(cell["first"]["accuracy"])
        assert z[second + "second_copy_score"].mean() == pytest.approx(
            cell["second"]["heads"]["second"]["copy_score"])
