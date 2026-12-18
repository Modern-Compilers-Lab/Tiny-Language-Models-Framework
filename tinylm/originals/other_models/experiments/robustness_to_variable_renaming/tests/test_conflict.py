"""Tests of the conflict experiment: the exchange of names, the summary, and a complete run."""

import ast
import json
import random

import numpy as np
import pytest

from test_pointer import run_experiment, small_checkpoint


def test_exchange_gives_every_variable_another_name():
    from conflict import exchange

    names = ["path", "mode", "handle", "line"]
    for seed in range(20):
        mapping = exchange(names, random.Random(seed))
        assert sorted(mapping) == sorted(names) == sorted(mapping.values())
        assert all(old != new for old, new in mapping.items())
    assert exchange(["only"], random.Random(0)) is None
    assert exchange(["a", "b"], random.Random(0)) == {"a": "b", "b": "a"}


def test_exchanged_names_keep_the_program():
    """The library's renaming applies the exchange at once, and mapping back gives the source."""
    import env
    from conflict import exchange

    W = env.lib_module("whyscale")
    src = ast.unparse(ast.parse("def f(path, mode):\n    handle = open(path, mode)\n    return handle\n"))
    mapping = exchange(["path", "mode", "handle"], random.Random(3))
    out = W._real6_apply(src, mapping)
    assert W._alpha_ok(src, out, mapping)
    assert out != src and sorted(set(mapping.values())) == ["handle", "mode", "path"]
    # The first parameter now carries the name that the exchange gave to "path".
    assert ast.parse(out).body[0].args.args[0].arg == mapping["path"]


def test_summary_counts_first_choices():
    from conflict import kind_of, summarize

    assert [kind_of(c, 2, 0) for c in (2, 0, 1)] == [0, 1, 2]
    assert kind_of(1, 1, -1) == 0 and kind_of(0, 1, -1) == 2
    z = {}
    for view, among in (("identity", [0, 0, 0, 2]), ("swapped", [0, 1, 1, 2])):
        z.update({
            view + ".has_twin": np.array([True, True, True, False]),
            view + ".n_cand": np.array([2, 4, 4, 2]),
            view + ".right": np.array([True, True, False, False]),
            view + ".written": np.array([0, 0, 1, 3]),
            view + ".among": np.array(among),
            view + ".names_alone": np.array(among),
        })
        for key in ("copy_heads", "name_heads"):
            z[view + "." + key] = np.array([0, 0, 2, 2])
            z[view + "." + key + "_share_correct"] = np.array([0.5, 0.5, 0.2, 0.2])
            z[view + "." + key + "_share_twin"] = np.array([0.1, 0.1, 0.3, 0.0])
    s = summarize(z)
    assert s["with_twin"]["n"] == 3 and s["all"]["n"] == 4
    assert s["chance_with_twin"] == pytest.approx((1 / 2 + 1 / 4 + 1 / 4) / 3)
    assert s["with_twin"]["identity"]["among"] == {"correct": 1.0, "twin": 0.0, "other": 0.0}
    assert s["with_twin"]["swapped"]["among"]["twin"] == pytest.approx(2 / 3)
    assert s["with_twin"]["swapped"]["writes"]["twin"] == pytest.approx(1 / 3)
    assert s["all"]["swapped"]["writes"]["not_a_variable"] == pytest.approx(1 / 4)
    assert s["with_twin"]["swapped"]["copy_heads"]["share_twin"] == pytest.approx(0.5 / 3)


def test_written_kind():
    from conflict import written_kind

    tokens = [11, 12, None, 14]
    assert written_kind(11, 11, tokens, 1) == 0
    assert written_kind(12, 11, tokens, 1) == 1
    assert written_kind(14, 11, tokens, 1) == 2
    assert written_kind(99, 11, tokens, 1) == 3
    # Without a twin, or with a twin that has no clean first token, nothing counts as the twin.
    assert written_kind(12, 11, tokens, -1) == 2
    assert written_kind(99, 11, tokens, 2) == 3


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama"])
def test_conflict_runs_on_a_small_model(tmp_path, arch):
    from conflict import VIEWS

    run, options = small_checkpoint(tmp_path, arch)
    run_experiment(options + ["--experiments", "conflict", "--qk-heads", "2"])
    out = json.loads((run / "results" / "conflict.json").read_text())
    assert out["architecture"] == arch and len(out["copy_heads"]) == 2 == len(out["name_heads"])
    assert out["views"] == list(VIEWS) == ["identity", "familiar", "samelen", "swapped"]
    z = dict(np.load(run / "results" / "conflict_items.npz"))
    n = out["n_occurrences_splitB"]
    for view in VIEWS:
        g = lambda key: z[view + "." + key]  # noqa: E731
        assert len(g("right")) == n > 0
        # A correct prediction is written as the correct variable, and only then.
        assert ((g("written") == 0) == g("right")).all()
        assert set(np.unique(g("among"))) <= {0, 1, 2}
        assert set(np.unique(g("prior_written"))) <= {0, 1, 2, 3}
        # Without a twin among the candidates no choice can be the twin.
        none = ~g("has_twin")
        for key in ("among", "names_alone", "copy_heads", "name_heads"):
            assert (g(key)[none] != 1).all()
        assert (g("written")[none] != 1).all()
        assert (g("copy_heads_share_twin")[none] == 0).all()
        shares = g("copy_heads_share_correct") + g("copy_heads_share_twin")
        assert shares.max() <= 1.0001
        # The variables together are at least as probable as the correct one, and at most one.
        assert (np.exp(g("logp")) <= g("p_variables") + 1e-5).all()
        assert (np.exp(g("prior_logp")) <= g("prior_p_variables") + 1e-5).all()
        assert g("p_variables").max() <= 1.0001
        # The original name can only be written instead of the correct one where it is absent.
        absent = g("expected_absent")
        assert not (g("writes_expected") & ~absent).any()
        assert not (g("writes_expected") & g("right")).any()
        assert np.isfinite(g("expected_logp")[absent]).all()
        assert np.isnan(g("expected_logp")[~absent]).all()
        # The same items and the same twins under every naming.
        assert (g("has_twin") == z["identity.has_twin"]).all()
        assert (g("fn") == z["identity.fn"]).all() and (g("occ") == z["identity.occ"]).all()
        assert (g("n_cand") == z["identity.n_cand"]).all()
    # With the original names the expected token is the correct one: it is never absent.
    assert not z["identity.expected_absent"].any()
    # One character per token: a new name is absent unless it starts like a candidate.
    assert z["samelen.expected_absent"].mean() > 0.3
    for block in ("all", "with_twin"):
        s = out["summary"][block]
        for view in VIEWS:
            assert sum(s[view]["among"].values()) == pytest.approx(1.0)
            assert sum(s[view]["writes"].values()) == pytest.approx(1.0)
            assert sum(s[view]["prior_writes"].values()) == pytest.approx(1.0)
            assert s[view]["accuracy"] == pytest.approx(s[view]["writes"]["correct"])
    assert out["summary"]["all"]["identity"]["writes_expected"] is None


def test_qwen2_is_read_as_llama(tmp_path):
    """Qwen2 has Llama's modules, with biases on the projections; the run checks itself."""
    from transformers import AutoTokenizer

    from test_pointer import toy_tokenizer

    run, options = small_checkpoint(tmp_path, "qwen2")
    saved = AutoTokenizer.from_pretrained(options[options.index("--model") + 1])
    if len(saved) != len(toy_tokenizer()):
        pytest.skip("this transformers version loads the Qwen2 tokenizer class with its own tokens")
    run_experiment(
        options + ["--experiments", "pointer,conflict", "--pointer-controls", "2", "--qk-heads", "2"]
    )
    out = json.loads((run / "results" / "pointer.json").read_text())
    assert out["architecture"] == "llama"
    for view in ("identity", "samelen"):
        check = out["selfcheck"][view]
        assert check["null_mask_logit_error"] < 2e-3
        assert check["hidden_tokens_change_decision_logits"] < 2e-3
        assert check["null_force_logit_error"] < 2e-3
        assert check["attention_times_values_error"] < 1e-3
        assert check["decomposition"]["logits"] < 1e-2
    assert json.loads((run / "results" / "conflict.json").read_text())["n_occurrences_splitB"] > 0


def test_bos_moves_every_position_by_one():
    """With --bos the same items are scored, one position later, after the BOS token."""
    from types import SimpleNamespace

    import env
    from circuits import Scene
    from test_followup import SOURCE, real_tokenizer

    DM = env.lib_module("decmech")
    tok = real_tokenizer()
    if tok.bos_token_id is None:
        pytest.skip("the tokenizer has no BOS token")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sources = [SOURCE, SOURCE.replace("load", "read").replace("total", "count")]
    names = [["path", "handle", "index", "line", "total", "value", "items", "word", "rest"],
             ["path", "handle", "index", "line", "count", "value", "items", "word", "rest"]]
    texts = {"identity": dict(enumerate(sources))}
    occs = {f: {"identity": DM.occurrences(src, src, names[f])} for f, src in enumerate(sources)}
    assert all(o["identity"] for o in occs.values())
    scenes = [
        Scene(tok, DM, texts, occs, [0, 1], ("identity",),
              SimpleNamespace(max_len=320, split_seed=0, bos=bos), "cpu")
        for bos in (False, True)
    ]
    plain, with_bos = scenes
    assert plain.items == with_bos.items and sum(map(len, plain.items.values())) > 10
    for f in (0, 1):
        assert with_bos.ids["identity"][f] == [tok.bos_token_id] + plain.ids["identity"][f]
        for oi in plain.items[f]:
            assert with_bos.query("identity", f, oi) == plain.query("identity", f, oi) + 1
            assert with_bos.gold("identity", f, oi) == plain.gold("identity", f, oi)
            assert with_bos.answers("identity", f, oi) == [p + 1 for p in plain.answers("identity", f, oi)]
    ids, mask = with_bos.inputs("identity", [0, 1])
    assert (ids[:, 0] == tok.bos_token_id).all() and mask[:, 0].all()
