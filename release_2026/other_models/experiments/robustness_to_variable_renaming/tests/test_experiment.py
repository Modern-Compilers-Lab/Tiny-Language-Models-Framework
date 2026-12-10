import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from adapter import Layout, resolve_checkpoint, select_heads

HERE = Path(__file__).resolve().parents[1]


def tiny_model(arch, kv):
    from transformers import (
        AutoModelForCausalLM,
        GPTBigCodeConfig,
        GPTNeoXConfig,
        LlamaConfig,
    )

    common = dict(
        vocab_size=40,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        attention_dropout=0.0,
    )
    if arch == "gpt_bigcode":
        cfg = GPTBigCodeConfig(
            vocab_size=40,
            n_embd=64,
            n_layer=2,
            n_head=4,
            n_positions=64,
            multi_query=kv == 1,
            attn_pdrop=0,
            resid_pdrop=0,
            embd_pdrop=0,
        )
    elif arch == "llama":
        cfg = LlamaConfig(**common, intermediate_size=96, num_key_value_heads=kv)
    else:
        cfg = GPTNeoXConfig(
            **common, intermediate_size=96, rotary_pct=0.25, hidden_dropout=0
        )
    cfg._attn_implementation = "eager"
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.mark.parametrize(
    "arch,kv",
    [
        ("gpt_bigcode", 1),
        ("gpt_bigcode", 4),
        ("llama", 4),
        ("llama", 2),
        ("gpt_neox", 4),
    ],
)
def test_value_hooks_reconstruct_head_outputs(arch, kv):
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = tiny_model(arch, kv)
    layout = Layout(model)
    vals, captured = {}, {}
    handles = layout.value_hooks(lambda l, v: vals.__setitem__(l, v))
    for l, p in enumerate(layout.projections):
        handles.append(
            p.register_forward_pre_hook(
                lambda mod, args, l=l: captured.__setitem__(l, args[0].detach().clone())
            )
        )
    ids = torch.tensor([[1, 3, 7, 8, 2], [4, 8, 1, 2, 3]])
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    for l in range(2):
        rebuilt = torch.einsum("bhqk,bkhd->bqhd", out.attentions[l], vals[l]).flatten(
            -2
        )
        torch.testing.assert_close(rebuilt, captured[l], atol=2e-6, rtol=2e-5)
    for h in handles:
        h.remove()
    assert not any(p._forward_pre_hooks for p in layout.projections)


LAYOUTS = [
    ("gpt_bigcode", 1),
    ("gpt_bigcode", 4),
    ("llama", 4),
    ("llama", 2),
    ("gpt_neox", 4),
]


@pytest.mark.parametrize("arch,kv", LAYOUTS)
def test_project_matches_the_value_vectors(arch, kv):
    torch.manual_seed(3)
    model = tiny_model(arch, kv)
    layout = Layout(model)
    values, inputs = {}, {}
    handles = layout.value_hooks(lambda l, v: values.__setitem__(l, v))
    for l, norm in enumerate(layout.input_norms):
        handles.append(
            norm.register_forward_hook(
                lambda mod, args, out, l=l: inputs.__setitem__(l, out.detach())
            )
        )
    with torch.no_grad():
        model(torch.tensor([[1, 3, 7, 8, 2]]))
        _, _, v = layout.project(1, inputs[1])
    for h in handles:
        h.remove()
    torch.testing.assert_close(v, values[1])


@pytest.mark.parametrize("arch,kv", LAYOUTS)
@pytest.mark.parametrize("side", ["key", "query"])
def test_side_hook_changes_only_its_side(arch, kv, side):
    from circuits import recording

    torch.manual_seed(3)
    model = tiny_model(arch, kv)
    layout = Layout(model)
    ids = torch.tensor([[1, 3, 7, 8, 2, 9]])
    with recording(layout) as rec, torch.no_grad():
        base = model(ids, output_attentions=True).attentions[1]
    hidden = layout.input_norms[1](rec.resid[1]).detach()
    handle = layout.side_hook(1, side, hidden)
    with torch.no_grad():
        same = model(ids, output_attentions=True).attentions[1]
    handle.remove()
    torch.testing.assert_close(same, base)
    handle = layout.side_hook(1, side, hidden + torch.randn_like(hidden))
    with recording(layout) as moved, torch.no_grad():
        other = model(ids, output_attentions=True).attentions[1]
    handle.remove()
    assert (other - base).abs().max() > 1e-4
    # Only the attention moved: the values of this layer are the original ones.
    torch.testing.assert_close(moved.values[1], rec.values[1])


@pytest.mark.parametrize("arch,kv", LAYOUTS)
def test_components_sum_to_the_logits_and_forcing_own_rows_changes_nothing(arch, kv):
    from circuits import (
        Readout,
        check_decomposition,
        decomposition_error,
        forcing,
        rank_of,
        recording,
    )

    torch.manual_seed(3)
    model = tiny_model(arch, kv)
    layout = Layout(model)
    readout = Readout(model, layout)
    ids = torch.tensor([[1, 3, 7, 8, 2, 9], [4, 8, 1, 2, 3, 5]])
    bidx, q = torch.arange(2), torch.tensor([4, 3])
    with recording(layout) as rec, torch.no_grad():
        out = model(ids, output_attentions=True)
    check_decomposition(decomposition_error(layout, readout, rec, out.logits, bidx, q))
    rows = {
        (l, h): out.attentions[l][bidx, h, q, :].float()
        for l in range(layout.L)
        for h in range(layout.H)
    }
    with forcing(layout, rows, q), torch.no_grad():
        again = model(ids).logits
    torch.testing.assert_close(again, out.logits, atol=1e-4, rtol=1e-4)
    assert not any(p._forward_pre_hooks for p in layout.projections)
    assert rank_of(torch.tensor([[1.0, 3.0, 2.0]]), torch.tensor([2])).item() == 2


def test_lexicon_and_name_guard(tmp_path):
    import random

    import env
    from lexicon import Lexicon, build, name_hash

    data = tmp_path / "train.jsonl"
    code = "def total_count(xy, value):\n    # hello world\n    return value + xy\n"
    data.write_text(json.dumps(dict(id="1", code=code)) + "\n")
    build([data], tmp_path / "lex", min_count=1)
    lexicon = Lexicon(tmp_path / "lex")
    for name in ("total", "count", "xy", "value", "hello", "world", "return"):
        assert name in lexicon
    assert "qqzzqq" not in lexicon
    assert "Total" not in lexicon
    assert name_hash("total") == name_hash("total")
    assert "value" in lexicon.variables

    # With every one-letter name seen, a one-letter variable must get a longer name.
    class Everything:
        folder = "test"
        manifest = dict(seen_sha256="x")

        def __contains__(self, name):
            return len(name) == 1

    guard = env.NameGuard(Everything())
    name = guard.draw(random.Random(0), 1)
    assert len(name) == 2 and name not in guard.lexicon
    report = guard.report()
    assert report["lengthened_from"] == {"1": 1} and report["in_lexicon"] == 0
    guard.issued.add("a")
    with pytest.raises(ValueError, match="OOD names"):
        guard.report()


def test_lexicon_lookup_does_not_copy_the_array(tmp_path, monkeypatch):
    import numpy as np

    from lexicon import Lexicon, name_hash

    names = ["w%d" % i for i in range(2000)]
    (tmp_path / "variables.json").write_text("{}")
    (tmp_path / "manifest.json").write_text("{}")
    np.save(
        tmp_path / "seen_names.npy",
        np.sort(np.array([name_hash(n) for n in names], dtype=np.uint64)),
    )
    lexicon = Lexicon(tmp_path)
    real = np.searchsorted

    def typed(array, value):
        # An int64 or float64 value would convert the array on every lookup.
        assert np.asarray(value).dtype == np.uint64
        return real(array, value)

    monkeypatch.setattr(np, "searchsorted", typed)
    assert any(name_hash(n) < 2**63 for n in names)
    assert any(name_hash(n) >= 2**63 for n in names)
    assert all(n in lexicon for n in names)
    assert not any(("x%d" % i) in lexicon for i in range(2000))


def test_token_counts_match_a_direct_count(tmp_path):
    from collections import Counter

    from lexicon import token_counts

    data = tmp_path / "t.jsonl"
    data.write_text(
        "\n".join(json.dumps(dict(id=str(i), code="a" * (i % 3))) for i in range(9))
    )
    encoded = dict(a=[1], aa=[1, 2], **{"": []})

    class Tok:
        def __len__(self):
            return 4

        def __call__(self, rows, add_special_tokens):
            return dict(input_ids=[encoded[r] for r in rows])

    counts = token_counts(data, Tok(), batch=2)
    expected = Counter()
    for i in range(9):
        expected.update(encoded["a" * (i % 3)])
    assert counts.tolist() == [expected[i] for i in range(4)]


def test_a4_pairs_have_equal_tokens_and_unseen_names():
    import random

    from upstream import name_pairs, signature, unseen_bank

    # Like BPE on random letters: about one token for every three letters, none for one token.
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            size = len(text.strip())
            return dict(input_ids=[0] * max(2, 1 + size // 3))

    seen = {"abc", "count", "value"}
    tok = Tok()
    bank = unseen_bank(tok, seen, 7, per_length=50)
    assert not seen & {n for names in bank.values() for n in names}
    assert bank == unseen_bank(tok, seen, 7, per_length=50)
    cache = {}
    names = ("count", "value", "total", "items", "lines", "total_count")
    pool = [(n, signature(tok, n, cache)) for n in names]
    rec = dict(src="a + count", names=["a", "b", "c"], others=[])
    familiar, unfamiliar = name_pairs(rec, pool, bank, random.Random(1))
    for old in rec["names"]:
        assert familiar[old] != "count" and unfamiliar[old] not in seen
        assert signature(tok, familiar[old], cache) == signature(
            tok, unfamiliar[old], cache
        )
    # Many functions in a row must keep finding pairs, whatever came before.
    for seed in range(200):
        assert name_pairs(rec, pool[1:], bank, random.Random(seed))


def test_packed_counts_match_the_tokenizer_counts(tmp_path):
    import numpy as np

    from lexicon import packed_counts, token_counts
    from other_models.runtime import digest

    data = tmp_path / "t.jsonl"
    codes = ["a" * (i % 3) for i in range(9)]
    rows = [json.dumps(dict(id=str(i), code=c)) for i, c in enumerate(codes)]
    data.write_text("\n".join(rows))
    encoded = dict(a=[1], aa=[1, 2], **{"": []})

    class Tok:
        def __len__(self):
            return 4

        def __call__(self, rows, add_special_tokens):
            return dict(input_ids=[encoded[r] for r in rows])

    flat = [t for c in codes for t in (*encoded[c], 3)]
    packed = tmp_path / "packed"
    packed.mkdir()
    np.asarray(flat, dtype=np.uint16).tofile(packed / "tokens.bin")
    meta = dict(
        dtype="uint16",
        vocab_size=4,
        eos_token_id=3,
        documents=len(codes),
        limit=0,
        data_sha256=digest(data),
    )
    (packed / "manifest.json").write_text(json.dumps(meta))
    expected = token_counts(data, Tok(), batch=2).tolist()
    assert packed_counts(packed, data, chunk=5).tolist() == expected
    (packed / "manifest.json").write_text(json.dumps(dict(meta, limit=3)))
    with pytest.raises(ValueError):
        packed_counts(packed, data)


def test_suite_entries_must_be_known(tmp_path):
    from run import main

    with pytest.raises(ValueError, match="Unknown entry"):
        main(
            [
                "--suite",
                "paper",
                "--model",
                "m",
                "--corpus",
                "c",
                "--allow-seen-names",
                "--entries",
                "fig7a,nope",
                "--run",
                str(tmp_path),
            ]
        )


def test_unchecked_renaming_must_be_requested():
    import env

    with pytest.raises(ValueError, match="--lexicon"):
        env.guard_names(SimpleNamespace(lexicon=None, allow_seen_names=False))
    with pytest.raises(ValueError, match="exclude"):
        env.guard_names(SimpleNamespace(lexicon="x", allow_seen_names=True))
    assert env.guard_names(SimpleNamespace(lexicon=None, allow_seen_names=True)) is None


def test_familiar_names_avoid_the_function_and_python_names():
    import random

    from circuits import familiar_mapping, frequent_names

    lexicon = SimpleNamespace(
        variables={
            "os": 9,
            "len": 9,
            "count": 8,
            "total": 7,
            "value": 6,
            "__x__": 5,
            "result": 4,
        }
    )
    pool = frequent_names(lexicon, 10)
    assert pool == ["count", "total", "value", "result"]
    rec = dict(src="alpha + count", names=["alpha", "count"], others=["total"])
    mapping = familiar_mapping(rec, pool, random.Random(0))
    # "value" is the only free name of length 5, so "count" moves to the nearest length.
    assert mapping == {"alpha": "value", "count": "result"}
    rec = dict(src="a", names=["a"], others=pool)
    assert familiar_mapping(rec, pool, random.Random(0)) is None
    # A word of the function, here an attribute and a string, is not available either.
    rec = dict(src="a.count + b.total + 'value result'", names=["a"], others=[])
    assert familiar_mapping(rec, pool, random.Random(0)) is None


def test_unsupported_architecture_and_checkpoint_resolution(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        Layout(SimpleNamespace(config=SimpleNamespace(model_type="unknown")))
    (tmp_path / "config.json").write_text('{"training": true}')
    (tmp_path / "model").mkdir()
    (tmp_path / "model/config.json").write_text("{}")
    assert resolve_checkpoint(str(tmp_path)) == str(tmp_path / "model")
    (tmp_path / "model/config.json").unlink()
    with pytest.raises(ValueError, match="No Hugging Face"):
        resolve_checkpoint(str(tmp_path))


def test_head_selection_and_control_budget():
    layout = SimpleNamespace(L=2, H=4)
    pairs = [(l, h) for l in range(2) for h in range(4)]
    ranked = [(1 - i / 10, l, h) for i, (l, h) in enumerate(pairs)]
    a = SimpleNamespace(layers=[1], heads=None, kmax=2)
    assert {r[1] for r in select_heads(ranked, a, layout)} == {1}
    a.kmax = 3
    with pytest.raises(ValueError, match="too small"):
        select_heads(ranked, a, layout)
    a.layers = [2]
    with pytest.raises(ValueError, match="out of range"):
        select_heads(ranked, a, layout)


def test_rates_and_aggregation():
    from report import aggregate
    from score import rate

    assert rate(2, 4) == 0.5
    assert rate(0, 0) is None
    with pytest.raises(ValueError):
        rate(3, 2)
    assert aggregate([1, 2, 3]) == dict(mean=2, sd=1, n_seeds=3)
    assert aggregate([None, 2]) == dict(mean=2, sd=None, n_seeds=1)
    assert aggregate([None]) == dict(mean=None, sd=None, n_seeds=0)
    with pytest.raises(ValueError):
        aggregate([float("nan")])


def test_library_matches_checksums():
    import env

    env.verify_lib()


def test_json_safe_raw_and_quiet_command():
    import env

    clean, paths = env.json_safe_raw({"a": float("nan"), "b": [1.0, float("inf")]})
    assert clean == {"a": None, "b": [1.0, None]} and paths == ["raw.a", "raw.b[1]"]

    def noisy(x):
        print("progress %.4f" % None)
        return x + 1

    assert env.quiet_command(noisy)(1) == 2


@pytest.mark.parametrize("script", sorted(p.name for p in HERE.glob("exp_*.py")))
def test_entry_point_help(script):
    environment = dict(os.environ, PYTHONHASHSEED="0")
    result = subprocess.run(
        [sys.executable, str(HERE / script), "--help"],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    for option in ("--model", "--corpus", "--run"):
        assert option in result.stdout


def test_toy_models_run_all_mechanistic_protocols(tmp_path):
    environment = dict(os.environ, PYTHONHASHSEED="0")
    result = subprocess.run(
        [sys.executable, str(HERE / "toy.py"), "--run", str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    summary = json.loads((tmp_path / "verification.json").read_text())
    assert set(summary) == {"gpt_bigcode", "llama", "gpt_neox"}
    for cell in summary.values():
        assert cell["items"] > 0
        assert cell["selfcheck"]["max_abs_diff"] < 5e-5


def recorded_run(model, layout, ids, q):
    from circuits import recording

    with recording(layout) as rec, torch.no_grad():
        out = model(ids, output_attentions=True)
    return SimpleNamespace(
        ids=ids,
        mask=torch.ones_like(ids),
        rec=rec,
        out=out,
        bidx=torch.arange(len(ids)),
        q=q,
        tokens=ids.tolist(),
    )


def with_random_biases(model):
    # Fresh models have zero biases and unit norms; the score split must also hold without.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or "ln" in name:
                p.add_(0.3 * torch.randn_like(p))
    return model


@pytest.mark.parametrize("kv", [1, 4])
def test_qk1_parts_rebuild_the_score_margin(kv):
    from qkfail import ScoreParts, Split

    torch.manual_seed(5)
    model = with_random_biases(tiny_model("gpt_bigcode", kv))
    layout = Layout(model)
    ids = torch.tensor([[1, 3, 7, 8, 2, 9, 4, 6], [4, 8, 1, 2, 3, 5, 7, 7]])
    run = recorded_run(model, layout, ids, torch.tensor([7, 6]))
    parts = ScoreParts(model, layout)
    assert parts.supported
    split = Split()
    for l in range(layout.L):
        for h in range(layout.H):
            for j, (g, d) in enumerate([(2, 5), (0, 4)]):
                names, matrix, error = parts.margin(run, l, h, j, g, d)
                row = run.out.attentions[l][j, h, int(run.q[j])]
                real = float(torch.log(row[g]) - torch.log(row[d]))
                assert error < 1e-5
                assert abs(matrix.sum() - real) < 1e-4
                assert len(names) == 2 + l * (layout.H + 2) + 1
                split.add(names, matrix)
    summary = split.summary()
    total = sum(sum(row.values()) for row in summary["by_group"].values())
    assert abs(total - summary["margin"]) < 1e-9
    assert abs(sum(summary["key_side"].values()) - summary["margin"]) < 1e-9


def test_qk1_needs_absolute_positions():
    from qkfail import ScoreParts

    model = tiny_model("llama", 2)
    assert not ScoreParts(model, Layout(model)).supported


@pytest.mark.parametrize("arch,kv", [("gpt_bigcode", 1), ("gpt_bigcode", 4)])
def test_key_edit_matches_a_direct_computation(arch, kv):
    from qkfail import key_rows

    torch.manual_seed(6)
    model = with_random_biases(tiny_model(arch, kv))
    layout = Layout(model)
    ids = torch.tensor([[1, 3, 7, 8, 2, 9, 4, 6]])
    q = torch.tensor([6])
    run = recorded_run(model, layout, ids, q)
    heads = [(1, 0), (1, 2)]
    zero = {1: torch.zeros_like(run.rec.resid[1])}
    rows = key_rows(model, layout, run, heads, zero)
    for l, h in heads:
        torch.testing.assert_close(rows[l, h][0], run.out.attentions[l][0, h, 6])
    delta = torch.zeros_like(run.rec.resid[1])
    delta[0, 2] = 10 * torch.randn(layout.E)
    rows = key_rows(model, layout, run, heads, {1: delta})
    norm = layout.input_norms[1]
    query = layout.project(1, norm(run.rec.resid[1]))[0][0, 6]
    key = layout.project(1, norm(run.rec.resid[1] + delta))[1][0, :7]
    for l, h in heads:
        scores = key[:, h] @ query[h] * layout.D**-0.5
        expected = torch.softmax(scores, -1)
        torch.testing.assert_close(rows[l, h][0, :7], expected, atol=1e-5, rtol=1e-4)
        assert rows[l, h][0, 7:].abs().max() == 0
        assert (rows[l, h][0] - run.out.attentions[l][0, h, 6]).abs().max() > 1e-5
    assert not any(m._forward_hooks for m in layout.projections)


def test_positions_are_sorted_into_classes():
    from qkfail import classify

    class Tok:
        words = {0: "\n", 1: " total", 2: " =", 3: " x", 4: "(", 5: "tot", 6: "al"}

        def decode(self, ids):
            return self.words[ids[0]]

    from qkfail import Kinds

    kinds = Kinds(Tok())
    ctx = SimpleNamespace(
        gold={3}, gold_piece={4}, other={5}, other_piece={6}, name_tokens={1}
    )
    tokens = [0, 1, 2, 3, 4, 5, 6, 1, 2, 4, 3]
    assert [classify(p, ctx, tokens, kinds) for p in range(11)] == [
        "first_position",
        "same_token",
        "delimiter",
        "gold",
        "gold_piece",
        "other_variable",
        "other_variable_piece",
        "same_token",
        "delimiter",
        "delimiter",
        "identifier",
    ]
