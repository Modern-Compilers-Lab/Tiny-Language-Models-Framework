"""Tests of the pointer experiment: hidden positions on every architecture, candidate
tokens, attention edits, the summaries, and a run on small random models."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from adapter import Layout
from test_experiment import tiny_model
from test_followup import SOURCE, real_tokenizer, tiny_bigcode

HERE = Path(__file__).resolve().parents[1]
IDS = torch.tensor([[1, 3, 7, 8, 2, 9, 4, 6, 5, 11], [4, 8, 1, 2, 3, 5, 7, 7, 2, 2]])


@pytest.mark.parametrize("kv", [1, 4])
def test_hiding_mask_equals_the_hook_that_rebuilds_attention(kv):
    from pointer import hiding_mask
    from predcopy import blocking

    torch.manual_seed(2)
    model = tiny_bigcode(kv)
    hide = torch.zeros_like(IDS, dtype=torch.bool)
    hide[:, [2, 3, 5]] = True
    with torch.no_grad():
        base = model(IDS).logits
        with blocking(model, Layout(model), hide):
            hooked = model(IDS).logits
        masked = model(IDS, attention_mask=hiding_mask(hide, torch.float32)).logits
        null = model(IDS, attention_mask=hiding_mask(torch.zeros_like(hide), torch.float32)).logits
    torch.testing.assert_close(masked, hooked, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(null, base, atol=2e-5, rtol=1e-4)
    assert (masked[:, 6:] - base[:, 6:]).abs().max() > 1e-4


@pytest.mark.parametrize("arch,kv", [("gpt_bigcode", 1), ("llama", 4), ("llama", 2), ("gpt_neox", 4)])
def test_hidden_positions_are_invisible_on_every_architecture(arch, kv):
    from pointer import hiding_mask

    torch.manual_seed(4)
    model = tiny_model(arch, kv)
    hide = torch.zeros_like(IDS, dtype=torch.bool)
    hide[:, [2, 3, 5]] = True
    changed = IDS.clone()
    changed[:, [2, 3, 5]] = torch.tensor([30, 31, 32])
    mask = hiding_mask(hide, torch.float32)
    with torch.no_grad():
        base = model(IDS).logits
        null = model(IDS, attention_mask=hiding_mask(torch.zeros_like(hide), torch.float32)).logits
        hidden = model(IDS, attention_mask=mask, output_attentions=True)
        hidden_changed = model(changed, attention_mask=mask).logits
        plain_changed = model(changed).logits
    torch.testing.assert_close(null, base, atol=2e-5, rtol=1e-4)
    # No position after a hidden one attends to it, in any layer or head.
    for weights in hidden.attentions:
        assert float(weights[:, :, 6:, [2, 3, 5]].abs().max()) == 0.0
        assert float(weights[:, :, 4, [2, 3]].abs().max()) == 0.0
        # A hidden position still sees itself.
        assert float(weights[:, :, 3, 3].min()) > 0.0
    torch.testing.assert_close(hidden.logits[:, 6:], hidden_changed[:, 6:], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(hidden.logits[:, :2], base[:, :2], atol=2e-5, rtol=1e-4)
    assert (plain_changed[:, 6:] - base[:, 6:]).abs().max() > 1e-4
    assert (hidden.logits[:, 6:] - base[:, 6:]).abs().max() > 1e-4


def test_candidate_tokens_are_those_of_the_text():
    from pointer import tokens_here

    tok = real_tokenizer()
    enc = tok(SOURCE, add_special_tokens=False, return_offsets_mapping=True)
    starts = {}
    for token, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
        piece = SOURCE[a:b]
        starts[a + len(piece) - len(piece.lstrip())] = token
    lines = SOURCE.splitlines(keepends=True)
    checked = 0
    for node in ast.walk(ast.parse(SOURCE)):
        if isinstance(node, ast.Name):
            x = sum(len(line) for line in lines[: node.lineno - 1]) + node.col_offset
            assert tokens_here(tok, SOURCE, x, [node.id]) == [starts[x]]
            checked += 1
    assert checked > 10
    # Another name at the same place is tokenized as it would be there: with the space.
    x = SOURCE.index("total +=")
    assert SOURCE[x - 1] == " "
    there = tokens_here(tok, SOURCE, x, ["path", "handle"])
    assert there == [tok.encode(" path")[0], tok.encode(" handle")[0]]
    after_bracket = SOURCE.index("path", SOURCE.index("open("))
    assert tokens_here(tok, SOURCE, after_bracket, ["handle"]) == [tok.encode("handle")[0]]
    # "(_" is one token, so a name that starts with "_" after a bracket has no clean first token.
    assert tokens_here(tok, "f(_x)", 2, ["_x"]) == [None]


def test_selfcheck_keeps_the_token_at_the_decision():
    """A decision token that is also a piece of an earlier variable is hidden from later
    positions like the others, but it is not replaced: the decision reads its own token."""
    from pointer import Meter

    torch.manual_seed(0)
    model = tiny_bigcode(1)
    layout = Layout(model)

    class OneBatch:
        def inputs(self, view, functions):
            return IDS.clone(), torch.ones_like(IDS)

    vocabulary = list(range(model.config.vocab_size))
    meter = Meter(OneBatch(), model, layout, vocabulary, [(1, 2), (0, 1)], [1, 2], "cpu")
    queries = [
        dict(f=0, q=5, gold=4, gold_c=0, cands=[dict(first=[2], pieces=[5]), dict(first=[3], pieces=[])]),
        dict(f=1, q=6, gold=7, gold_c=1, cands=[dict(first=[1], pieces=[2]), dict(first=[4], pieces=[])]),
    ]
    run = meter.plain("identity", queries)
    assert meter.positions(run, queries, "all")[0, 5]
    check = meter.selfcheck(run, queries)
    assert check["hidden_tokens_change_decision_logits"] < 2e-3
    assert check["hidden_positions_checked"] == 6


def test_attention_edits_do_what_their_names_say():
    from pointer import Meter

    torch.manual_seed(0)
    model = tiny_bigcode(1)
    layout = Layout(model)
    heads = [(1, 2), (0, 1), (1, 0)]
    meter = Meter(None, model, layout, None, heads, [1, 3], "cpu")
    B, T = 2, 8
    att = torch.rand(B, layout.L, layout.H, T)
    att[:, :, :, 6:] = 0
    att = att / att.sum(-1, keepdim=True)
    run = SimpleNamespace(ids=torch.zeros(B, T, dtype=torch.long), att=att)
    queries = [
        dict(q=5, gold_c=1, cands=[dict(first=[0, 3], pieces=[4]), dict(first=[2], pieces=[])]),
        dict(q=5, gold_c=0, cands=[dict(first=[1], pieces=[]), dict(first=[5], pieces=[])]),
    ]
    cand_att = []
    for j, x in enumerate(queries):
        cand_att.append(torch.stack([att[j][:, :, c["first"]].sum(-1) for c in x["cands"]]))
    oracle = torch.zeros(B, T)
    oracle[0, 2] = 1.0
    oracle[1, 1] = 1.0
    for k in (1, 3):
        edits, choice = meter.edits(run, queries, cand_att, k, oracle)
        assert set(edits) == set(meter.interventions)
        for j, x in enumerate(queries):
            score = [sum(float(cand_att[j][c, l, h]) for l, h in heads[:k]) for c in range(2)]
            assert choice[j] == int(np.argmax(score))
        for name, rows in edits.items():
            assert set(rows) == set(heads[:k])
            for (l, h), row in rows.items():
                base = att[:, l, h]
                torch.testing.assert_close(row.sum(-1), torch.ones(B), atol=1e-5, rtol=0)
                if name == "sharp2":
                    expected = base**2 / (base**2).sum(-1, keepdim=True)
                    torch.testing.assert_close(row, expected, atol=1e-6, rtol=1e-5)
                    assert (row.max(-1).values >= base.max(-1).values - 1e-6).all()
                elif name == "varsonly":
                    assert float(row[0, [1, 4, 5, 6, 7]].abs().max()) == 0.0
                    assert float(row[1, [0, 2, 3, 4, 6, 7]].abs().max()) == 0.0
                    # Relative preferences among the variables are kept.
                    torch.testing.assert_close(
                        row[0, 0] / row[0, 2], base[0, 0] / base[0, 2], atol=0, rtol=1e-4
                    )
                elif name == "selfforce":
                    for j, x in enumerate(queries):
                        first = x["cands"][choice[j]]["first"]
                        assert float(row[j, first].sum()) == pytest.approx(1.0)
                        assert float(row[j, first].min()) == pytest.approx(1.0 / len(first))
                elif name == "oracle":
                    torch.testing.assert_close(row, oracle)
                elif name == "mix50":
                    torch.testing.assert_close(row, 0.5 * base + 0.5 * oracle, atol=1e-6, rtol=1e-5)
    # Without the answer, the edits that use it are not made.
    edits, _ = meter.edits(run, queries, cand_att, 1, None)
    assert set(edits) == {"sharp2", "sharp4", "varsonly", "selfforce"}
    # A head with no attention on the variables falls back to all of them equally.
    run.att[0, 1, 2, [0, 2, 3]] = 0
    edits, _ = meter.edits(run, queries, cand_att, 1, None)
    torch.testing.assert_close(edits["varsonly"][(1, 2)][0, [0, 2, 3]], torch.full((3,), 1 / 3))


def hand_made_records():
    """Three items, two heads in one layer; views differ only in what the model predicts."""
    L, H = 1, 2

    def view(right, pred_kind, logits, hid_logits, att_head0):
        n_cand = [2, 3, 1]
        gold_c = [1, 0, 0]
        n = sum(n_cand)
        att = np.zeros((n, L, H), dtype=np.float16)
        att[:, 0, 0] = att_head0
        att[:, 0, 1] = 0.1
        z = dict(
            fn=[0, 0, 1],
            occ=[1, 2, 1],
            q=[5, 9, 4],
            n_cand=n_cand,
            gold_c=gold_c,
            n_locals=[3, 3, 1],
            gold_tok=[11, 10, 20],
            prev_tok=[1, 1, 1],
            gold_written=[False, False, True],
            same_token=[True, True, False],
            right=right,
            logp=[-0.1, -2.0, -3.0],
            margin=[2.0, -1.0, -4.0],
            pred_kind=pred_kind,
            p_cands=[0.9, 0.5, 0.1],
            best_out=[0.0, 1.0, 5.0],
            gold_logit=[3.0, 2.0, 1.0],
            hid_right=[False, False, False],
            hid_logp=[-5.0, -6.0, -7.0],
            hid_margin=[-4.0, -5.0, -6.0],
            hid_pred_kind=[3, 3, 2],
            hid_p_cands=[0.01, 0.02, 0.0],
            hid_best_out=[4.0, 4.0, 4.0],
            hid_gold_logit=[0.0, -1.0, -2.0],
            own_right=[False, False, False],
            own_logp=[-5.0, -6.0, -7.0],
            own_margin=[-3.0, -4.0, -6.0],
            c_is_gold=[False, True, True, False, False, True],
            c_tok=[10, 11, 10, 11, 12, 20],
            c_n_occ=[1, 2, 3, 1, 1, 1],
            c_dist_last=[1, 3, 2, 5, 1, 2],
            c_dist_first=[4, 4, 8, 5, 1, 2],
            c_kind=[0, 5, 0, 5, 1, 5],
            c_last_written=[True, False, False, True, True, True],
            c_n_written=[1, 1, 1, 1, 1, 1],
            c_same_line=[False, False, False, False, True, False],
            c_logit=np.array(logits, dtype=np.float32),
            c_hid_logit=np.array(hid_logits, dtype=np.float32),
            c_att=att,
            c_dla=(att.astype(np.float32) * 10).astype(np.float16),
            int_right=np.zeros((3, 1, 8), dtype=bool),
            int_logp=np.full((3, 1, 8), -1.0, dtype=np.float32),
            int_margin=np.zeros((3, 1, 8), dtype=np.float32),
            self_choice=np.array([[1], [1], [0]], dtype=np.int16),
        )
        z["int_right"][:, 0, 4] = True  # the oracle repairs everything
        return z

    views = dict(
        identity=view(
            [True, True, True], [0, 0, 0], [1.0, 3.0, 2.0, 0.0, 1.0, 1.0], [0, 2, 1, 0, 0, -2], [0.2, 0.6, 0.3, 0.4, 0.1, 0.5]
        ),
        samelen=view(
            [True, False, False], [0, 1, 3], [1.0, 3.0, 2.0, 0.0, 2.5, 1.0], [0, 0, 0, 0, 0, -2], [0.2, 0.6, 0.3, 0.4, 0.1, 0.5]
        ),
    )
    z = dict(
        heads=np.array([[0, 0], [0, 1]], dtype=np.int16),
        ks=np.array([1], dtype=np.int16),
        interventions=np.array(
            ["sharp2", "sharp4", "varsonly", "selfforce", "oracle", "mix25", "mix50", "mix75"]
        ),
        views=np.array(["identity", "samelen"]),
        shape=np.array([L, H], dtype=np.int16),
    )
    for name, arrays in views.items():
        for key, value in arrays.items():
            z[name + "." + key] = np.asarray(value)
    return z


def test_summaries_of_hand_made_records():
    import pointer_analysis as PA

    z = hand_made_records()
    out = PA.analyze(z)
    s = out["samelen"]
    assert s["n"] == 3 and s["accuracy"] == pytest.approx(1 / 3)
    assert s["chance"] == pytest.approx((1 / 2 + 1 / 3 + 1) / 3)
    # Head L0.H0 attends most to: the correct variable, a wrong one (0.4 > 0.3), the only one.
    k1 = s["pointer"]["k1"]
    assert k1["top1"] == pytest.approx(2 / 3)
    assert k1["gold_share"] == pytest.approx((0.6 / 0.8 + 0.3 / 0.8 + 1.0) / 3, abs=1e-3)
    assert k1["attention_on_gold"] == pytest.approx((0.6 + 0.3 + 0.5) / 3, abs=1e-3)
    assert k1["attention_on_variables"] == pytest.approx((0.8 + 0.8 + 0.5) / 3, abs=1e-3)
    # Among the candidates' tokens: item 0 right (3 > 1), item 1 wrong (2.5 > 2), item 2 alone.
    assert s["restricted"]["accuracy"] == pytest.approx(2 / 3)
    assert s["heuristics"]["most_recent"] == pytest.approx(1 / 3)
    assert s["heuristics"]["most_frequent"] == pytest.approx(1.0)
    assert s["predicted"]["wrong"]["other_candidate"] == pytest.approx(0.5)
    assert s["interventions"]["k1"]["oracle"]["repair"] == 1.0
    assert s["interventions"]["k1"]["sharp2"]["damage"] == 1.0
    assert s["interventions"]["k1"]["self_choice_is_gold"] == pytest.approx(2 / 3)
    # The direct logit was set to ten times the attention, on both heads.
    fit = s["copy_logit"]
    assert fit["gold_direct"] == pytest.approx(10 * ((0.6 + 0.3 + 0.5) / 3 + 0.1), abs=2e-2)
    # With every variable hidden, the original names still rank the right candidate first twice.
    assert out["identity"]["hidden_all"]["restricted_accuracy"] == pytest.approx(1.0)
    assert s["hidden_all"]["restricted_accuracy"] == pytest.approx(2 / 3)

    paired = out["paired"]
    assert paired["failures"] == 2 and paired["retained"] == 1
    assert paired["retention"] == pytest.approx(1 / 3)
    groups = paired["k1"]["failures"]
    assert groups["pointer_on_another_variable"]["n"] == 1
    assert groups["token_not_copyable"]["n"] == 1
    assert sum(g["n"] for g in groups.values()) == paired["failures"]
    assert paired["k1"]["same_choice"] == 1.0

    cal = PA.calibration([0.95, 0.95, 0.55, 0.55], [True, True, True, False])
    assert cal["ece"] == pytest.approx(0.5 * 0.05 + 0.5 * 0.05)
    probs = PA.softmax_rows(np.array([[0.0, np.log(3.0), -np.inf]]))
    assert probs[0] == pytest.approx([0.25, 0.75, 0.0])


def toy_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<eos>": 0, **{s: i + 1 for i, s in enumerate(alphabet)}}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<eos>")


def small_checkpoint(tmp_path, arch):
    """A random model of one architecture, its tokenizer and a lexicon; run.py options."""
    from transformers import AutoModelForCausalLM, GPTBigCodeConfig, GPTNeoXConfig, LlamaConfig

    from lexicon import build

    tok = toy_tokenizer()
    n = len(tok)
    config = {
        "gpt_bigcode": lambda: GPTBigCodeConfig(
            vocab_size=n, n_embd=64, n_head=4, n_layer=2, n_positions=320,
            attn_pdrop=0, resid_pdrop=0, embd_pdrop=0, multi_query=True,
        ),
        "llama": lambda: LlamaConfig(
            vocab_size=n, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, intermediate_size=96, max_position_embeddings=320,
        ),
        "gpt_neox": lambda: GPTNeoXConfig(
            vocab_size=n, hidden_size=64, num_attention_heads=4, num_hidden_layers=2,
            intermediate_size=96, max_position_embeddings=320, rotary_pct=0.25,
            attention_dropout=0, hidden_dropout=0,
        ),
        "qwen2": lambda: __import__("transformers").Qwen2Config(
            vocab_size=n, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, intermediate_size=96, max_position_embeddings=320,
        ),
    }[arch]()
    corpus = HERE / "fixtures"
    records = json.loads((corpus / "real6_corpus.json").read_text())["recs"]
    training = tmp_path / "training.jsonl"
    with open(training, "w") as f:
        for i, record in enumerate(records):
            for copy in range(2):
                f.write(json.dumps(dict(id=f"{i}-{copy}", code=record["src"])) + "\n")
    tok_dir = tmp_path / "tokenizer"
    tok.save_pretrained(tok_dir)
    build([training], tmp_path / "lexicon", tokenizer=str(tok_dir), min_count=2)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).eval()
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    run = tmp_path / "run"
    options = ["--model", str(checkpoint), "--corpus", str(corpus), "--run", str(run)]
    options += ["--lexicon", str(tmp_path / "lexicon")]
    options += ["--n", "40", "--limit", "16", "--ks", "1,2", "--batch", "4", "--threads", "1"]
    return run, options


def run_experiment(options):
    result = subprocess.run(
        [sys.executable, str(HERE / "run.py"), *options],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1"),
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama", "gpt_neox"])
def test_pointer_runs_on_a_small_model_of_every_architecture(tmp_path, arch):
    import pointer_analysis as PA

    run, options = small_checkpoint(tmp_path, arch)
    run_experiment(options + ["--experiments", "pointer", "--pointer-controls", "2"])
    out = json.loads((run / "results" / "pointer.json").read_text())
    assert out["architecture"] == arch and out["ks"] == [1, 2]
    for view in ("identity", "samelen"):
        check = out["selfcheck"][view]
        assert check["null_mask_logit_error"] < 2e-3
        assert check["hidden_tokens_change_decision_logits"] < 2e-3
        assert check["null_force_logit_error"] < 2e-3
        assert check["attention_times_values_error"] < 1e-3
        assert check["hidden_positions_checked"] > 0
    # One character per token: every candidate has a clean first token.
    tokens = out["selfcheck"]["tokens"]
    assert tokens["gold_mismatch"] == 0 and tokens["straddling"] == 0

    z = dict(np.load(run / "results" / "pointer_items.npz"))
    L, H = (int(v) for v in z["shape"])
    heads = [tuple(int(v) for v in h) for h in z["heads"]]
    names = [str(x) for x in z["interventions"]]
    for view in ("identity", "samelen"):
        g = lambda key: z[view + "." + key]  # noqa: E731
        n_items = len(g("q"))
        assert n_items == out["n_occurrences_splitB"] > 0
        n_cand = g("n_cand").astype(int)
        start = np.concatenate([[0], np.cumsum(n_cand)[:-1]])
        gold_row = start + g("gold_c")
        assert g("c_att").shape == (n_cand.sum(), L, H) == g("c_dla").shape
        assert g("c_is_gold").sum() == n_items and g("c_is_gold")[gold_row].all()
        assert (g("c_tok")[gold_row] == g("gold_tok")).all()
        np.testing.assert_allclose(g("c_logit")[gold_row], g("gold_logit"), atol=1e-4)
        np.testing.assert_allclose(g("c_hid_logit")[gold_row], g("hid_gold_logit"), atol=1e-4)
        assert ((g("pred_kind") == 0) == g("right")).all()
        assert ((g("hid_pred_kind") == 0) == g("hid_right")).all()
        # A head's attention on all variables together cannot exceed one.
        item_of = np.repeat(np.arange(n_items), n_cand)
        total = np.zeros((n_items, L, H))
        np.add.at(total, item_of, g("c_att").astype(float))
        assert total.max() < 1.001 and total.min() >= 0
        assert (g("p_cands") <= 1.0001).all() and (g("margin") > 0).sum() == g("right").sum()
        for ki, k in enumerate(int(v) for v in z["ks"]):
            score = sum(g("c_att")[:, l, h].astype(float) for l, h in heads[:k])
            chosen = start + g("self_choice")[:, ki]
            best = np.maximum.reduceat(score, start)
            assert (score[chosen] >= best - 2e-3).all()
            # Forcing the heads on the first choice is the oracle when that choice is right.
            same = g("self_choice")[:, ki] == g("gold_c")
            self_i, oracle_i = names.index("selfforce"), names.index("oracle")
            np.testing.assert_allclose(
                g("int_logp")[same, ki, self_i], g("int_logp")[same, ki, oracle_i], atol=1e-4
            )
            assert np.isfinite(g("int_logp")[:, ki]).all()
        # Controls have no answer to force on.
        assert len(g("x_q")) > 0
        assert np.isnan(g("x_int_logp")[:, :, names.index("oracle")]).all()
        assert np.isfinite(g("x_int_logp")[:, :, names.index("selfforce")]).all()
        assert g("x_var_att").shape == (len(g("x_q")), L, H)
        assert g("x_var_att").astype(float).max() < 1.001
    # The saved summary is what the analysis gives on the saved records.
    again = json.loads(json.dumps(PA.analyze(z)))
    assert again["samelen"]["pointer"] == out["summary"]["samelen"]["pointer"]
    assert again["paired"]["failures"] == out["summary"]["paired"]["failures"]


def test_candidate_scores_pool_positions_like_attention():
    from pointerprobe import candidate_scores

    scores = torch.tensor(
        [[0.0, np.log(2.0), np.log(3.0), 5.0], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32
    )
    cand = torch.tensor([[0, 0, 1, -1], [1, -1, -1, -1]])
    pooled = candidate_scores(scores, cand, 3)
    # A candidate gets the weight of all its positions; padding and absent candidates get none.
    torch.testing.assert_close(pooled[0, :2].exp(), torch.tensor([3.0, 3.0]), rtol=1e-5, atol=0)
    assert pooled[0, 2] == float("-inf") and pooled[1, 0] == float("-inf")
    assert float(pooled[1, 1]) == pytest.approx(1.0)


def test_probe_learns_a_planted_matching_rule():
    """Queries carry a rotated copy of the key of the right candidate; a bilinear scorer
    can learn the rotation, and reaches chance when the answers are shuffled."""
    from pointerprobe import evaluate, fit

    torch.manual_seed(0)
    width, n_fn, n_cand, size = 16, 400, 4, 6
    rotation = torch.linalg.qr(torch.randn(width, width))[0]
    stream = torch.randn(n_fn, size, width)
    gold = torch.randint(0, n_cand, (n_fn,))
    # Position 0 is the decision; positions 1..4 hold one candidate each.
    stream[:, 0] = stream[torch.arange(n_fn), 1 + gold] @ rotation + 0.1 * torch.randn(n_fn, width)

    class FakeTable:
        def __init__(self, rows, answers):
            self.n, self.width_cand = len(rows), n_cand
            self.fn = rows
            self.gold = answers
            self.pos = torch.arange(1, 1 + n_cand).repeat(self.n, 1)
            self.cand = torch.arange(n_cand).repeat(self.n, 1)

        def batch(self, stream, index):
            fn = self.fn[index]
            return stream[fn, 0], stream[fn[:, None], self.pos[index]], self.cand[index], self.gold[index]

    rows = torch.arange(n_fn)
    options = SimpleNamespace(probe_lr=1e-2, probe_decay=0.0, probe_epochs=25, probe_batch=32)

    def tables(answers):
        return dict(train=FakeTable(rows[:250], answers[:250]), dev=FakeTable(rows[250:300], answers[250:300]))

    probe, info = fit(width, 8, [("v", tables(gold))], {"v": stream}, options, 0, "cpu")
    test = FakeTable(rows[300:], gold[300:])
    assert float(evaluate(probe, test, stream).float().mean()) > 0.9
    assert info["dev_accuracy"] > 0.9 and 1 <= info["best_epoch"] <= 25
    shuffled = gold[torch.randperm(n_fn)]
    probe, _ = fit(width, 8, [("v", tables(shuffled))], {"v": stream}, options, 0, "cpu")
    assert float(evaluate(probe, FakeTable(rows[300:], shuffled[300:]), stream).float().mean()) < 0.5


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama"])
def test_pointer_probe_runs_on_a_small_model(tmp_path, arch):
    run, options = small_checkpoint(tmp_path, arch)
    run_experiment(
        options + ["--experiments", "pointerprobe", "--probe-layers", "1", "--probe-epochs", "2"]
    )
    out = json.loads((run / "results" / "pointerprobe.json").read_text())
    assert out["architecture"] == arch and out["layers"] == [1]
    assert out["n_train_items"] > 0 and out["n_dev_items"] > 0 and out["n_test_items"] > 0
    assert 0 < out["chance"] < 1
    for view in ("identity", "samelen"):
        table = np.array(out["heads"][view]["all"])
        assert table.shape == (out["n_layer"], out["n_head"])
        assert 0 <= table.min() and table.max() <= 1
        assert out["heads"][view]["best_accuracy"] == pytest.approx(table.max(), abs=1e-4)
    for training in ("identity", "samelen", "both"):
        cell = out["probes"]["L1"][training]
        for view in ("identity", "samelen"):
            assert 0 <= cell["test_" + view] <= 1
            parts = cell["agreement_" + view]
            assert sum(parts.values()) == pytest.approx(1.0)
            assert parts["both"] + parts["probe_only"] == pytest.approx(cell["test_" + view])
