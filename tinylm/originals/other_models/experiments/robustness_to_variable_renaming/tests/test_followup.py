"""Tests of the follow-up analyses: roles, hidden positions, stable names, probes, and a run
of the four modules on a small random GPT-BigCode with the real tokenizer."""

import ast
import json
import random
from pathlib import Path

import pytest
import torch

from adapter import Layout

HERE = Path(__file__).resolve().parents[1]
TOKENIZER = "bigcode/tiny_starcoder_py"


def tiny_bigcode(kv, vocab=40, layers=2, positions=64):
    from transformers import AutoModelForCausalLM, GPTBigCodeConfig

    cfg = GPTBigCodeConfig(
        vocab_size=vocab,
        n_embd=64,
        n_layer=layers,
        n_head=4,
        n_positions=positions,
        multi_query=kv == 1,
        attn_pdrop=0,
        resid_pdrop=0,
        embd_pdrop=0,
    )
    cfg._attn_implementation = "eager"
    return AutoModelForCausalLM.from_config(cfg).eval()


def real_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    except OSError:
        pytest.skip("the model tokenizer is not cached")


SOURCE = '''def load(path, verbose=False, *rest, **options):
    total = 0
    with open(path) as handle:
        for index, line in enumerate(handle):
            total += len(line)
    try:
        value = int(total)
    except ValueError as error:
        value = None
    items = [word for word in rest]
    return value, items
'''


def test_roles_follow_the_first_binding():
    import roles as R

    found = R.source_roles(SOURCE)
    assert found["path"] == "param"
    assert found["verbose"] == "param=const:bool"
    assert found["rest"] == "param:*" and found["options"] == "param:**"
    assert found["total"] == "assign:const:int"
    assert found["handle"] == "with:call:open"
    assert found["index"] == "for:call:enumerate#0"
    assert found["line"] == "for:call:enumerate#1"
    assert found["error"] == "except"
    assert found["items"] == "assign:list"
    assert found["word"] == "comp:name"
    assert R.kind(found["line"]) == "for" and R.kind(found["verbose"]) == "param"
    assert R.fallbacks(found["index"]) == ["for:call:enumerate#0", "for"]
    assert R.source_roles(SOURCE, ["path", "missing"]) == {"path": "param", "missing": "other"}


def test_role_table_counts_each_function_once(tmp_path):
    import roles as R

    data = tmp_path / "train.jsonl"
    rows = [SOURCE] * 3 + ["def broken(:\n"]
    data.write_text("".join(json.dumps(dict(code=c)) + "\n" for c in rows))
    manifest = R.build(data, tmp_path / "roles", docs=10, workers=1)
    table = R.load(tmp_path / "roles")
    assert manifest["files_read"] == 4 and manifest["parse_failures"] == 1
    assert table["for"]["index"] == 3 and table["for"]["line"] == 3
    assert table["param"]["path"] == 3
    assert "self" not in table.get("param", {})


@pytest.mark.parametrize("kv", [1, 4])
def test_hidden_positions_are_invisible_and_an_empty_mask_changes_nothing(kv):
    from predcopy import blocking

    torch.manual_seed(2)
    model = tiny_bigcode(kv)
    layout = Layout(model)
    ids = torch.tensor([[1, 3, 7, 8, 2, 9, 4, 6, 5, 11], [4, 8, 1, 2, 3, 5, 7, 7, 2, 2]])
    with torch.no_grad():
        base = model(ids).logits
        with blocking(model, layout, torch.zeros_like(ids, dtype=torch.bool)):
            same = model(ids).logits
    torch.testing.assert_close(same, base, atol=2e-5, rtol=1e-4)
    hide = torch.zeros_like(ids, dtype=torch.bool)
    hide[:, [2, 3, 5]] = True
    changed = ids.clone()
    changed[:, [2, 3, 5]] = torch.tensor([30, 31, 32])
    with torch.no_grad():
        with blocking(model, layout, hide):
            hidden = model(ids).logits
            hidden_changed = model(changed).logits
        plain_changed = model(changed).logits
    # Positions after the hidden ones no longer see them, so their tokens do not matter.
    torch.testing.assert_close(hidden[:, 6:], hidden_changed[:, 6:], atol=1e-5, rtol=1e-4)
    # Positions before them are untouched by the mask.
    torch.testing.assert_close(hidden[:, :2], base[:, :2], atol=2e-5, rtol=1e-4)
    assert (plain_changed[:, 6:] - base[:, 6:]).abs().max() > 1e-4
    assert (hidden[:, 6:] - base[:, 6:]).abs().max() > 1e-4


def test_hidden_positions_need_gpt_bigcode():
    from predcopy import blocking

    from test_experiment import tiny_model

    model = tiny_model("llama", 2)
    with pytest.raises(ValueError, match="GPT-BigCode"):
        with blocking(model, Layout(model), torch.zeros(1, 4, dtype=torch.bool)):
            pass


def test_stable_names_split_the_same_way_after_a_space():
    from stabletok import Stability, stable_mapping

    tok = real_tokenizer()
    stable = Stability(tok)
    assert stable("data")
    assert not stable("wpfocus")
    lexicon = {"data", "value"}
    rec = dict(src="def f(a, bb, ccc):\n    return a + bb + ccc", names=["a", "bb", "ccc"], others=[])
    stats = __import__("collections").Counter()
    mapping = stable_mapping(rec, lexicon, stable, random.Random(0), stats)
    assert set(mapping) == {"a", "bb", "ccc"}
    for old, new in mapping.items():
        assert stable(new) and new not in lexicon and len(new) >= len(old)
        assert new not in {"a", "bb", "ccc", "f", "return"}
    assert len(set(mapping.values())) == 3 and stats["names"] == 3


def metaspace_tokenizer():
    """A small tokenizer built like CodeLlama's: it puts a space before any text it encodes and
    drops the space at the start of what it decodes."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    pieces = ["<unk>", "▁", "▁x", "x", "a", "(", "(z", "z", "▁z", "in", "▁in",
              "w", "p", "wp", "▁w", "qq"]
    # Log-probabilities: after a space "wp" splits as "_w" + "p", after a bracket as "wp".
    scores = {"▁": -3.0, "wp": -1.0, "▁w": -1.0, "p": -1.0, "w": -2.0}
    model = models.Unigram([(p, scores.get(p, -1.0)) for p in pieces], unk_id=0)
    core = Tokenizer(model)
    core.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="first", split=False)
    core.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="first", split=False)
    return PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>")


def test_a_word_initial_token_does_not_continue_the_identifier_before_it():
    from adapter import continues_identifier

    tok = metaspace_tokenizer()
    word, inner = tok.convert_tokens_to_ids("▁in"), tok.convert_tokens_to_ids("in")
    assert tok.decode([word]) == "in"  # alone, the space is lost
    cont = continues_identifier(tok, len(tok))
    assert not cont[word] and cont[inner]


def test_stable_names_are_split_in_context():
    from stabletok import Stability, written_before

    tok = metaspace_tokenizer()
    stable = Stability(tok)
    assert stable.pieces(" ", "wp") == ("w", "p") and stable.pieces("(", "wp") == ("wp",)
    assert stable("in") and not stable("wp")
    assert stable.pieces("(", "z") is None and not stable("z")  # the bracket joins the name
    assert stable("z", (" ",))
    assert stable.pieces(" ", "qq") is None and stable("qq", ("(",))  # the space is a token alone
    src = "def f(a):\n    return [a] + -a"
    assert written_before(src, "a") == (" ", "(", "-", "[")


def test_written_positions_cover_parameters_targets_and_except_names():
    import env
    from features import assigned_offsets

    DM = env.lib_module("decmech")
    offsets = assigned_offsets(DM, SOURCE)
    lines = SOURCE.splitlines(keepends=True)

    def at(row, word, nth=0):
        start = sum(len(x) for x in lines[: row - 1])
        col = -1
        for _ in range(nth + 1):
            col = lines[row - 1].index(word, col + 1)
        return start + col

    assert at(1, "path") in offsets and at(1, "verbose") in offsets
    assert at(2, "total") in offsets
    assert at(3, "handle") in offsets and at(3, "path") not in offsets
    assert at(5, "total") in offsets  # augmented assignment writes the name
    assert at(8, "error") in offsets
    assert at(11, "value") not in offsets


def test_probe_separates_a_linear_label():
    from features import fit_probe

    torch.manual_seed(0)
    x = torch.randn(400, 8)
    y = (x[:, 0] > 0).long()
    result = fit_probe(x[:300], y[:300], x[300:], y[300:], 2)
    assert result["accuracy"] > 0.9 and result["majority_baseline"] < 0.7
    assert fit_probe(x[:10], torch.zeros(10, dtype=torch.long), x[10:], y[10:], 2) is None


def test_role_mapping_uses_role_names_and_falls_back_to_the_kind():
    from collections import Counter

    from rolematch import role_mapping

    table = {
        "for:call:enumerate#0": {"i": 50, "idx": 20, "n": 5, "k": 3},
        "for": {"item": 9, "x": 8, "elem": 7},
        "param": {"name": 9, "value": 8, "data": 7, "obj": 5},
    }
    src = "def f(arg):\n    for pos, thing in enumerate(arg):\n        print(pos, thing)\n"
    rec = dict(src=src, names=["arg", "pos", "thing"], others=["print", "enumerate"])
    stats = Counter()
    mapping = role_mapping(rec, table, random.Random(1), stats)
    assert mapping["pos"] in {"i", "idx", "n", "k"}
    assert mapping["thing"] in {"item", "x", "elem"}
    assert mapping["arg"] in {"name", "value", "data", "obj"}
    # "param" has no finer role, so it counts as a role-level choice.
    assert stats["level_role"] == 2 and stats["level_kind"] == 1
    assert len(set(mapping.values())) == 3
    ast.parse(src)
    assert role_mapping(rec, {"param": {"a": 1}}, random.Random(1), Counter()) is None


def test_followup_modules_run_on_a_small_model(tmp_path):
    """The four modules end to end; the model is random, so only the checks are tested."""
    import os
    import subprocess
    import sys

    import roles as R
    from lexicon import build

    tok = real_tokenizer()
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
    R.build(training, tmp_path / "roles", docs=1000, workers=1)
    torch.manual_seed(0)
    model = tiny_bigcode(1, vocab=len(tok), layers=4, positions=320)
    checkpoint = tmp_path / "checkpoint"
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    run = tmp_path / "run"
    options = ["--model", str(checkpoint), "--corpus", str(corpus), "--run", str(run)]
    options += ["--lexicon", str(tmp_path / "lexicon"), "--roles", str(tmp_path / "roles")]
    options += ["--experiments", "predcopy,rolematch,stabletok,features"]
    options += ["--n", "40", "--limit", "24", "--ks", "1,2", "--qk-heads", "2"]
    options += ["--max-items", "6", "--batch", "4", "--threads", "1"]
    environment = dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, str(HERE / "run.py"), *options],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    out = {p.stem: json.loads(p.read_text()) for p in (run / "results").glob("*.json")}
    assert {"predcopy", "rolematch", "stabletok", "features"} <= set(out)

    pc = out["predcopy"]
    check = pc["selfcheck"]
    assert check["null_mask_logit_error"] < 1e-3
    assert check["hidden_tokens_change_decision_logits"] < 1e-3
    assert check["hidden_positions_checked"] > 0
    split = pc["split"]
    assert split["predicted"]["n"] + split["copied"]["n"] == pc["original_right"]

    rm = out["rolematch"]
    assert rm["n_occurrences_splitB"] > 0 and rm["role_names_used"] > 0
    assert set(rm["retention"]) == {"samelen", "id_to_id", "role"}
    assert sum(v for k, v in rm["mapping_stats"].items() if k.startswith("level_")) > 0

    st = out["stabletok"]
    assert st["stable_names"]["issued"] > 0 and st["stable_names"]["in_lexicon"] == 0
    # Stable names start with the same token wherever they occur.
    for value in st["views"]["stable"]["same_token_share"].values():
        assert value is None or value > 0.99

    # A random model gets almost no item right, so the groups may be empty here; the
    # ablation and margin checks run on the real model (see the GPU check job).
    ft = out["features"]
    check = ft["selfcheck"]
    if ft["groups"]["original_correct"]:
        assert check["null_same"] and check["null_row_error"] < 1e-4
        assert check["sender_sum_error"] < 1e-2
    for group, cell in ft["ablation"].items():
        if ft["ablation_items"][group]:
            senders = {r["sender"] for r in cell["key"]}
            assert {"token", "all_mlps", "L0.MLP", "L0.H0"} <= senders
    assert ft["probes"]["identity"]["written"]["token"] is not None
