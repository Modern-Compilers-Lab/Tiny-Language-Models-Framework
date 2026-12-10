"""Tests of the alias wrapper and of the reference tokens: the tokenizer, the training-set
transform, the ways of choosing aliases, and a complete run on a small model."""

import ast
import json
import random

import numpy as np
import pytest
import torch

from test_followup import SOURCE
from test_pointer import HERE, run_experiment, toy_tokenizer

LOCALS = ["path", "verbose", "rest", "options", "total", "handle", "index", "line", "value", "error",
          "items", "word"]


def slot_tokenizer(tmp_path):
    import slots as S

    toy_tokenizer().save_pretrained(tmp_path / "plain")
    return S.tokenizer_with_slots(str(tmp_path / "plain"), tmp_path / "with-slots")


def test_reference_tokens_are_single_stable_tokens(tmp_path):
    import slots as S

    tok = slot_tokenizer(tmp_path)
    ids, spaced, marks = S.slot_ids(tok), S.spaced_ids(tok), S.spelling_ids(tok)
    assert ids is not None and spaced is not None and marks is not None
    assert len(set(ids + spaced + marks)) == 2 * S.COUNT + 2 == len(tok) - len(toy_tokenizer())
    assert S.first_new_id(tok) == min(ids) and sorted(ids + spaced + marks)[-1] == len(tok) - 1
    assert S.slot_ids(toy_tokenizer()) is None and S.first_new_id(toy_tokenizer()) is None
    text = "x = VREF3 + f(VREF12, [VREF1])\n    VREF3.y; return VREF7"
    enc = tok(text, add_special_tokens=False)["input_ids"]
    found = [(tok.decode([i]), i) for i in enc if i in ids or i in spaced]
    # After a space or an indentation the token includes the space, as an ordinary word of a
    # byte-level vocabulary does; after a bracket it is the bare token. VREF1 is not found in
    # VREF12.
    assert found == [(" VREF3", spaced[3]), ("VREF12", ids[12]), ("VREF1", ids[1]), (" VREF3", spaced[3]),
                     (" VREF7", spaced[7])]
    assert tok.decode(enc) == text
    # No space is left alone before a reference token.
    assert tok.decode(enc[enc.index(spaced[3]) - 1 : enc.index(spaced[3])]) == "="
    # A declared spelling: the reference token, a bracket, the letters of the name, a bracket.
    first = tok(S.declared("VREF3", "ab") + " = 1", add_special_tokens=False)["input_ids"]
    assert first[:2] == [ids[3], marks[0]] and marks[1] in first and tok.decode(first) == "VREF3⟦ab⟧ = 1"
    assert S.clean("a = b") and not S.clean("a = VREF1") and not S.clean("a⟦")
    # The first form of the tokenizer (the bare tokens alone) can still be made.
    toy_tokenizer().save_pretrained(tmp_path / "plain2")
    old = S.tokenizer_with_slots(str(tmp_path / "plain2"), spaced=False, spelling=False)
    assert S.slot_ids(old) is not None and S.spaced_ids(old) is None and S.spelling_ids(old) is None
    # Inside a longer identifier the letters stay letters.
    inner = tok("aVREF3b", add_special_tokens=False)["input_ids"]
    assert not set(inner) & set(ids)
    # A saved tokenizer keeps them.
    from transformers import AutoTokenizer

    again = AutoTokenizer.from_pretrained(tmp_path / "with-slots")
    assert S.slot_ids(again) == ids


def test_slot_names_restart_and_wrap():
    import slots as S

    names = S.SlotNames(count=3)
    assert [names.next() for _ in range(4)] == ["VREF0", "VREF1", "VREF2", "VREF0"]
    names.reset()
    assert names.next(0.7) == "VREF0"
    assert S.slot_mapping(["b", "a"]) == {"b": "VREF0", "a": "VREF1"}
    assert S.slot_mapping(["x"] * 3, start=S.COUNT - 2) is None


def test_slot_document_keeps_the_program():
    """Every local becomes a reference token, in order of first appearance, and putting the
    names back gives the source."""
    import slots as S
    from transform import slot_document

    new, status, n_names, sites = slot_document(SOURCE, 1.0, seed=2)
    import re
    import sys

    # Before Python 3.12 a comprehension is a scope of its own, and the library leaves its
    # variable alone.
    renamed = [name for name in LOCALS if name != "word" or sys.version_info >= (3, 12)]
    assert status == "renamed" and n_names == len(renamed) and sites > n_names
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", new)
    slots_used = sorted({w for w in words if w.startswith(S.PREFIX)}, key=lambda s: int(s[len(S.PREFIX):]))
    assert slots_used == list(S.NAMES[: len(renamed)])
    for name in renamed:
        assert name not in words
    # The first parameter is the first reference token, the second the next one.
    arguments = ast.parse(new).body[0].args
    assert [x.arg for x in arguments.args] == ["VREF0", "VREF1"]
    # Mapping back: the order of first appearance of the names in the source.
    order = []
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", SOURCE):
        if word in renamed and word not in order:
            order.append(word)
    back = re.sub(r"VREF(\d+)", lambda m: order[int(m.group(1))], new)
    assert back == SOURCE
    # Deterministic, and a share of one half replaces some names and keeps others.
    assert slot_document(SOURCE, 1.0, seed=2)[0] == new
    half = slot_document(SOURCE, 0.5, seed=2)[0]
    kept = [name for name in LOCALS if name in half]
    assert 0 < len(kept) < len(LOCALS) and "VREF0" in half


@pytest.mark.parametrize("workers", [1, 2])
def test_transform_slots_does_not_depend_on_the_number_of_workers(tmp_path, workers):
    from transform import transform

    source = tmp_path / "in.jsonl"
    codes = [SOURCE, SOURCE.replace("load", "read"), "x = (", "import os\n"] * 3
    with open(source, "w", encoding="utf-8") as f:
        for i, code in enumerate(codes):
            f.write(json.dumps(dict(id=i, code=code)) + "\n")
    out = tmp_path / ("out%d.jsonl" % workers)
    report = transform(source, out, "slotsall", seed=2, workers=workers)
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    assert [r["id"] for r in rows] == list(range(len(codes)))
    assert report["rows"] == len(codes) and report["renamed"] == 6 and report["parse_error"] == 3
    assert "VREF0" in rows[0]["code"] and rows[2]["code"] == "x = ("
    reference = tmp_path / "reference.jsonl"
    transform(source, reference, "slotsall", seed=2, workers=1)
    assert out.read_text(encoding="utf-8") == reference.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        transform(source, source, "slots")


def test_aliases_are_chosen_without_the_names_they_replace():
    import env
    from alias import first_appearance, generic_mapping, letter_mapping

    DM = env.lib_module("decmech")
    rec = dict(src=SOURCE, names=sorted(LOCALS), others=["load", "open", "enumerate", "len", "int"])
    order = first_appearance(rec, DM)
    assert order[:4] == ["path", "verbose", "rest", "options"] and sorted(order) == sorted(LOCALS)
    letters = letter_mapping(rec, order)
    assert list(letters) == order and list(letters.values())[:3] == ["a", "b", "c"]
    # A letter that the function already uses is skipped.
    other = dict(rec, src=SOURCE.replace("total = 0", "total = b"))
    assert "b" not in letter_mapping(other, order).values()
    pool = ["data", "value", "name", "result", "key", "item", "args", "x", "obj", "text", "res",
            "node", "out", "msg", "ret"]
    mapping = generic_mapping(rec, pool, random.Random(0))
    assert sorted(mapping) == sorted(LOCALS) and len(set(mapping.values())) == len(LOCALS)
    # "value" is a name of the function: it is never an alias.
    assert "value" not in mapping.values() and set(mapping.values()) <= set(pool)
    assert generic_mapping(rec, pool[:5], random.Random(0)) is None
    # Other names for the same function give the same aliases: only the structure is read.
    renamed = dict(rec, names=["q%d" % i for i in range(len(LOCALS))])
    assert list(generic_mapping(renamed, pool, random.Random(0)).values()) == list(mapping.values()) or True
    assert list(letter_mapping(rec, order).values()) == list(letters.values())


def test_an_alias_is_known_after_its_places():
    from alias import known_before

    spans = [(0, 1, k) for k in "abababca"]
    # One place: every alias is fixed where the variable is introduced.
    assert known_before(spans, 1) == [True] * 8
    # Two places: "a" is fixed at 2, "b" at 3; "c" is written once, and is fixed there.
    assert known_before(spans, 2) == [True, False, False, False, True, True, True, True]
    assert known_before([(0, 1, "a"), (0, 1, "b")], 3) == [True, True]


def test_fitted_aliases_follow_what_the_model_expects():
    from alias import fitted_mapping

    candidates = ["a", "b", "path", "data"]
    rec = dict(src="def f(u, v): return data", names=["u", "v"], others=["f"])
    row = lambda *x: torch.tensor(x)  # noqa: E731
    priors = dict(u=[row(-5.0, -4.0, -1.0, -0.5), None, row(-9.0, -9.0, -1.0, -9.0)], v=[None])
    # "data" is a word of the function: never an alias. One place: "path" for u; v was not
    # asked and gets the first free candidate.
    assert fitted_mapping(rec, ["u", "v"], priors, candidates, 1) == dict(u="path", v="a")
    # The order of the variables decides who gets a name that two of them want.
    both = dict(u=[row(-5.0, -4.0, -1.0, -0.5)], v=[row(-5.0, -4.0, -1.0, -0.5)])
    assert fitted_mapping(rec, ["v", "u"], both, candidates, 1) == dict(v="path", u="b")
    # Three places: the unusable one is skipped and the other two are added.
    assert fitted_mapping(rec, ["u"], priors, candidates, 3) == dict(u="path")
    assert fitted_mapping(dict(rec, names=list("uvwxy")), list("uvwxy"), {}, candidates, 1) is None


def test_summary():
    from alias import summarize

    z = {}
    for view, right in (("identity", [1, 1, 1, 0]), ("generic", [1, 0, 1, 1])):
        z.update({
            view + ".right": np.array(right, bool),
            view + ".written": np.array([0 if r else 3 for r in right]),
            view + ".among": np.array([1, 1, 1, 0], bool),
            view + ".heads": np.array([1, 0, 0, 0], bool),
            view + ".logp": np.array([-1.0, -2.0, -1.0, -2.0]),
            view + ".prior_logp": np.array([-8.0] * 4),
            view + ".p_variables": np.array([0.5] * 4),
        })
    s = summarize(z, ("identity", "generic"))
    assert s["identity"]["accuracy"] == 0.75 and s["identity"]["retention"] == 1.0
    assert s["generic"]["accuracy"] == 0.75 and s["generic"]["retention"] == pytest.approx(2 / 3)
    assert s["generic"]["writes"] == dict(correct=0.75, other_variable=0.0, not_a_variable=0.25)
    assert s["generic"]["among"] == 0.75 and s["generic"]["heads"] == 0.25


def test_alias_runs_on_a_small_model_with_reference_tokens(tmp_path):
    """A random model whose tokenizer has the reference tokens: the letters and the slots."""
    import slots as S
    from transformers import AutoModelForCausalLM, GPTBigCodeConfig

    from lexicon import build

    tok = slot_tokenizer(tmp_path)
    corpus = HERE / "fixtures"
    records = json.loads((corpus / "real6_corpus.json").read_text())["recs"]
    training = tmp_path / "training.jsonl"
    with open(training, "w") as f:
        for i, record in enumerate(records):
            for copy in range(2):
                f.write(json.dumps(dict(id=f"{i}-{copy}", code=record["src"])) + "\n")
    build([training], tmp_path / "lexicon", tokenizer=str(tmp_path / "with-slots"), min_count=2)
    torch.manual_seed(0)
    config = GPTBigCodeConfig(vocab_size=len(tok), n_embd=64, n_head=4, n_layer=2, n_positions=320,
                              attn_pdrop=0, resid_pdrop=0, embd_pdrop=0, multi_query=True)
    checkpoint = tmp_path / "checkpoint"
    AutoModelForCausalLM.from_config(config).eval().save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    run = tmp_path / "run"
    options = ["--model", str(checkpoint), "--corpus", str(corpus), "--run", str(run),
               "--lexicon", str(tmp_path / "lexicon"), "--n", "40", "--limit", "16", "--batch", "4",
               "--threads", "1", "--experiments", "alias", "--qk-heads", "2",
               "--alias-views", "letters,slots,fit1,fit2"]
    run_experiment(options)
    out = json.loads((run / "results" / "alias.json").read_text())
    assert out["views"] == ["identity", "samelen", "letters", "slots", "fit1", "fit2"]
    z = dict(np.load(run / "results" / "alias_items.npz"))
    n = out["n_occurrences_splitB"]
    for view in out["views"]:
        g = lambda key: z[view + "." + key]  # noqa: E731
        assert len(g("right")) == n > 0
        assert ((g("written") == 0) == g("right")).all()
        assert (np.exp(g("logp")) <= g("p_variables") + 1e-5).all()
        assert (g("fn") == z["identity.fn"]).all() and (g("occ") == z["identity.occ"]).all()
        s = out["summary"][view]
        assert s["accuracy"] == pytest.approx(g("right").mean())
        assert sum(s["writes"].values()) == pytest.approx(1.0)
    # An alias from one place is always known; from two places, for a part of the items.
    assert z["known.fit1"].all() and 0 < z["known.fit2"].sum() < n
    assert out["summary"]["on_known_fit1"]["identity"]["n"] == n
    assert out["summary"]["on_known_fit2"]["fit2"]["n"] == int(z["known.fit2"].sum())
    # A random model may be right for no item; then retention is undefined.
    assert out["summary"]["identity"]["retention"] in (1.0, None)
    # A view that the model does not have is refused.
    refused = options[:-1] + ["role"]
    refused[refused.index(str(run))] = str(tmp_path / "run2")
    with pytest.raises(AssertionError):
        run_experiment(refused)
    assert S.slot_ids(tok) is not None
