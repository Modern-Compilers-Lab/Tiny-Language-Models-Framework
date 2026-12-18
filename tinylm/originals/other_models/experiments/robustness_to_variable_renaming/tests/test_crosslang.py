"""Tests of the evaluation in several languages (crosslang.py) and of the data for the
adaptation (multidata.py): the views show the same items, the places of the names are found in
the tokens, the scores are right on logits made by hand, the wrapper gives back the line of
the source, and a small model of each kind runs from end to end."""

import json

import pytest
import torch

pytest.importorskip("tree_sitter")
for _module in ("tree_sitter_python", "tree_sitter_javascript", "tree_sitter_java", "tree_sitter_go"):
    pytest.importorskip(_module)

from test_adapt import small  # noqa: E402
from test_alias import slot_tokenizer  # noqa: E402
from test_languages import CASES  # noqa: E402
from test_pointer import toy_tokenizer  # noqa: E402


def test_views_show_the_same_occurrences():
    import crosslang as X
    import slots as S

    code = CASES["python"][0]
    texts = X.view_texts(code, "python", X.VIEWS, seed=6)
    assert list(texts) == list(X.VIEWS)
    spans = {view: [n for _, _, n in texts[view][1]] for view in texts}
    assert all(s == spans["original"] for s in spans.values())
    assert texts["original"][0] == code
    for view, (text, where, mapping) in texts.items():
        assert [text[a:b] for a, b, _ in where] == [mapping[n] for _, _, n in where]
    # The declared views differ from the bare reference tokens by the spellings alone, and
    # each declares the names of the view it is the twin of.
    bare = texts["slots"][0]
    for view, twin in X.DECLARED.items():
        text = texts[view][0]
        assert text.replace(S.OPEN, "\0").count("\0") == len(texts[view][2])
        import re

        assert re.sub(S.OPEN + ".*?" + S.CLOSE, "", text) == bare
        assert S.restore(text, {}) == texts[twin][0]
    # Exchanged names: the same names, none at its own place.
    swapped = texts["swapped"][2]
    assert sorted(swapped) == sorted(swapped.values()) and all(a != b for a, b in swapped.items())
    assert X.view_texts(code, "python", X.VIEWS, seed=6) == texts
    assert X.view_texts(code, "python", X.VIEWS, seed=7)["unseen"] != texts["unseen"]
    assert X.view_texts("def f():\n    return 1\n", "python", X.VIEWS, seed=6) is None
    assert X.view_texts("def f(a, b):\n    return a + b + VREF1\n", "python", X.VIEWS, seed=6) is None


def test_items_are_uses_with_a_choice():
    import crosslang as X

    spans = [(0, 1, "a"), (2, 3, "a"), (4, 5, "b"), (6, 7, "a"), (8, 9, "c"), (10, 11, "b"), (12, 13, "c")]
    assert X.items_of(spans) == [(3, ["a", "b"]), (5, ["a", "b", "c"]), (6, ["a", "b", "c"])]


def test_names_are_found_in_the_tokens(tmp_path):
    import crosslang as X

    tok = slot_tokenizer(tmp_path)
    pieces = X.Pieces(tok)
    texts = X.view_texts(CASES["java"][0], "java", X.VIEWS, seed=6)
    encoded, items, lost, merged = X.prepare(tok, pieces, texts, max_len=4096, bos=False)
    assert items and set(encoded) == set(X.VIEWS) and lost == 0 and merged == 0
    # The same items with and without the views that need the reference tokens.
    plain = {view: texts[view] for view in X.AS_IS}
    _, fewer_views, _, _ = X.prepare(toy_tokenizer(), X.Pieces(toy_tokenizer()), plain, max_len=4096, bos=False)
    assert [i["oi"] for i in fewer_views] == [i["oi"] for i in items]
    for item in items:
        assert set(item["views"]) == set(X.VIEWS)
        for view, place in item["views"].items():
            text, spans, mapping = texts[view]
            name = spans[item["oi"]][2]
            ids = encoded[view]
            written = tok.decode(ids[place["k"] : place["last"] + 1])
            assert written == place["lead"] + mapping[name]
            assert place["candidates"][place["gold"]] == ids[place["k"]]
            assert len(place["candidates"]) == item["n"] >= 2
            # A reference token is one token; with the toy tokenizer a name is its letters.
            if view in X.DECLARED or view == "slots":
                assert place["k"] == place["last"]
    # A text that does not fit in the context is refused.
    assert X.prepare(tok, pieces, texts, max_len=20, bos=False) == "too_long"
    # (The names of this function are single letters, so that declaring them makes it longer.)
    two = {view: texts[view] for view in ("original", "h_prefixed")}
    size = len(encoded["original"])
    assert len(encoded["h_prefixed"]) > size
    assert X.prepare(tok, pieces, two, max_len=size, bos=False, share=1.0) == "too_long_with_reference_tokens"
    assert X.prepare(tok, pieces, {"original": texts["original"]}, max_len=size, bos=False, share=1.0)[1]
    # The toy tokenizer has no reference tokens: the views that need them are not offered.
    assert X.available_views(toy_tokenizer()) == list(X.AS_IS)
    assert X.available_views(tok) == list(X.VIEWS)


TABBED = """func f(a int, b int) int {
	x := a
	y := b
	x = x + y
	y = x - a
	if x > y {
		x = y
	}
	return x
}
"""


def tab_tokenizer(alone=""):
    """A byte-level tokenizer that, as those of Qwen2.5-Coder and DeepSeek-Coder do, makes one
    token of a space or a tab and the letter after it, except the letters of `alone`, which a
    space does not join (as rare letters in a real vocabulary)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<eos>": 0, **{s: i + 1 for i, s in enumerate(alphabet)}}
    # A space and a tab, in the alphabet of byte-level tokenizers.
    space, tab = "Ġ", "ĉ"
    merges = []
    for before in (space, tab):
        for letter in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if before == space and letter in alone:
                continue
            vocab[before + letter] = len(vocab)
            merges.append((before, letter))
    t = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    pattern = r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    t.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<eos>", pad_token="<eos>")


def tab_slot_tokenizer(tmp_path):
    import slots as S

    tab_tokenizer().save_pretrained(tmp_path / "tab-plain")
    return S.tokenizer_with_slots(str(tmp_path / "tab-plain"), tmp_path / "tab-slots")


def test_names_after_a_merged_tab_are_left_out(tmp_path):
    import crosslang as X

    tok = tab_slot_tokenizer(tmp_path)
    pieces = X.Pieces(tok)
    decode = lambda text: [tok.decode([i]) for i in tok(text, add_special_tokens=False)["input_ids"]]  # noqa: E731
    # A tab is one token with the letter after it, and cannot be one with a reference token.
    assert decode("\tab") == ["\ta", "b"] and decode("\tVREF3") == ["\t", "VREF3"]
    assert decode("x = VREF3")[-1] == " VREF3"
    texts = X.view_texts(TABBED, "go", X.VIEWS, seed=6)
    encoded, kept, lost, merged = X.prepare(tok, pieces, texts, 4096, False)
    _, every, _, again = X.prepare(tok, pieces, texts, 4096, False, keep_merged=True)
    assert lost == 0 and merged == again > 0 and len(every) == len(kept) + merged
    assert [i["oi"] for i in every if not i["merged"]] == [i["oi"] for i in kept]
    for item in every:
        lead = item["views"]["original"]["lead"]
        leads = {item["views"][view]["lead"] for view in X.AS_IS}
        assert item["merged"] == (lead not in X.PLAIN_LEADS or len(leads) > 1)
        if item["merged"]:
            # Behind a reference token the name follows a tab alone: what the rule removes.
            assert lead == "\t"
            place = item["views"]["slots"]
            assert tok.decode([encoded["slots"][place["k"] - 1]]) == "\t"
    for item in kept:
        # In every view the first token of the name carries the same white space.
        assert len({place["lead"] for place in item["views"].values()}) == 1
    # The rule reads the texts with ordinary names only.
    plain = {view: texts[view] for view in X.AS_IS}
    _, kept_plain, _, merged_plain = X.prepare(tab_tokenizer(), X.Pieces(tab_tokenizer()), plain, 4096, False)
    assert [i["oi"] for i in kept_plain] == [i["oi"] for i in kept] and merged_plain == merged


def test_names_after_a_space_alone_in_one_naming_are_left_out():
    import crosslang as X

    tok = tab_tokenizer(alone="q")
    pieces = X.Pieces(tok)
    assert [tok.decode([i]) for i in tok(" qa b", add_special_tokens=False)["input_ids"]] == [" ", "q", "a", " b"]
    code = "func f(qa int, b int) int {\n\tx := qa + b\n\treturn x * b + qa\n}\n"
    texts = X.view_texts(code, "go", X.AS_IS, seed=6)
    _, every, _, merged = X.prepare(tok, pieces, texts, 4096, False, keep_merged=True)
    by_name = {}
    for item in every:
        name = texts["original"][1][item["oi"]][2]
        by_name.setdefault(name, []).append(item)
    # "qa" follows a space alone with its own name and not with the letters: left out.
    assert all(i["merged"] for i in by_name["qa"])
    assert {i["views"]["original"]["lead"] for i in by_name["qa"]} == {""}
    assert {i["views"]["letters"]["lead"] for i in by_name["qa"]} == {" "}
    # The other names start the same way in every naming, unless a random name starts with q.
    for item in by_name["b"]:
        leads = {item["views"][view]["lead"] for view in X.AS_IS}
        assert item["merged"] == (len(leads) > 1)
    assert merged == sum(i["merged"] for i in every) >= len(by_name["qa"])


def test_old_results_are_filtered_as_new_ones_are_measured(tmp_path, monkeypatch):
    """A run measured without the rule, filtered by crossfilter, gives exactly the functions,
    items, marks and lines of a run measured with it."""
    import crossfilter as F
    import crosslang as X

    tok = tab_slot_tokenizer(tmp_path)
    model = small_model("llama", len(tok))
    tok.save_pretrained(tmp_path / "model")
    model.save_pretrained(tmp_path / "model")
    data = tmp_path / "data"
    data.mkdir()
    # The second function has no use of a variable that does not follow a tab: the rule
    # removes all its items, and it still counts as one of the functions.
    only_tabs = "func g(a int, b int) {\n\ta++\n\tb++\n}\n"
    with open(data / "go.jsonl", "w", encoding="utf-8") as f:
        for code in (TABBED + "// 0\n", only_tabs, TABBED + "// 1\n", TABBED + "// 2\n"):
            f.write(json.dumps(dict(code=code, language="go")) + "\n")
    options = ["--model", str(tmp_path / "model"), "--data-dir", str(data), "--languages", "go", "--limit", "3",
               "--max-len", "2048", "--lines", "3", "--max-new", "3", "--min-chars", "10",
               "--dtype", "float32", "--device", "cpu"]
    new = X.evaluate(X.build_parser().parse_args(options + ["--out", str(tmp_path / "new")]))
    real = X.prepare

    def before_the_rule(*args, **kwargs):
        """prepare as it was: every item is measured."""
        out = real(*args, **kwargs)
        if isinstance(out, str):
            return out
        encoded, items, lost, _ = out
        for item in items:
            item["merged"] = False
        return encoded, items, lost, 0

    with monkeypatch.context() as m:
        m.setattr(X, "prepare", before_the_rule)
        old = X.evaluate(X.build_parser().parse_args(options + ["--out", str(tmp_path / "old")]))
    assert old["languages"]["go"]["n_items"] > new["languages"]["go"]["n_items"] > 0
    clean = F.refilter(tmp_path / "old", tmp_path / "model", data, tmp_path / "clean")
    a, b = clean["languages"]["go"], new["languages"]["go"]
    assert a["n_items"] == b["n_items"] and a["chance"] == pytest.approx(b["chance"])
    assert a["counts"]["items_after_a_merged_prefix"] == b["counts"]["items_after_a_merged_prefix"] > 0
    for view in new["views"]:
        for key in ("accuracy", "whole", "among", "retention", "line", "n_lines"):
            x, y = a["summary"][view][key], b["summary"][view][key]
            assert (x is None and y is None) or x == pytest.approx(y)
    # The same functions, items, marks and lines (a new run also scores ensembles of readings).
    items_new = json.loads((tmp_path / "new" / "crosslang_items.json").read_text())["go"]
    items_clean = json.loads((tmp_path / "clean" / "crosslang_items.json").read_text())["go"]
    assert set(items_new["views"]) - set(items_clean["views"]) <= set(X.ENSEMBLES)
    items_new["views"] = {v: m for v, m in items_new["views"].items() if v in items_clean["views"]}
    assert items_clean == items_new
    assert b["counts"]["functions"] == old["languages"]["go"]["counts"]["functions"] == 3
    assert 2 not in items_new["function"], "the second function keeps no item"
    assert a["counts"]["lines_after_a_merged_prefix"] == b["counts"]["lines_after_a_merged_prefix"]
    assert len(items_new["line_function"]) + b["counts"]["lines_after_a_merged_prefix"] == 3
    # A replay that does not find the measured items is refused.
    broken = tmp_path / "broken"
    broken.mkdir()
    report = json.loads((tmp_path / "old" / "crosslang.json").read_text())
    report["max_len"] = 64
    (broken / "crosslang.json").write_text(json.dumps(report))
    (broken / "crosslang_items.json").write_text((tmp_path / "old" / "crosslang_items.json").read_text())
    with pytest.raises(ValueError):
        F.refilter(broken, tmp_path / "model", data, tmp_path / "broken-out")


def test_scores_on_logits_made_by_hand():
    import crosslang as X

    ids = [5, 6, 7, 8, 9, 3]
    place = dict(k=2, last=3, lead="", candidates=[7, 4, None, 7], gold=0)
    for shift in (0, 1):
        logits = torch.zeros(len(ids) + shift, 12)
        for j, t in enumerate(ids):
            if j + shift >= 1:
                logits[j + shift - 1, t] = 5.0
        assert X.score(logits, ids, place, shift) == dict(right=True, whole=True, among=True)
        wrong = logits.clone()
        wrong[2 + shift, 1] = 9.0  # the second token of the name
        assert X.score(wrong, ids, place, shift) == dict(right=True, whole=False, among=True)
        other = logits.clone()
        other[1 + shift, 11] = 9.0  # something that is not a variable
        assert X.score(other, ids, place, shift) == dict(right=False, whole=False, among=True)
        other[1 + shift, 4] = 8.0  # and another variable above the right one
        assert X.score(other, ids, place, shift) == dict(right=False, whole=False, among=False)


def test_the_line_is_given_back_through_the_wrapper():
    import crosslang as X
    import slots as S

    assert X.rest_of_line("a = b + c\nd", 4) == "b + c" and X.rest_of_line("a = b ", 4) == "b"
    assert X.completed(" b + c\n    d", " ") == "b + c"
    assert X.completed("\nb", " ") == ""
    # The end-of-text token ends the line as a new line does, and is not part of it.
    tok = toy_tokenizer()
    ids = tok("b + c", add_special_tokens=False)["input_ids"]
    assert X.generated_text(tok, ids + [tok.eos_token_id] + ids) == "b + c" == X.generated_text(tok, ids)
    table = {"VREF0": "zq", "VREF1": "c"}
    generated = " VREF0 + VREF1 * VREF5" + S.OPEN + "tmp" + S.CLOSE + "\n"
    assert X.completed(generated, " ", table) == "zq + c * tmp"


def test_summary_counts():
    import crosslang as X

    rows = [
        dict(original=dict(right=True, whole=True, among=True), unseen=dict(right=False, whole=False, among=True)),
        dict(original=dict(right=True, whole=False, among=True), unseen=dict(right=True, whole=True, among=True)),
        dict(original=dict(right=False, whole=False, among=False), unseen=dict(right=True, whole=False, among=False)),
    ]
    s = X.summarize(rows, ["original", "unseen"])
    assert s["original"] == dict(n=3, accuracy=2 / 3, whole=1 / 3, among=2 / 3, retention=1.0)
    assert s["unseen"]["accuracy"] == 2 / 3 and s["unseen"]["retention"] == 0.5


def small_model(arch, vocab):
    """As test_adapt.small, with room for a whole function when positions are learnt."""
    if arch != "gpt_bigcode":
        return small(arch, vocab)
    from transformers import AutoModelForCausalLM, GPTBigCodeConfig

    torch.manual_seed(0)
    config = GPTBigCodeConfig(vocab_size=vocab, n_embd=64, n_head=4, n_layer=2, n_positions=2048,
                              attn_pdrop=0, resid_pdrop=0, embd_pdrop=0, multi_query=True)
    return AutoModelForCausalLM.from_config(config).eval()


def write_functions(folder, languages, copies=3):
    folder.mkdir(parents=True, exist_ok=True)
    for language in languages:
        with open(folder / (language + ".jsonl"), "w", encoding="utf-8") as f:
            for i in range(copies):
                # (A comment makes the copies different functions.)
                mark = "#" if language == "python" else "//"
                f.write(json.dumps(dict(code=CASES[language][0] + "%s %d\n" % (mark, i), language=language)) + "\n")
            f.write(json.dumps(dict(code="x", language=language)) + "\n")


@pytest.mark.parametrize("arch,with_tokens", [("gpt_bigcode", True), ("llama", True), ("qwen2", False)])
def test_a_small_model_runs_from_end_to_end(tmp_path, arch, with_tokens):
    import crosslang as X

    tok = slot_tokenizer(tmp_path) if with_tokens else toy_tokenizer()
    model = small_model(arch, len(tok))
    tok.save_pretrained(tmp_path / "model")
    model.save_pretrained(tmp_path / "model")
    languages = ["python", "javascript", "java", "go"]
    write_functions(tmp_path / "data", languages)
    args = X.build_parser().parse_args([
        "--model", str(tmp_path / "model"), "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "out"),
        "--limit", "2", "--max-len", "2048", "--lines", "2", "--max-new", "4", "--min-chars", "10",
        "--dtype", "float32", "--device", "cpu",
    ])
    report = X.evaluate(args)
    saved = json.loads((tmp_path / "out" / "crosslang.json").read_text())
    assert saved["views"] == (list(X.VIEWS) if with_tokens else list(X.AS_IS))
    assert set(saved["languages"]) == set(languages)
    for language in languages:
        block = saved["languages"][language]
        assert block["counts"]["functions"] == 2 and block["n_items"] > 10
        assert 0 < block["chance"] < 0.5 < block["mean_candidates"]
        for view in saved["views"]:
            s = block["summary"][view]
            assert s["n"] == block["n_items"] and 0 <= s["whole"] <= s["accuracy"] <= 1
            assert s["n_lines"] == 2 and 0 <= s["line"] <= 1
    assert report["languages"]["go"]["n_items"] == saved["languages"]["go"]["n_items"]
    kept = json.loads((tmp_path / "out" / "crosslang_items.json").read_text())
    for language in languages:
        block, per_item = saved["languages"][language], kept[language]
        assert len(per_item["function"]) == len(per_item["candidates"]) == block["n_items"]
        assert len(set(per_item["function"])) == 2
        assert block["counts"]["items_lost_to_reference_tokens"] == 0
        for view in saved["views"]:
            marks = per_item["views"][view]["right"]
            assert len(marks) == block["n_items"]
            assert marks.count("1") / len(marks) == pytest.approx(block["summary"][view]["accuracy"])
            written = per_item["lines"][view]
            assert len(written) == len(per_item["line_function"]) == 2
            assert written.count("1") / 2 == pytest.approx(block["summary"][view]["line"])
        assert set(per_item["line_function"]) <= set(per_item["function"])
    # A view that the model does not have is refused.
    if not with_tokens:
        args.views = "original,h_unseen"
        with pytest.raises(ValueError):
            X.evaluate(args)


def test_training_files_of_the_arms_hold_the_same_functions(tmp_path):
    import multidata as M
    import slots as S

    languages = ["python", "javascript", "java"]
    write_functions(tmp_path / "data", languages + ["go"], copies=5)
    reports, rows = {}, {}
    for arm in M.ARMS:
        out = tmp_path / (arm + ".jsonl")
        reports[arm] = M.build(tmp_path / "data", languages, arm, out, per_language=4, mix=0.5, seed=2)
        rows[arm] = [json.loads(line) for line in open(out, encoding="utf-8")]
        assert json.loads((tmp_path / (arm + ".jsonl.manifest.json")).read_text())["rows"] == 12
    assert [r["language"] for r in rows["plain"]] == [r["language"] for r in rows["handles"]]
    assert {r["language"] for r in rows["plain"]} == set(languages)
    assert reports["plain"]["changed"] == 0 and reports["handles"]["changed"] == 12 == reports["random"]["changed"]
    assert reports["handles"]["variables_replaced"] == reports["random"]["variables_replaced"] > 0
    for plain, handles, other in zip(rows["plain"], rows["handles"], rows["random"]):
        assert S.OPEN in handles["code"] and "VREF" not in other["code"]
        assert len(other["code"]) != len(plain["code"]) or other["code"] != plain["code"]
        # Without the noise of the spellings the names can be put back; with it, the rest of
        # the text is still the source.
        import languages as L

        clean, _ = L.handle_code(plain["code"], plain["language"], 0.5, seed=2, noise=0.0)
        assert S.restore(clean, {}) == plain["code"]
    # The mixed file takes its functions in turn from the two treatments.
    assert [r["code"] for r in rows["mixed"]] == [
        (rows["handles"], rows["random"])[i % 2][i]["code"] for i in range(12)
    ]
    # The matched file: every local variable with a random name, or every one behind a bare
    # reference token, in turn.
    import languages as L

    for i, (plain, matched) in enumerate(zip(rows["plain"], rows["matched"])):
        language, code = plain["language"], plain["code"]
        names = L.first_appearance(L.local_occurrences(code, language))
        found = L.local_occurrences(matched["code"], language)
        if i % 2 == 0:
            assert matched["code"] == L.random_code(code, language, 1.0, 2)[0] and "VREF" not in matched["code"]
            assert not set(names) & {n for _, _, n in found}
        else:
            assert matched["code"] == L.bare_code(code, language, 1.0, 2)[0]
            assert S.OPEN not in matched["code"] and [n for _, _, n in found] == [
                S.NAMES[names.index(n)] for _, _, n in L.local_occurrences(code, language)]
    assert reports["bare"]["variables_replaced"] == reports["handles"]["variables_replaced"]
    # The three-way file: random names, bare tokens, declared tokens for every local variable.
    for i, (plain, three) in enumerate(zip(rows["plain"], rows["matched3"])):
        language, code = plain["language"], plain["code"]
        treated = (L.random_code, L.bare_code, L.handle_code)[i % 3](code, language, 1.0, 2)[0]
        assert three["code"] == treated
        if i % 3 == 2:
            names = L.first_appearance(L.local_occurrences(code, language))
            assert three["code"].count(S.OPEN) == len(names) and "VREF%d" % (len(names) - 1) in three["code"]
    with pytest.raises(ValueError):
        M.treat("x", "python", "other", 0.5, 2)


def test_extra_renamings_change_nothing_else(tmp_path):
    import crosslang as X

    tok = slot_tokenizer(tmp_path)
    pieces = X.Pieces(tok)
    extras = ["unseen%d" % k for k in range(1, 8)]
    for language in ("python", "java"):
        code = CASES[language][0]
        texts = X.view_texts(code, language, X.VIEWS, seed=6)
        more = X.view_texts(code, language, list(X.VIEWS) + extras, seed=6)
        assert {v: more[v] for v in X.VIEWS} == texts
        # Seven more random spellings, different from each other and from the first.
        spellings = [tuple(more[v][2].values()) for v in ["unseen"] + extras]
        assert len(set(spellings)) == 8
        for view in extras:
            assert all(len(new) == max(3, len(old)) for old, new in more[view][2].items())
        _, items, lost, merged = X.prepare(tok, pieces, texts, 4096, False)
        _, again, lost2, merged2 = X.prepare(tok, pieces, more, 4096, False)
        assert (lost, merged) == (lost2, merged2)
        assert [i["oi"] for i in again] == [i["oi"] for i in items]
        for old, new in zip(items, again):
            assert all(new["views"][v] == old["views"][v] for v in X.VIEWS)
            for view in extras:
                place = new["views"][view]
                assert place is None or place["lead"] == new["views"]["original"]["lead"]
    assert X.extra_index("unseen3") == 3 and X.extra_index("unseen") is None and X.extra_index("h_unseen") is None


def test_votes_on_logits_made_by_hand():
    import crosslang as X

    # One reading alone decides as the reading does, when no two names share a first token.
    logits = torch.tensor([[0.0, 2.0, 1.0, 0.5, 3.0, 0.0]])
    place = dict(k=1, last=1, candidates=[1, 2, 3], gold=0)
    ids = [5, 1]
    vote = X.Votes()
    vote.add(logits[0], place["candidates"])
    assert vote.marks(0) == dict(right=False, whole=False, among=True)  # token 4 is above
    assert X.score(logits, ids, place, 0)["right"] is False
    logits[0, 4] = -1.0
    vote = X.Votes()
    vote.add(logits[0], place["candidates"])
    assert vote.marks(0)["right"] and X.score(logits, ids, place, 0)["right"]
    # Two readings: the variables are matched by identity, not by token.
    first = torch.log(torch.tensor([0.05, 0.40, 0.30, 0.05, 0.20, 0.0001]))  # variables 0, 1, 2 at tokens 1, 2, 3
    second = torch.log(torch.tensor([0.05, 0.05, 0.10, 0.50, 0.30, 0.0001]))  # variables 0, 1, 2 at tokens 3, 2, 1
    vote = X.Votes()
    vote.add(first, [1, 2, 3])
    vote.add(second, [3, 2, 1])
    # Variable 0: (0.40 + 0.50) / 2; variable 1: (0.30 + 0.10) / 2; token 4: (0.20 + 0.30) / 2.
    torch.testing.assert_close(vote.variables / 2, torch.tensor([0.45, 0.20, 0.05]), atol=1e-4, rtol=0)
    assert vote.marks(0) == dict(right=True, whole=True, among=True)
    assert vote.marks(1)["right"] is False
    # Two variables whose names start with the same token share its probability.
    vote = X.Votes()
    vote.add(torch.log(torch.tensor([0.1, 0.6, 0.1, 0.1, 0.1, 0.0001])), [1, 1, 2])
    torch.testing.assert_close(vote.variables, torch.tensor([0.3, 0.3, 0.1]), atol=1e-4, rtol=0)


def test_ensembles_from_end_to_end(tmp_path):
    import crosslang as X

    tok = slot_tokenizer(tmp_path)
    model = small_model("llama", len(tok))
    tok.save_pretrained(tmp_path / "model")
    model.save_pretrained(tmp_path / "model")
    write_functions(tmp_path / "data", ["python", "java"])
    options = ["--model", str(tmp_path / "model"), "--data-dir", str(tmp_path / "data"), "--languages", "python,java",
               "--limit", "2", "--max-len", "2048", "--lines", "1", "--max-new", "3", "--min-chars", "10",
               "--dtype", "float32", "--device", "cpu"]
    plain = X.evaluate(X.build_parser().parse_args(options + ["--out", str(tmp_path / "plain")]))
    more = X.evaluate(X.build_parser().parse_args(options + ["--out", str(tmp_path / "more"), "--renamings", "7"]))
    assert plain["ensembles"] == {name: list(m) for name, m in X.ENSEMBLES.items()
                                  if all(v in X.VIEWS for v in m)} or set(plain["ensembles"]) <= set(X.ENSEMBLES)
    assert set(more["ensembles"]) == set(X.ENSEMBLES)
    a = json.loads((tmp_path / "plain" / "crosslang_items.json").read_text())
    b = json.loads((tmp_path / "more" / "crosslang_items.json").read_text())
    for language in ("python", "java"):
        # The same items, and the same marks for every reading that both runs measured.
        assert a[language]["function"] == b[language]["function"]
        for view in X.VIEWS:
            assert a[language]["views"][view] == b[language]["views"][view]
        assert a[language]["lines"] == b[language]["lines"]
        n = len(b[language]["function"])
        for name in X.ENSEMBLES:
            marks = b[language]["views"][name]["right"]
            assert len(marks) == n and set(marks) <= {"0", "1"}
            s = more["languages"][language]["summary"][name]
            assert s["n"] == n and s["accuracy"] == pytest.approx(marks.count("1") / n)
        for view in ("unseen%d" % k for k in range(1, 8)):
            marks = b[language]["views"][view]["right"]
            assert len(marks) == n and more["languages"][language]["summary"][view]["n"] == n - marks.count("-")
