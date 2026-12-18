"""Tests of the analysis of local variables in several languages (languages.py): which names
are found in each language and which are left alone, that renaming is consistent and can be
undone, that the Python result agrees with the analysis by the standard library, and the two
training treatments (reference tokens with declared spellings, random names)."""

import random
import re

import pytest

pytest.importorskip("tree_sitter")
for _module in ("tree_sitter_python", "tree_sitter_javascript", "tree_sitter_java", "tree_sitter_go"):
    pytest.importorskip(_module)

from test_alias import LOCALS  # noqa: E402
from test_followup import SOURCE  # noqa: E402

PYTHON = '''def f(a, b=1, *args, c: int = 2, **kw):
    x, (y, z) = a, b
    for i, v in enumerate(x):
        with open(v) as fh, g() as (p, q):
            t = [w for w in fh if w.name]
    try:
        pass
    except E as err:
        n = lambda u: u + x.attr
    if (m := h(k=x)):
        global G
        G = m
    return obj.x
'''
JAVASCRIPT = '''function f(a, {b, c: d}, [e], ...rest) {
  const x = a.b, {y, z: w} = rest;
  let [p, q] = e;
  for (const k of x) { g(k); }
  for (var i = 0; i < 3; i++) {}
  try { h(); } catch (err) { console.log(err.x); }
  const fn = (u, v) => u + v;
  const s = t => t;
  return {x, key: y, [p]: q};
}
'''
JAVA = '''int f(int a, final List<String> b, String... rest) {
  int x = a, y;
  for (String s : b) { x += s.length(); }
  for (int i = 0; i < 3; i++) {}
  try (Reader r = open(a)) { r.read(); } catch (IOException | E err) { err.print(); }
  Function<Integer, Integer> fn = u -> u + this.x;
  BiFunction<Integer, Integer, Integer> g = (p, q) -> p + q;
  label: while (true) { break label; }
  return obj.field + A.CONST + foo(x) + y(rest);
}
'''
GO = '''func (r *T) f(a int, b, c string, rest ...int) (out int, err error) {
	x := a
	var y, z int = 1, 2
	for i, v := range rest { x += v + i }
	for j := 0; j < 3; j++ {}
	p := Point{w: 1, Y: y}
	fn := func(u int) int { return u + r.field }
	switch t := v.(type) { case int: _ = t }
	const k = 3
	w := c
	return pkg.Call(x, w), nil
}
'''
CASES = dict(
    python=(PYTHON, "a b args c kw x y z i v fh p q t w err n u m"),
    # b, y and x are shorthand properties: renaming them would rename the property.
    javascript=(JAVASCRIPT, "a d e rest w p q k i err fn u v s t"),
    java=(JAVA, "a b rest x y s i r err fn u g p q"),
    # w is also the key of a literal, which may be a field: left alone.
    go=(GO, "r a b c rest out err x y z i v j p fn u t k"),
)


def names_of(code, language):
    import languages as L

    found = L.local_occurrences(code, language)
    assert found is not None
    for start, end, name in found:
        assert code[start:end] == name
    assert found == sorted(found)
    return found


@pytest.mark.parametrize("language", sorted(CASES))
def test_the_local_variables_of_each_language(language):
    import languages as L

    code, expected = CASES[language]
    found = names_of(code, language)
    assert set(L.first_appearance(found)) == set(expected.split())


def test_places_that_are_not_variables_are_left_alone():
    def occurrences(language, name):
        code = CASES[language][0]
        return [code[max(0, a - 6) : b + 2] for a, b, n in names_of(code, language) if n == name]

    # Python: the attribute x and the keyword k are not the variables x and k.
    assert not any(".x" in s for s in occurrences("python", "x")) and len(occurrences("python", "x")) == 4
    assert occurrences("python", "G") == [], "a name declared global is not local"
    assert len(occurrences("python", "m")) == 2
    # JavaScript: the property b of a.b is not a variable (and b is left alone anyway).
    assert len(occurrences("javascript", "p")) == 2 and len(occurrences("javascript", "err")) == 2
    # Java: this.x, the method y(...) and the label are not the locals x, y and label.
    assert not any("this.x" in s for s in occurrences("java", "x")) and len(occurrences("java", "x")) == 3
    assert len(occurrences("java", "y")) == 1 and occurrences("java", "label") == []
    # Go: the field of r.field and the method f are not variables; r is found twice.
    assert len(occurrences("go", "r")) == 2 and len(occurrences("go", "x")) == 3


@pytest.mark.parametrize("language", sorted(CASES))
def test_renaming_is_consistent_and_can_be_undone(language):
    import languages as L

    code = CASES[language][0]
    found = names_of(code, language)
    order = L.first_appearance(found)
    mapping = L.unseen_mapping(order, L.words(code), random.Random(0))
    assert len(set(mapping.values())) == len(order) and not set(mapping.values()) & L.words(code)
    new, spans = L.rename(code, found, mapping)
    assert [new[a:b] for a, b, _ in spans] == [mapping[n] for _, _, n in found]
    # The renamed function has the same variables at the same places, under the new names.
    again = names_of(new, language)
    assert [(a, b) for a, b, _ in again] == [(a, b) for a, b, _ in spans]
    assert [n for _, _, n in again] == [mapping[n] for _, _, n in found]
    back, _ = L.rename(new, again, {v: k for k, v in mapping.items()})
    assert back == code
    # Other namings.
    letters = L.letter_mapping(order, L.words(code))
    assert len(set(letters.values())) == len(order) and not set(letters.values()) & L.words(code)
    prefixed = L.prefix_mapping(order, L.words(code), random.Random(1))
    assert all(re.fullmatch("[a-z]{2,3}_" + re.escape(n), prefixed[n]) for n in order)
    assert L.letter_mapping(["v%d" % i for i in range(800)], set()) is None


def test_python_agrees_with_the_analysis_by_the_standard_library():
    import languages as L
    import slots as S
    from transform import slot_document

    found = names_of(SOURCE, "python")
    order = L.first_appearance(found)
    assert set(order) == set(LOCALS)
    expected = slot_document(SOURCE, 1.0, seed=2)[0]
    # Before Python 3.12 a comprehension is a scope of its own, which the library leaves
    # alone; this module renames its variable too. On the others the two agree exactly.
    shared = [name for name in order if not re.search(r"\b%s\b" % name, expected)]
    assert set(order) - set(shared) <= {"word"}
    new, _ = L.rename(SOURCE, found, S.slot_mapping(shared))
    assert new == expected


def test_code_that_does_not_parse_and_code_with_other_alphabets():
    import languages as L

    assert L.local_occurrences("def f(:\n  x = = 1\n", "python") is None
    assert L.local_occurrences("function ( {", "javascript") is None
    code = 'def f(données):\n    é = "ça où"\n    total = données + é\n    return total\n'
    found = names_of(code, "python")
    assert [n for _, _, n in found] == ["données", "é", "total", "données", "é", "total"]
    with pytest.raises(ValueError):
        L.local_occurrences("x", "cobol")


@pytest.mark.parametrize("language", sorted(CASES))
def test_reference_tokens_with_declared_spellings(language):
    import languages as L
    import slots as S

    code = CASES[language][0]
    found = names_of(code, language)
    order = L.first_appearance(found)
    new, n = L.handle_code(code, language, 1.0, seed=2, noise=0.0)
    assert n == len(order)
    # Each variable is declared once, in order of first appearance, with its own name.
    declared = re.findall(r"VREF(\d+)" + S.OPEN + "(.*?)" + S.CLOSE, new)
    assert declared == [(str(i), name) for i, name in enumerate(order)]
    uses = re.findall(r"VREF\d+", new)
    assert len(uses) == len(found)
    for i, name in enumerate(order):
        first = new.index("VREF%d" % i + S.OPEN)
        assert not re.search(r"VREF%d\b" % i, new[:first])
    # Putting the names back gives the source: from the declarations alone.
    assert S.restore(new, {}) == code
    # Deterministic; one half replaces some variables and keeps the others.
    assert L.handle_code(code, language, 1.0, seed=2, noise=0.0)[0] == new
    half, m = L.handle_code(code, language, 0.5, seed=2, noise=0.0)
    assert 0 < m < len(order) and S.restore(half, {}) == code
    # With noise, some declared spellings are random letters; the uses are the same.
    noisy, _ = L.handle_code(code, language, 1.0, seed=2, noise=0.5)
    spelled = re.findall(S.OPEN + "(.*?)" + S.CLOSE, noisy)
    assert 0 < sum(a != b for a, b in zip(spelled, order)) < len(order)
    assert re.sub(S.OPEN + ".*?" + S.CLOSE, "", noisy) == re.sub(S.OPEN + ".*?" + S.CLOSE, "", new)
    # Code that already contains the marks is not touched.
    assert L.handle_code(code + "\n// VREF1", language, 1.0, seed=2) == (code + "\n// VREF1", 0)


@pytest.mark.parametrize("language", sorted(CASES))
def test_random_names_replace_the_same_variables(language):
    import languages as L

    code = CASES[language][0]
    found = names_of(code, language)
    new, n = L.random_code(code, language, 0.5, seed=2)
    half, m = L.handle_code(code, language, 0.5, seed=2, noise=0.0)
    assert n == m > 0
    again = names_of(new, language)
    assert len(again) == len(found)
    changed = {a for (_, _, a), (_, _, b) in zip(found, again) if a != b}
    kept = {a for (_, _, a), (_, _, b) in zip(found, again) if a == b}
    assert len(changed) == n and kept
    # The variables that became reference tokens are the ones that got random names.
    assert all(re.search(r"\b%s\b" % re.escape(name), half) for name in kept)


def test_restore_uses_the_table_and_the_declarations():
    import slots as S

    text = "VREF1 + VREF9" + S.OPEN + "tmp" + S.CLOSE + "; VREF9 - VREF12 * VREF4"
    assert S.restore(text, {"VREF1": "abc", "VREF12": "n"}) == "abc + tmp; tmp - n * VREF4"
