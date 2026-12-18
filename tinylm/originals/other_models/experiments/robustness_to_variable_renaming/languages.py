"""Local variables of a function in several programming languages, found with tree-sitter.

The rest of this folder analyses Python with the standard library. This module gives the same
service, more coarsely, for any language that has a tree-sitter grammar: which identifiers of
a function are occurrences of its local variables (parameters and variables declared in the
body), so that they can be renamed consistently. A language is described by four small tables
(BINDERS, CONTAINERS, NOT_USES, POISON below); nothing else depends on the language.

The analysis is by name within one function: every occurrence of a declared name that stands
where a variable can stand is an occurrence of that variable. Names that are also used in a
way that cannot be renamed safely (a JavaScript shorthand property, a Go literal key, a Python
global) are left alone.
"""

import random
import re

LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORD = re.compile(r"[A-Za-z_$][A-Za-z_0-9$]*")

# For each language:
#   module      the tree-sitter grammar;
#   wrap        text put around a function when it does not parse alone (a Java method needs
#               a class, a Go function a package);
#   containers  nodes that only group the names of a declaration, with the field the name
#               must have inside them (None: any);
#   binders     (node, field) pairs: an identifier that reaches this place through containers
#               is declared there. A field of None is a child without a field name;
#   not_uses    (node, field) pairs where an identifier is not a variable;
#   poison      (node, field) pairs, or node types anywhere above the identifier, that make a
#               name unsafe to rename;
#   skip        names that are never treated as variables.
SPEC = dict(
    python=dict(
        module="tree_sitter_python",
        wrap=(),
        containers={
            "pattern_list": None, "tuple_pattern": None, "list_pattern": None, "tuple": None,
            "list": None, "list_splat_pattern": None, "dictionary_splat_pattern": None,
            "as_pattern_target": None,
        },
        binders={
            ("parameters", None), ("lambda_parameters", None), ("default_parameter", "name"),
            ("typed_default_parameter", "name"), ("typed_parameter", None), ("assignment", "left"),
            ("augmented_assignment", "left"), ("for_statement", "left"), ("for_in_clause", "left"),
            ("as_pattern", "alias"), ("named_expression", "name"),
        },
        not_uses={
            ("attribute", "attribute"), ("keyword_argument", "name"), ("function_definition", "name"),
            ("class_definition", "name"), ("type", None),
        },
        poison=set(),
        poison_above={"global_statement", "nonlocal_statement", "import_statement", "import_from_statement"},
        skip={"self", "cls", "_"},
    ),
    javascript=dict(
        module="tree_sitter_javascript",
        wrap=(),
        containers={
            "object_pattern": None, "array_pattern": None, "rest_pattern": None,
            "assignment_pattern": "left", "pair_pattern": "value", "object_assignment_pattern": "left",
        },
        binders={
            ("formal_parameters", None), ("variable_declarator", "name"), ("arrow_function", "parameter"),
            ("catch_clause", "parameter"), ("for_in_statement", "left"),
        },
        not_uses={
            ("function_declaration", "name"), ("function_expression", "name"), ("function", "name"),
            ("generator_function_declaration", "name"), ("class_declaration", "name"), ("class", "name"),
        },
        poison=set(),
        poison_types={"shorthand_property_identifier", "shorthand_property_identifier_pattern"},
        poison_above={"import_statement", "export_statement"},
        skip={"_", "arguments", "undefined"},
    ),
    java=dict(
        module="tree_sitter_java",
        wrap=(("class C {\n", "\n}"),),
        containers={"variable_declarator": "name", "inferred_parameters": None},
        binders={
            ("local_variable_declaration", "declarator"), ("spread_parameter", None),
            ("formal_parameter", "name"), ("enhanced_for_statement", "name"), ("resource", "name"),
            ("catch_formal_parameter", "name"), ("lambda_expression", "parameters"),
            ("instanceof_expression", "name"), ("type_pattern", None),
        },
        not_uses={
            ("method_invocation", "name"), ("field_access", "field"), ("method_declaration", "name"),
            ("constructor_declaration", "name"), ("class_declaration", "name"),
            ("interface_declaration", "name"), ("enum_declaration", "name"), ("enum_constant", "name"),
            ("labeled_statement", None), ("break_statement", None), ("continue_statement", None),
            ("marker_annotation", "name"), ("annotation", "name"), ("element_value_pair", "key"),
            ("scoped_identifier", "name"), ("scoped_identifier", "scope"), ("switch_label", None),
        },
        poison={("method_reference", None)},
        poison_above=set(),
        skip={"_"},
    ),
    go=dict(
        module="tree_sitter_go",
        wrap=(("package p\n", ""),),
        containers={"expression_list": None},
        binders={
            ("parameter_declaration", "name"), ("variadic_parameter_declaration", "name"),
            ("short_var_declaration", "left"), ("var_spec", "name"), ("const_spec", "name"),
            ("range_clause", "left"), ("type_switch_statement", "alias"), ("receive_statement", "left"),
        },
        not_uses={("function_declaration", "name")},
        poison=set(),
        poison_above=set(),
        skip={"_"},
    ),
)
LANGUAGES = tuple(SPEC)
_PARSERS = {}


def parser_of(language):
    if language not in SPEC:
        raise ValueError("Unknown language %r; choose from %s" % (language, ", ".join(LANGUAGES)))
    if language not in _PARSERS:
        import importlib

        from tree_sitter import Language, Parser

        module = importlib.import_module(SPEC[language]["module"])
        _PARSERS[language] = Parser(Language(module.language()))
    return _PARSERS[language]


def _identifiers(root):
    """Every identifier-like leaf with the (type, field) of its ancestors, nearest first."""
    stack = [(root, [])]
    while stack:
        node, chain = stack.pop()
        if node.child_count == 0:
            if node.is_named:
                yield node, chain
            continue
        children = node.children
        for i in range(len(children) - 1, -1, -1):
            stack.append((children[i], [(node.type, node.field_name_for_child(i))] + chain))


def _declared(chain, spec):
    i = 0
    containers = spec["containers"]
    while i < len(chain) and chain[i][0] in containers and containers[chain[i][0]] in (None, chain[i][1]):
        i += 1
    return i < len(chain) and chain[i] in spec["binders"]


def _go_literal_key(chain):
    return len(chain) > 1 and chain[0][0] == "literal_element" and chain[1] == ("keyed_element", "key")


def _parse(code, language):
    """(tree, bytes, number of bytes put before the code), or None when it does not parse."""
    parser = parser_of(language)
    try:
        raw = code.encode("utf-8")
    except UnicodeEncodeError:
        return None
    for before, after in ((("", ""),) + tuple(SPEC[language]["wrap"])):
        data = before.encode() + raw + after.encode()
        tree = parser.parse(data)
        if not tree.root_node.has_error:
            return tree, data, len(before.encode())
    return None


def local_occurrences(code, language):
    """Occurrences of the local variables of `code`, as (start, end, name) in characters and
    in order; None when the code does not parse."""
    parsed = _parse(code, language)
    if parsed is None:
        return None
    tree, data, shift = parsed
    spec = SPEC[language]
    declared, unsafe, found = set(), set(), []
    for node, chain in _identifiers(tree.root_node):
        name = data[node.start_byte : node.end_byte].decode("utf-8")
        if node.type in spec.get("poison_types", ()):
            unsafe.add(name)
            continue
        if node.type != "identifier" or not chain:
            continue
        if (
            chain[0] in spec["poison"]
            or any(kind in spec["poison_above"] for kind, _ in chain)
            or (language == "go" and _go_literal_key(chain))
        ):
            unsafe.add(name)
            continue
        if chain[0] in spec["not_uses"]:
            continue
        if _declared(chain, spec):
            declared.add(name)
        found.append((node.start_byte - shift, node.end_byte - shift, name))
    names = declared - unsafe - spec["skip"]
    found = sorted(o for o in found if o[2] in names)
    if code.isascii():
        return found
    at, position = {}, 0
    for i, ch in enumerate(code):
        at[position] = i
        position += len(ch.encode("utf-8"))
    at[position] = len(code)
    return [(at[a], at[b], name) for a, b, name in found]


def words(code):
    """Every identifier-like word of the code: the names a new name must not collide with."""
    return set(WORD.findall(code))


def first_appearance(occurrences):
    return list(dict.fromkeys(name for _, _, name in occurrences))


def rename(code, occurrences, mapping, spelled=None):
    """The code with every occurrence renamed, and the new occurrences as (start, end,
    original name). Names missing from the mapping are kept. When `spelled` is given, the
    first occurrence of each of its names is followed by the declared spelling (slots.py);
    the occurrence itself is still the new name alone."""
    import slots as S

    out, spans, last, position, seen = [], [], 0, 0, set()
    for start, end, name in occurrences:
        new = mapping.get(name, name)
        out.append(code[last:start])
        position += start - last
        out.append(new)
        spans.append((position, position + len(new), name))
        position += len(new)
        if spelled and name in spelled and name not in seen:
            extra = S.OPEN + spelled[name] + S.CLOSE
            out.append(extra)
            position += len(extra)
        seen.add(name)
        last = end
    out.append(code[last:])
    return "".join(out), spans


def unseen_mapping(order, taken, rng, least=3):
    """Random lowercase letters of the length of each name (at least `least`), different from
    every word of the function and from each other."""
    mapping, used = {}, set(taken)
    for name in order:
        size = max(least, len(name))
        while True:
            new = "".join(rng.choice(LETTERS) for _ in range(size))
            if new not in used:
                break
        used.add(new)
        mapping[name] = new
    return mapping


def letter_mapping(order, taken):
    """a, b, c, ... in order of first appearance, then aa, ab, ...; None when they run out."""
    free = [n for n in list(LETTERS) + [a + b for a in LETTERS for b in LETTERS] if n not in taken]
    if len(free) < len(order):
        return None
    return dict(zip(order, free))


def prefix_mapping(order, taken, rng):
    """Names that are new as strings but keep their meaning: two or three random letters and
    an underscore before the name (as a project puts its own prefix on its identifiers)."""
    mapping, used = {}, set(taken)
    for name in order:
        while True:
            new = "".join(rng.choice(LETTERS) for _ in range(rng.choice((2, 3)))) + "_" + name
            if new not in used:
                break
        used.add(new)
        mapping[name] = new
    return mapping


def _document_rng(code, seed):
    import zlib

    return random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass")) ^ (seed * 0x9E3779B1))


def _random_names(chosen, taken, rng):
    mapping, used = {}, set(taken)
    for name in chosen:
        while True:
            new = "".join(rng.choice(LETTERS) for _ in range(rng.randint(3, 10)))
            if new not in used:
                break
        used.add(new)
        mapping[name] = new
    return mapping


def handle_code(code, language, mix, seed, noise=0.25):
    """Training text of the reference tokens: a share `mix` of the local variables are
    replaced by reference tokens, numbered in order of first appearance, and each is declared
    with its spelling where it first appears. A share `noise` of the declared spellings are
    random letters, so that the model also learns to do without the meaning of a name.
    Returns (code, number replaced); the code is unchanged when it does not parse, has too
    many variables or already contains the marks."""
    import slots as S

    occurrences = local_occurrences(code, language) if S.clean(code) else None
    if not occurrences:
        return code, 0
    rng = _document_rng(code, seed)
    chosen = [name for name in first_appearance(occurrences) if rng.random() < mix]
    mapping = S.slot_mapping(chosen)
    if not chosen or mapping is None:
        return code, 0
    noisy = [name for name in chosen if rng.random() < noise]
    spelled = dict({name: name for name in chosen}, **_random_names(noisy, words(code), rng))
    return rename(code, occurrences, mapping, spelled)[0], len(chosen)


def bare_code(code, language, mix, seed):
    """Training text of bare reference tokens, as the wrapper writes them when names cannot be
    trusted: a share `mix` of the local variables replaced by reference tokens, numbered in
    order of first appearance, with no declared spelling. Returns (code, number replaced)."""
    import slots as S

    occurrences = local_occurrences(code, language) if S.clean(code) else None
    if not occurrences:
        return code, 0
    rng = _document_rng(code, seed)
    chosen = [name for name in first_appearance(occurrences) if rng.random() < mix]
    mapping = S.slot_mapping(chosen)
    if not chosen or mapping is None:
        return code, 0
    return rename(code, occurrences, mapping)[0], len(chosen)


def random_code(code, language, mix, seed):
    """The comparison: the same share of local variables given random names (the training
    with diverse names). Returns (code, number replaced)."""
    occurrences = local_occurrences(code, language)
    if not occurrences:
        return code, 0
    rng = _document_rng(code, seed)
    chosen = [name for name in first_appearance(occurrences) if rng.random() < mix]
    if not chosen:
        return code, 0
    return rename(code, occurrences, _random_names(chosen, words(code), rng))[0], len(chosen)
