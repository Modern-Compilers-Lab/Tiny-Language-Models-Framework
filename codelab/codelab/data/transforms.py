"""Transforms: functions that change the code of a record and keep its spans right.

    rec = python_record("x = 5\\ny = x + 1\\n")       # finds the variable spans
    rename(rec, names.coverage(0.1, seed=0)).code   # 'smymc = 5\\nsjwqd = smymc + 1\\n'
    change_literals(rec, 0).code                    # 'x = 6\\ny = x + 6\\n'

`rename` works on any record whose variables are marked by spans of kind "variable" (same `id`
for every occurrence of one variable, in `code` and in `target`). Where those spans come from:

    python_variable_spans(code)       plain Python, one variable per name (TinyPy, short snippets)
    word_spans(text, ids_by_name)     the same names inside a trace or any other text
    python_function_variables(code)   real Python files: one variable per (function, name), the
                                      scope rules of the ICLR renaming library

`rename_halfvar` reproduces the renaming of the ICLR StarCoder corpora
(lib/corpus.py rename_document_halfvar) and Zakaria's conditions (augment.rename_document).
"""
import ast
import keyword
import random
import re
import symtable
import warnings
import zlib

from .records import Dataset, Record, Span

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# ============================================================================ spans for Python
def _char_offsets(code):
    """Start of every line, in characters, and the line texts (for ast positions)."""
    lines = code.splitlines(keepends=True)
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line)
    return starts, lines


def _position(starts, lines, lineno, col_offset):
    """ast (line, UTF-8 byte column) -> character offset in the code."""
    line = lines[lineno - 1]
    return starts[lineno - 1] + len(line.encode("utf-8")[:col_offset].decode("utf-8"))


def _python_variable_names(tree):
    """Names bound as variables: assignment targets, loop/with/comprehension targets, function
    arguments. Builtins and keywords are never bound, so `print` or `len` are not variables
    (a builtin name that the code assigns is one). Left out: imported names, functions and
    classes, and arguments whose name is used as a keyword argument somewhere (f(x=1))."""
    bound, excluded, keyword_args = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                excluded.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            excluded.add(node.name)
        elif isinstance(node, ast.keyword) and node.arg:
            keyword_args.add(node.arg)
    params = {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    return bound - excluded - (params & keyword_args)


def python_variable_spans(code):
    """Spans of kind "variable" for every occurrence of every variable of plain Python code.

    One name is one variable for the whole code (no scopes): right for TinyPy and short
    snippets; use python_function_variables for real files. Ids follow first appearance.

        spans = python_variable_spans("x = 5\\ny = x + 1\\n")
        [(s.name, s.id, s.occurrence) for s in spans]   # [('x',0,0), ('y',1,0), ('x',0,1)]
    """
    tree = ast.parse(code)
    variables = _python_variable_names(tree)
    starts, lines = _char_offsets(code)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in variables:
            name = node.id
        elif isinstance(node, ast.arg) and node.arg in variables:
            name = node.arg
        else:
            continue
        start = _position(starts, lines, node.lineno, node.col_offset)
        if code[start:start + len(name)] == name:
            found.append((start, name))
    found.sort()
    ids, counts, spans = {}, {}, []
    for start, name in found:
        vid = ids.setdefault(name, len(ids))
        spans.append(Span("variable", start, start + len(name), name=name, id=vid,
                          occurrence=counts.get(vid, 0)))
        counts[vid] = counts.get(vid, 0) + 1
    return spans


def word_spans(text, ids_by_name, kind="variable"):
    """Spans for every whole-word occurrence of the given names in a text (e.g. a trace).

        word_spans("@x = 5$x?5", {"x": 0})   # two spans of variable 0
    """
    spans, counts = [], {}
    for match in WORD.finditer(text):
        vid = ids_by_name.get(match.group())
        if vid is not None:
            spans.append(Span(kind, match.start(), match.end(), name=match.group(), id=vid,
                              occurrence=counts.get(vid, 0)))
            counts[vid] = counts.get(vid, 0) + 1
    return spans


def python_record(code, target=None, meta=None):
    """A Record for plain Python code, with variable spans in the code and in the target.

        rec = python_record("x = 5\\n", target="@x = 5$x?5")
        len(rec.target_spans)    # 2
    """
    spans = python_variable_spans(code)
    ids_by_name = {s.name: s.id for s in spans}
    target_spans = word_spans(target, ids_by_name) if target is not None else []
    return Record(code, spans, target, target_spans, dict(meta or {"language": "python"}))


def python_literal_spans(code):
    """Spans of kind "literal" for the plain decimal integer literals of Python code.

        python_literal_spans("x = 5 + y")   # one span, text '5'
    """
    tree = ast.parse(code)
    starts, lines = _char_offsets(code)
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            start = _position(starts, lines, node.lineno, node.col_offset)
            end = _position(starts, lines, node.end_lineno, node.end_col_offset)
            if code[start:end].isdigit():
                spans.append(Span("literal", start, end, name=code[start:end],
                                  extra={"type": "int"}))
    return sorted(spans, key=lambda s: s.start)


# ============================================================================ rename
def _variable_names(record):
    """{variable id: current name} from the record's variable spans."""
    old_names = {}
    for s in record.spans_of("variable"):
        old_names.setdefault(s.id, s.name or s.text(record.code))
    for s in record.spans_of("variable", in_target=True):
        old_names.setdefault(s.id, s.name or s.text(record.target))
    return old_names


def _apply_names(record, new_names):
    """Replace every variable span whose id is in new_names (code and target)."""
    edits = [(s.start, s.end, new_names[s.id]) for s in record.spans_of("variable")
             if s.id in new_names]
    out = record.replace(edits)
    if record.target is not None:
        edits = [(s.start, s.end, new_names[s.id])
                 for s in record.spans_of("variable", in_target=True) if s.id in new_names]
        out = out.replace(edits, in_target=True)
    for s in out.spans + out.target_spans:
        if s.kind == "variable" and s.id in new_names:
            s.name = new_names[s.id]
    return out


def _check_names(record, old_names, new_names):
    """A renaming must keep variables apart: new names distinct, and none of them equal to a
    word of the code that stays (another identifier, a keyword)."""
    if len(set(new_names.values())) != len(new_names):
        raise ValueError(f"two variables got the same name: {new_names}")
    renamed_old = {old_names[v] for v in new_names}
    staying = set(WORD.findall(record.code)) - renamed_old
    for vid, name in new_names.items():
        if name in staying or keyword.iskeyword(name) or not name.isidentifier():
            raise ValueError(f"new name {name!r} for variable {vid} collides with the code")


def rename(record, policy, which=None):
    """Give variables new names chosen by a name policy; the same id gets the same new name.

    record: a Record with variable spans, a string of Python code (spans are found with
            python_record), or a Dataset (every record is renamed, see rename_all).
    which:  the variable ids to rename (default: all).
    The policy sees context["used"] = every word of the code and target plus the Python
    keywords, so a new name never collides with an identifier that is already there.

        rec = python_record("a = 1\\nb = a + 2\\n")
        rename(rec, names.exchange(seed=2)).code      # 'b = 1\\na = b + 2\\n'
        rename(rec, names.pool(5, seed=0), which=[0])
    """
    if isinstance(record, Dataset):
        return rename_all(record, policy, which)
    if isinstance(record, str):
        record = python_record(record)
    old_names = _variable_names(record)
    ids = sorted(old_names) if which is None else [v for v in sorted(old_names) if v in set(which)]
    if not ids:
        return record
    used = set(WORD.findall(record.code)) | set(WORD.findall(record.target or "")) \
        | set(keyword.kwlist)
    context = {"used": used, "old_names": old_names, "candidates": sorted(old_names),
               "code": record.code, "group": 0, "language": record.meta.get("language")}
    new_names = policy.choose_all(ids, context)
    new_names = {v: n for v, n in new_names.items() if n != old_names[v]}
    _check_names(record, old_names, new_names)
    return _apply_names(record, new_names)


def rename_all(dataset, policy, which=None):
    """rename every record of a dataset, in order (stateful policies continue across records).

        test_rv = rename_all(test, names.reserved(seed=564))
    """
    return dataset.map(lambda record: rename(record, policy, which))


# ============================================================================ change_literals
def change_literals(record, rng_or_seed=0):
    """Replace every integer literal by another integer with the same number of digits.

    Uses the record's "literal" spans, or finds the decimal integer literals of Python code.
    A record with a target (e.g. a trace) is refused: the target depends on the values.

        change_literals(python_record("x = 5\\ny = x + 12\\n"), 0).code   # 'x = 6\\ny = x + 70\\n'
    """
    if record.target is not None:
        raise ValueError("change_literals would make the target wrong; regenerate it instead")
    rng = rng_or_seed if isinstance(rng_or_seed, random.Random) else random.Random(rng_or_seed)
    spans = record.spans_of("literal") or python_literal_spans(record.code)
    edits = []
    for s in spans:
        old = s.text(record.code)
        if not old.isdigit():
            continue
        edits.append((s.start, s.end, _other_number(old, rng)))
    return record.replace(edits)


def _other_number(old, rng):
    """A different number with the same digit count (no leading zero beyond one digit)."""
    while True:
        if len(old) == 1:
            new = str(rng.randrange(10))
        else:
            new = str(rng.randrange(1, 10)) + "".join(str(rng.randrange(10))
                                                      for _ in range(len(old) - 1))
        if new != old:
            return new


# ============================================================================ real Python files
# Per-function renaming of the ICLR StarCoder corpora: a port of lib/corpus.py
# (_scan, _ast_scopes, _symtable_index, _scope_candidates, _innermost, rename_document_halfvar)
# and of perturb/extract.py (extract_variables for Python, _acceptable), plus Zakaria's
# nested_bindings (augment.py). tests/test_names_transforms.py checks it against the originals.

# perturb/extract.py PYTHON_KEYWORDS, verbatim: names never renamed.
_LIBRARY_KEYWORDS = {
    'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break',
    'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally',
    'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal',
    'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield',
    'self', 'cls', 'print', 'len', 'range', 'int', 'str', 'float', 'bool',
    'list', 'dict', 'set', 'tuple', 'type', 'isinstance', 'super', 'object',
    'enumerate', 'zip', 'map', 'filter', 'sorted', 'reversed', 'min', 'max',
    'sum', 'abs', 'round', 'all', 'any', 'open', 'Exception', 'ValueError',
    'TypeError', 'KeyError', 'IndexError',
}
_NO_SUB_PARENTS = ('import_statement', 'import_from_statement', 'aliased_import',
                   'dotted_name', 'decorator')
_IMPORT_PARENTS = ('import_statement', 'import_from_statement', 'aliased_import', 'dotted_name')
_INLINE_SCOPES = {"lambda", "listcomp", "setcomp", "dictcomp", "genexpr"}
_PARSER = None


def _parser():
    """The tree-sitter Python parser (imported only when real files are renamed)."""
    global _PARSER
    if _PARSER is None:
        import tree_sitter
        import tree_sitter_python
        _PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_python.language()))
    return _PARSER


def _acceptable(name):
    return (name and not name.startswith('__') and name not in _LIBRARY_KEYWORDS
            and re.fullmatch(r'[A-Za-z_]\w*', name) is not None)


def _field_is(parent, field, node):
    return parent.child_by_field_name(field) == node


def _scan(code_bytes):
    """One tree-sitter pass -> (has_error, identifier spans that may change, imported names,
    keyword-argument names, names extract_variables accepts). Spans are byte ranges."""
    root = _parser().parse(code_bytes).root_node
    if root.has_error:
        return True, None, None, None, None
    spans, imported, kwnames, variables = [], set(), set(), set()
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.type != 'identifier':
            continue
        parent = node.parent
        ptype = parent.type if parent else ''
        text = node.text.decode('utf8', 'replace')
        attribute = ptype == 'attribute' and _field_is(parent, 'attribute', node)
        kwarg = ptype == 'keyword_argument' and _field_is(parent, 'name', node)
        if ptype in _NO_SUB_PARENTS or attribute or kwarg:
            if ptype in _IMPORT_PARENTS:
                imported.add(text)
            elif kwarg:
                kwnames.add(text)
        else:
            spans.append((node.start_byte, node.end_byte, text))
        # extract_variables: also skips def/class names and the called name of f(x)
        definition = ptype in ('function_definition', 'class_definition') and \
            _field_is(parent, 'name', node)
        called = ptype == 'call' and _field_is(parent, 'function', node)
        if not (definition or attribute or called or kwarg or ptype in _NO_SUB_PARENTS):
            variables.add(text)
    spans.sort(key=lambda t: t[0])
    return False, spans, imported, kwnames, variables


def _byte_line_starts(code_bytes):
    starts, pos = [0], 0
    for line in code_bytes.split(b'\n')[:-1]:
        pos += len(line) + 1
        starts.append(pos)
    return starts


def _ast_scopes(tree, starts):
    """[(start_byte, end_byte, kind, name, lineno, parent index)] of every def and class,
    outermost first."""
    out = []

    def visit(node, parent):
        me = parent
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kind = 'class' if isinstance(node, ast.ClassDef) else 'function'
            out.append((starts[node.lineno - 1] + node.col_offset,
                        starts[node.end_lineno - 1] + node.end_col_offset,
                        kind, node.name, node.lineno, parent))
            me = len(out) - 1
        for child in ast.iter_child_nodes(node):
            visit(child, me)

    for child in ast.iter_child_nodes(tree):
        visit(child, -1)
    return out


def _symtable_index(top):
    """(kind, name, lineno) -> symbol table of that function/class (None if ambiguous)."""
    index = {}

    def walk(table):
        if table.get_type() in ('function', 'class'):
            key = (table.get_type(), table.get_name(), table.get_lineno())
            index[key] = None if key in index else table
        for child in table.get_children():
            walk(child)

    walk(top)
    return index


def _subtree_unsafe(table, acc):
    """Names below `table` whose renaming would reach outside the function: imported,
    declared global, or bound in a class body."""
    is_class = table.get_type() == 'class'
    for s in table.get_symbols():
        try:
            if s.is_imported() or s.is_declared_global() or (is_class and s.is_local()):
                acc.add(s.get_name())
        except Exception:                                   # noqa: BLE001
            acc.add(s.get_name())
    for child in table.get_children():
        _subtree_unsafe(child, acc)
    return acc


def _scope_candidates(table, allowed, kwnames):
    """The locals of one function that may be renamed."""
    unsafe = set()
    for child in table.get_children():
        _subtree_unsafe(child, unsafe)
    names = set()
    for s in table.get_symbols():
        n = s.get_name()
        if n not in allowed or n in unsafe:
            continue
        try:
            ok = (s.is_local() and not s.is_global() and not s.is_free()
                  and not s.is_imported() and not s.is_namespace()
                  and not s.is_declared_global()
                  and not (s.is_parameter() and n in kwnames))
        except Exception:                                   # noqa: BLE001
            ok = False
        if ok:
            names.add(n)
    return names


def _nested_bindings(table):
    """Names bound in a function or class nested in this function (Zakaria's rule)."""
    out = set()
    for child in table.get_children():
        if child.get_name() in _INLINE_SCOPES or child.get_name().startswith("<"):
            continue
        for s in child.get_symbols():
            try:
                if s.is_local() or s.is_parameter():
                    out.add(s.get_name())
            except Exception:                               # noqa: BLE001
                out.add(s.get_name())
        out |= _nested_bindings(child)
    return out


def _innermost(scopes, a, b):
    best, best_len = -1, None
    for i, sc in enumerate(scopes):
        if sc[0] <= a and b <= sc[1]:
            length = sc[1] - sc[0]
            if best_len is None or length < best_len:
                best, best_len = i, length
    return best


def _byte_to_char(code):
    """{byte offset: character offset} at every character boundary."""
    table, b = {}, 0
    for i, ch in enumerate(code):
        table[b] = i
        b += len(ch.encode("utf-8", "surrogatepass"))
    table[b] = len(code)
    return table


def python_function_variables(code, exclude_nested=False):
    """The renameable locals of every function of a Python file, as a Record.

    Returns (record, status). Each variable is one (function, name) pair; its spans cover every
    identifier that refers to it, nested scopes included. record.meta["groups"] lists, per
    function, [function index, variable ids in first-appearance order] -- the order in which
    rename_halfvar decides; meta["variable_names"][id] is each variable's name. status is "ok", "parse_error" or "no_names".

    exclude_nested: also leave out locals that a nested def/class binds again (Zakaria).

        rec, status = python_function_variables(open("f.py").read())
        rec.meta["groups"]       # [[0, [0, 1, 2]], [1, [3]], ...]
    """
    code_bytes = code.encode('utf-8', 'surrogatepass')
    try:
        bad, spans, imported, kwnames, variables = _scan(code_bytes)
    except Exception:                                       # noqa: BLE001
        return None, 'parse_error'
    if bad:
        return None, 'parse_error'
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
            top = symtable.symtable(code, '<doc>', 'exec')
    except Exception:                                       # noqa: BLE001
        return None, 'parse_error'
    allowed = {n for n in variables if _acceptable(n) and n not in imported}
    if not allowed:
        return None, 'no_names'
    try:
        scopes = _ast_scopes(tree, _byte_line_starts(code_bytes))
    except Exception:                                       # noqa: BLE001
        return None, 'parse_error'
    tables = _symtable_index(top)

    first_seen = {}                     # scope -> names in order of first appearance
    for a, b, text in spans:
        names = first_seen.setdefault(_innermost(scopes, a, b), [])
        if text not in names:
            names.append(text)

    # candidates of every function, in the order rename_halfvar draws for them
    groups, owned, variable_names, owner = [], {}, [], {}
    for i, sc in enumerate(scopes):
        if sc[2] != 'function':
            continue
        table = tables.get(('function', sc[3], sc[4]))
        if table is None:
            continue
        cand = _scope_candidates(table, allowed, kwnames)
        if exclude_nested:
            cand -= _nested_bindings(table)
        if not cand:
            continue
        ordered = [n for n in first_seen.get(i, []) if n in cand]
        ordered += sorted(cand - set(ordered))
        owned[i] = {}
        for name in ordered:
            owned[i][name] = len(variable_names)
            owner[len(variable_names)] = i
            variable_names.append(name)
        groups.append([i, [owned[i][n] for n in ordered]])
    if not groups:
        return None, 'no_names'

    # which variable each name refers to, in each scope (as the library's visibility pass)
    visible, inherit = {-1: {}}, {-1: {}}
    for i, sc in enumerate(scopes):
        base = inherit.get(sc[5], {})
        table = tables.get((sc[2], sc[3], sc[4]))
        own = set()
        if table is not None:
            for s in table.get_symbols():
                try:
                    if s.is_local() or s.is_imported() or s.is_declared_global():
                        own.add(s.get_name())
                except Exception:                           # noqa: BLE001
                    own.add(s.get_name())
        here = {k: v for k, v in base.items() if k not in own}
        here.update(owned.get(i, {}))
        visible[i] = here
        inherit[i] = here if sc[2] == 'function' else base

    to_char = _byte_to_char(code)
    out, counts = [], {}
    for a, b, text in spans:
        vid = visible.get(_innermost(scopes, a, b), {}).get(text)
        if vid is None:
            continue
        out.append(Span("variable", to_char[a], to_char[b], name=text, id=vid,
                        occurrence=counts.get(vid, 0), extra={"function": owner[vid]}))
        counts[vid] = counts.get(vid, 0) + 1
    meta = {"language": "python", "groups": groups, "variable_names": variable_names}
    return Record(code, out, meta=meta), 'ok'


def document_stream(code, seed):
    """Zakaria's per-document random stream (augment.document_stream): a function returning
    floats, seeded by the code and the seed.

        u = document_stream(code, 2);  u()   # a float in [0, 1)
    """
    return random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass"))
                         ^ (seed * 0x9E3779B1)).random


def rename_halfvar(code, policy, u_stream, mix_frac=0.5, exclude_nested=False):
    """Rename about half of the locals of every function of a Python file.

    Reproduces lib/corpus.py rename_document_halfvar(code, fresh, u_stream, mix_frac) with
    policy = names.fresh(...) and exclude_nested=False, and Zakaria's
    augment.rename_document(code, Chooser(mode), document_stream(code, seed)) with
    policy = names.condition(mode, seed) and exclude_nested=True.

    For each function in source order, each candidate local is kept when u_stream() < mix_frac
    (at least the first one), then one u_stream() value per kept local is passed to the policy
    (context["draws"]). A policy may rename more (exchange pairs a lone local) or fewer
    (familiar, when its pool is exhausted). No collision check is added beyond the policy's own,
    as in the originals.

    Returns a Record with meta["rename_status"] ('renamed', 'unchanged', 'no_names',
    'parse_error'), meta["renamed_variables"] and meta["renamed_sites"].

        out = rename_halfvar(code, names.fresh(key=2), random.Random(0).random)
        out.code, out.meta["rename_status"]
    """
    if isinstance(code, Record):
        code = code.code

    def result(record, status, n_names=0, n_sites=0):
        record = record if record is not None else Record(code, meta={"language": "python"})
        record.meta.update(rename_status=status, renamed_variables=n_names, renamed_sites=n_sites)
        return record

    record, status = python_function_variables(code, exclude_nested)
    if record is None:
        return result(None, status)
    variable_names = record.meta["variable_names"]
    taken = set(WORD.findall(code))
    new_names, n_names = {}, 0
    for function, ids in record.meta["groups"]:
        keep = [v for v in ids if u_stream() < mix_frac] or ids[:1]
        draws = [u_stream() for _ in keep]
        context = {"code": code, "group": function, "candidates": ids, "draws": draws,
                   "used": taken, "old_names": {v: variable_names[v] for v in ids}}
        mapping = policy.choose_all(keep, context)
        new_names.update(mapping)
        n_names += len(mapping)
    if not n_names:
        return result(record, 'no_names')
    sites = sum(1 for s in record.spans if s.id in new_names)
    if not sites:
        return result(record, 'no_names', n_names)
    out = _apply_names(record, new_names)
    return result(out, 'renamed' if out.code != code else 'unchanged', n_names, sites)

