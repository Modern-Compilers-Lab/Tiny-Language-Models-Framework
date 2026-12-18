"""Roles of local variables, read from how each name is first bound in its function.

Builds roles.json from training files (names per role) for the role-matched renaming.
"""

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("param", "for", "comp", "with", "except", "assign", "aug", "walrus")
# A role is kept in roles.json when this many functions bind a name in it.
MIN_ROLE_FUNCTIONS = 50
NAMES_PER_ROLE = 100
SKIP = {"self", "cls", "_"}


def _callee(call):
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return "call"


def value_detail(node):
    """A short description of an expression: what a variable is bound to."""
    if node is None:
        return "none"
    if isinstance(node, ast.Call):
        return "call:" + _callee(node)
    if isinstance(node, ast.Constant):
        return "const:" + type(node.value).__name__
    if isinstance(node, ast.JoinedStr):
        return "const:str"
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Attribute):
        return "attr:" + node.attr
    if isinstance(node, ast.Subscript):
        return "subscript"
    if isinstance(node, ast.BinOp):
        return "binop"
    if isinstance(node, ast.Name):
        return "name"
    if isinstance(node, (ast.Compare, ast.BoolOp)) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    ):
        return "bool"
    return "expr"


def _annotation(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _annotation(node.value)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.split("[")[0].split(".")[-1]
    return "ann"


def _targets(target, role, out):
    """Name nodes bound by an assignment-like target, with their position in a tuple."""
    if isinstance(target, ast.Name):
        out.append((target, role))
    elif isinstance(target, (ast.Tuple, ast.List)):
        for i, elt in enumerate(target.elts):
            _targets(elt, "%s#%d" % (role, i), out)
    elif isinstance(target, ast.Starred):
        _targets(target.value, role + "*", out)


def _param_roles(args, out):
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(args.kwonlyargs, args.kw_defaults))
    for arg, default in pairs:
        if default is not None:
            role = "param=" + value_detail(default)
        elif arg.annotation is not None:
            role = "param:" + _annotation(arg.annotation)
        else:
            role = "param"
        out.append((arg, role))
    if args.vararg:
        out.append((args.vararg, "param:*"))
    if args.kwarg:
        out.append((args.kwarg, "param:**"))


class _Bindings(ast.NodeVisitor):
    """Binding sites of one function scope; nested functions and classes are skipped."""

    def __init__(self):
        self.sites = []  # (node, name, role)

    def add(self, pairs):
        for node, role in pairs:
            name = node.arg if isinstance(node, ast.arg) else node.id
            self.sites.append((node, name, role))

    def visit_FunctionDef(self, node):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_For(self, node):
        out = []
        _targets(node.target, "for:" + value_detail(node.iter), out)
        self.add(out)
        self.generic_visit(node)

    visit_AsyncFor = visit_For

    def visit_comprehension(self, node):
        out = []
        _targets(node.target, "comp:" + value_detail(node.iter), out)
        self.add(out)
        self.generic_visit(node)

    def visit_With(self, node):
        for item in node.items:
            if item.optional_vars is not None:
                out = []
                _targets(item.optional_vars, "with:" + value_detail(item.context_expr), out)
                self.add(out)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def visit_ExceptHandler(self, node):
        if node.name:
            self.sites.append((node, node.name, "except"))
        self.generic_visit(node)

    def visit_Assign(self, node):
        out = []
        for target in node.targets:
            _targets(target, "assign:" + value_detail(node.value), out)
        self.add(out)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        out = []
        detail = value_detail(node.value) if node.value is not None else "ann"
        _targets(node.target, "assign:" + detail, out)
        self.add(out)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        out = []
        _targets(node.target, "aug", out)
        self.add(out)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        self.add([(node.target, "walrus")])
        self.generic_visit(node)


def function_roles(function):
    """{name: role} of a FunctionDef node, from the first binding of each name in source order."""
    sites = []
    _param_roles(function.args, sites)
    visitor = _Bindings()
    for statement in function.body:
        visitor.visit(statement)
    sites = [(node, role) for node, role in sites] + [
        (node, role) for node, _, role in visitor.sites
    ]
    roles = {}

    def where(node):
        return (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))

    for node, role in sorted(sites, key=lambda x: where(x[0])):
        name = node.arg if isinstance(node, ast.arg) else getattr(node, "id", None)
        if isinstance(node, ast.ExceptHandler):
            name = node.name
        if name and name not in roles:
            roles[name] = role
    return roles


def source_roles(src, names=None):
    """Roles of the locals of the first function in src; names restricts the result."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            roles = function_roles(node)
            if names is None:
                return roles
            return {n: roles.get(n, "other") for n in names}
    return {} if names is None else {n: "other" for n in names}


def kind(role):
    """The coarse role: param, for, comp, with, except, assign, aug, walrus or other."""
    for sep in ("=", ":", "#", "*"):
        role = role.split(sep)[0]
    return role if role in KINDS else "other"


def fallbacks(role):
    """Roles to try, from the most specific to the coarse kind."""
    out = [role]
    if kind(role) != role:
        out.append(kind(role))
    return out


def file_roles(code):
    """Counter of (role, name) over the functions of one file, once per function."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    counts = Counter()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for name, role in function_roles(node).items():
                if name not in SKIP and name.isidentifier():
                    counts[(role, name)] += 1
                    counts[(kind(role), name)] += 1 if kind(role) != role else 0
    return counts


def _rows(path, docs):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n >= docs:
                break
            yield json.loads(line)["code"]


def build(path, output, docs=200_000, workers=4):
    """roles.json: for each role, the names bound in it and in how many training functions."""
    import hashlib
    from multiprocessing import Pool

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    totals, failures, files = defaultdict(Counter), 0, 0
    with Pool(workers) as pool:
        for counts in pool.imap(file_roles, _rows(path, docs), chunksize=64):
            files += 1
            if counts is None:
                failures += 1
                continue
            for (role, name), c in counts.items():
                totals[role][name] += c
    kept = {}
    for role, names in totals.items():
        if sum(names.values()) >= MIN_ROLE_FUNCTIONS or role in KINDS:
            kept[role] = dict(
                (n, c) for n, c in names.most_common(NAMES_PER_ROLE) if c >= 2
            )
    (output / "roles.json").write_text(json.dumps(kept, sort_keys=True))
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    manifest = dict(
        input=str(path),
        input_sha256=h.hexdigest(),
        docs=docs,
        files_read=files,
        parse_failures=failures,
        roles_seen=len(totals),
        roles_kept=len(kept),
        min_role_functions=MIN_ROLE_FUNCTIONS,
        names_per_role=NAMES_PER_ROLE,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load(folder):
    path = Path(folder) / "roles.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; build it with roles.py first")
    return json.loads(path.read_text())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True, help="training JSONL (first file of the lexicon)")
    p.add_argument("--output", required=True)
    p.add_argument("--docs", type=int, default=200_000, help="first N documents, as the lexicon")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    print(json.dumps(build(a.input, a.output, a.docs, a.workers), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
