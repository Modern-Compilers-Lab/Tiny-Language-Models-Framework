"""Training corpora that differ only in the new names: why does high diversity help?

Every condition renames the same local variables of the same documents. In each function every
renameable local is chosen with probability 1/2 (at least one), by a random stream seeded with
the document, as in the paper's high-diversity corpus. Only the new names differ:

  plain      nothing is renamed (continued training on the original code);
  random     a fresh string, unique in the corpus (the paper's high diversity);
  exchange   the chosen locals exchange their names among themselves: natural names, familiar
             and expected in this function, carried by another variable;
  familiar   frequent variable names of the training data drawn at random: natural and
             familiar, unrelated to the role of the variable.

In the random condition a name says nothing; in the two others it is misleading. If high
diversity helps because the name cannot be relied on, the three conditions should strengthen
the choice from the structure alike; if it helps because random strings become familiar,
only the random condition should.

A local that a nested function binds again is never chosen, in any condition, so that an
exchanged or familiar name cannot be captured by an inner scope; a familiar name is never one
that the document already uses. With a single chosen local, the exchange condition pairs it
with another local of the function (both change), and leaves a function with a single local
unchanged; the manifest counts both cases.

Usage: python augment.py --input codeparrot.jsonl --output out.jsonl --mode exchange
           --rows 400000 [--lexicon <lexicon folder>] [--seed 2]
"""

import argparse
import ast
import builtins
import json
import keyword
import random
import re
import symtable
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env  # noqa: E402

MODES = ("plain", "random", "exchange", "familiar")
SKIP_NAMES = {"self", "cls", "_"}
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def document_stream(code, seed):
    """The random stream that chooses the renamed locals of one document (as slot_document)."""
    rng = random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass")) ^ (seed * 0x9E3779B1))
    return rng.random


def scope_rng(code, scope, seed, mode):
    """A second stream for the choices of one condition inside one function: the first stream,
    which chooses the variables, is consumed in the same way in every condition."""
    key = zlib.crc32(("%s|%d|%d" % (mode, scope, seed)).encode()) ^ zlib.crc32(
        code.encode("utf-8", "surrogatepass")
    )
    return random.Random(key)


INLINE_SCOPES = {"lambda", "listcomp", "setcomp", "dictcomp", "genexpr"}


def nested_bindings(table):
    """Names bound in any function or class nested in this function table.

    Lambdas and comprehensions are left out: the renaming treats their names as names of the
    enclosing function and renames them with the same map, which keeps them consistent."""
    out = set()
    for child in table.get_children():
        if child.get_name() in INLINE_SCOPES or child.get_name().startswith("<"):
            continue
        for symbol in child.get_symbols():
            try:
                if symbol.is_local() or symbol.is_parameter():
                    out.add(symbol.get_name())
            except Exception:  # noqa: BLE001
                out.add(symbol.get_name())
        out |= nested_bindings(child)
    return out


def derangement(names, rng):
    """Every name mapped to another one of the list (as conflict.exchange)."""
    names = list(names)
    for _ in range(64):
        shuffled = names[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(names, shuffled)):
            return dict(zip(names, shuffled))
    return dict(zip(names, names[1:] + names[:1]))


def frequent_pool(lexicon, size):
    """The most frequent variable names of the training data that can replace a local
    (the rule of circuits.frequent_names, on the lexicon's variables.json)."""
    counts = json.loads((Path(lexicon) / "variables.json").read_text())
    excluded = set(dir(builtins)) | set(keyword.kwlist) | SKIP_NAMES
    excluded |= set(getattr(sys, "stdlib_module_names", ()))
    names = [
        n
        for n in sorted(counts, key=lambda x: (-counts[x], x))
        if n not in excluded and not (n.startswith("__") and n.endswith("__"))
        and n.isascii() and n.isidentifier()
    ]
    if not names:
        raise ValueError("The lexicon has no usable variable names")
    return names[:size]


class Chooser:
    """New names for the chosen locals of one function, in one condition."""

    def __init__(self, mode, seed=2, pool=None, shard=0, shards=1):
        if mode not in MODES:
            raise ValueError("Unknown mode %r; choose from %s" % (mode, ", ".join(MODES)))
        if mode == "familiar" and not pool:
            raise ValueError("The familiar condition needs a pool of frequent names")
        self.mode, self.seed = mode, seed
        # A worker of a parallel run draws fresh names from its own shard of every length, so
        # names stay unique across the whole corpus.
        self.fresh = (
            env.lib_module("corpus").FreshNames(shard=shard, n_shards=shards, key=seed) if mode == "random" else None
        )
        self.by_length = {}
        for name in pool or ():
            self.by_length.setdefault(len(name), []).append(name)
        self.stats = Counter()

    def __call__(self, code, scope, keep, ordered, draws, taken):
        """{old: new} for one function; `draws` are the stream values the paper's corpus spends
        on the lengths of the fresh names (one per chosen local)."""
        if self.mode == "plain":
            return {}
        if self.mode == "random":
            return {n: self.fresh.next(u) for n, u in zip(keep, draws)}
        rng = scope_rng(code, scope, self.seed, self.mode)
        if self.mode == "exchange":
            group = list(keep)
            if len(group) == 1:
                others = [n for n in ordered if n not in group]
                if not others:
                    self.stats["exchange_single_local"] += 1
                    return {}
                group.append(rng.choice(others))
                self.stats["exchange_paired"] += 1
            return derangement(group, rng)
        # `taken` holds every word of the document and grows with the names given here, so that
        # two functions of a document (an inner one and its outer one) never get the same name.
        mapping = {}
        for old in keep:
            lengths = sorted(self.by_length, key=lambda n: (abs(n - len(old)), n))
            new = None
            for length in lengths:
                free = [n for n in self.by_length[length] if n not in taken]
                if free:
                    new = rng.choice(free)
                    break
            if new is None:
                self.stats["familiar_exhausted"] += 1
                continue
            mapping[old] = new
            taken.add(new)
        return mapping


def rename_document(code, choose, u_stream, mix_frac=0.5, exclude_nested=True):
    """-> (new_code, status, n_renamed, n_sites). The selection and the substitution of the
    library's rename_document_halfvar, with the new names given by `choose`.

    With choose = fresh names and exclude_nested=False the result is that of the library."""
    C = env.lib_module("corpus")
    code_bytes = code.encode("utf-8", "surrogatepass")
    kwnames = set()
    try:
        bad, spans, imported = C._scan(code_bytes, kw_out=kwnames)
    except Exception:  # noqa: BLE001
        return code, "parse_error", 0, 0
    if bad:
        return code, "parse_error", 0, 0
    try:
        tree = ast.parse(code)
        top = symtable.symtable(code, "<doc>", "exec")
        allowed = {
            n for n in C.extract_variables(code, "python") if C._acceptable(n, "python") and n not in imported
        }
    except Exception:  # noqa: BLE001
        return code, "parse_error", 0, 0
    if not allowed:
        return code, "no_names", 0, 0
    starts = C._byte_line_starts(code_bytes)
    try:
        scopes = C._ast_scopes(tree, starts)
    except Exception:  # noqa: BLE001
        return code, "parse_error", 0, 0
    tbl = C._symtable_index(top)
    order = {}
    for a, b, text in spans:
        i = C._innermost(scopes, a, b)
        order.setdefault(i, [])
        if text not in order[i]:
            order[i].append(text)
    taken = set(WORD.findall(code))
    chosen, n_names = {}, 0
    for i, sc in enumerate(scopes):
        if sc[2] != "function":
            continue
        tb = tbl.get(("function", sc[3], sc[4]))
        if tb is None:
            continue
        cand = C._scope_candidates(tb, allowed, kwnames)
        if exclude_nested:
            cand -= nested_bindings(tb)
        if not cand:
            continue
        ordered = [n for n in order.get(i, []) if n in cand]
        ordered += sorted(cand - set(ordered))
        keep = [n for n in ordered if u_stream() < mix_frac]
        keep = keep or ordered[:1]
        draws = [u_stream() for _ in keep]
        mapping = choose(code, i, keep, ordered, draws, taken)
        chosen[i] = mapping
        n_names += len(mapping)
    if not n_names:
        return code, "no_names", 0, 0
    vis, inherit = {-1: {}}, {-1: {}}
    for i, sc in enumerate(scopes):
        base = inherit.get(sc[5], {})
        tb = tbl.get((sc[2], sc[3], sc[4]))
        own = set()
        if tb is not None:
            for s in tb.get_symbols():
                try:
                    if s.is_local() or s.is_imported() or s.is_declared_global():
                        own.add(s.get_name())
                except Exception:  # noqa: BLE001
                    own.add(s.get_name())
        here = {k: v for k, v in base.items() if k not in own}
        here.update(chosen.get(i, {}))
        vis[i] = here
        inherit[i] = here if sc[2] == "function" else base
    out, pos, sites = [], 0, 0
    for a, b, text in spans:
        i = C._innermost(scopes, a, b)
        new = vis.get(i, {}).get(text)
        if new is None:
            continue
        out.append(code_bytes[pos:a])
        # utf-8, not ascii: an exchanged name is one of the document's own, and Python allows
        # names such as "año".
        out.append(new.encode("utf-8"))
        pos = b
        sites += 1
    if not sites:
        return code, "no_names", n_names, 0
    out.append(code_bytes[pos:])
    new_code = b"".join(out).decode("utf-8", "surrogatepass")
    return new_code, ("renamed" if new_code != code else "unchanged"), n_names, sites


def _block(job):
    """Rows start..stop (non-empty lines, counted from 0) of the source, written to `part`."""
    source, part, mode, seed, pool, start, stop, shard, shards = job
    choose = Chooser(mode, seed, pool, shard, shards)
    stats, index = Counter(), -1
    with open(source, encoding="utf-8") as f, open(part, "w", encoding="utf-8", newline="\n") as out:
        for line in f:
            if not line.strip():
                continue
            index += 1
            if index < start:
                continue
            if stop is not None and index >= stop:
                break
            row = json.loads(line)
            code = row.get("code")
            if not isinstance(code, str):
                raise ValueError("Every row needs a string 'code' field")
            new, status, names, sites = code, "plain", 0, 0
            if mode != "plain":
                new, status, names, sites = rename_document(code, choose, document_stream(code, seed))
            stats["rows"] += 1
            stats[status] += 1
            stats["changed"] += new != code
            stats["renamed_bindings"] += names
            stats["renamed_sites"] += sites
            out.write(json.dumps(dict(row, code=new), ensure_ascii=False) + "\n")
            if shard == 0 and stats["rows"] % 20000 == 0:
                print(json.dumps(dict(stats)), flush=True)
    # update, not +: a sum of Counters drops the counts that are zero.
    stats.update(choose.stats)
    return stats


def transform(source, destination, mode, rows=0, seed=2, lexicon=None, pool_size=3000, workers=1):
    """With several workers the rows are cut into contiguous blocks, one per worker; the output
    is the same as with one worker, except the random strings (each worker has its shard)."""
    from other_models.runtime import digest, write_json

    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("The output must differ from the input")
    if workers > 1 and not rows:
        raise ValueError("A parallel run needs --rows, to cut the rows into blocks")
    pool = frequent_pool(lexicon, pool_size) if mode == "familiar" else None
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    parts = [destination.with_suffix(".part%d" % k) for k in range(workers)]
    size = -(-rows // workers) if rows else None
    jobs = [
        (str(source), str(part), mode, seed, pool, k * size if size else 0,
         min((k + 1) * size, rows) if size else None, k, workers)
        for k, part in enumerate(parts)
    ]
    try:
        if workers > 1:
            import multiprocessing

            with multiprocessing.Pool(workers) as p:
                counts = p.map(_block, jobs)
        else:
            counts = [_block(jobs[0])]
        with open(tmp, "wb") as out:
            for part in parts:
                with open(part, "rb") as f:
                    while True:
                        chunk = f.read(1 << 24)
                        if not chunk:
                            break
                        out.write(chunk)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
        for part in parts:
            part.unlink(missing_ok=True)
    stats = Counter()
    for count in counts:
        stats.update(count)
    report = dict(
        stats,
        mode=mode,
        seed=seed,
        rows_requested=rows,
        workers=workers,
        pool_size=len(pool) if pool else 0,
        source_sha256=digest(source),
        output_sha256=digest(destination),
    )
    write_json(str(destination) + ".manifest.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--rows", type=int, default=0, help="first N rows only (0: all)")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--lexicon", help="lexicon folder (variables.json), for the familiar names")
    p.add_argument("--pool", type=int, default=3000, help="frequent names to draw from")
    p.add_argument("--workers", type=int, default=1, help="processes, each on a block of rows")
    a = p.parse_args()
    print(json.dumps(transform(a.input, a.output, a.mode, a.rows, a.seed, a.lexicon, a.pool, a.workers), indent=2))
