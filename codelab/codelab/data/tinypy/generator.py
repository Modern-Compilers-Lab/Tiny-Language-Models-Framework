"""The native TinyPy generator: structure, execution and names kept apart.

    ds = generate("alpha", n=1000, seed=454647)                    # canonical names a, b, c...
    ds = generate("alpha", n=1000, seed=454647, names=policy)      # names from a name policy
    train, test = split_by_skeleton(ds, [0.9, 0.1])
    to_texts(train, "trace")                                       # training text

The three stages (DESIGN_codelab.md 4.1):
  1. structure  `grammar.sample_skeleton` draws a program whose variables are slots; the
                structural filters (`grammar.keep_structure`) apply.
  2. execution  `trace_skeleton` runs the program once (inside a function, traced with
                sys.settrace exactly like the original tracer) and gives the trace with slot
                placeholders. Programs that read an unassigned variable or leave the value range
                are dropped, then programs whose text is too long, then repeated skeletons.
                Everything up to here is name-independent, so the same programs exist at every
                name diversity.
  3. names      a name policy fills the slots (`fill_names`): a pure substitution in the code
                and the trace; the spans of every variable occurrence are recorded.

How the native generator differs from the historical ones (it is NOT byte-identical; use
legacy.generate_rq / legacy.generate_skeleton to reproduce published files):
* Random streams: one `random.Random(seed)` for the whole run, in one process; the originals use
  one global-random stream per worker and batch, so their output depends on the worker count.
* Names are not drawn during generation. In Ibrahim's generator every assignment draws a fresh
  name, so at low diversity two assignments can draw the same name and silently become a
  reassignment, and the number of distinct variables depends on the diversity. Here every
  assignment target is a new slot (alpha) or, with probability p_reassign, an existing one
  (alpha_dry, as in Aziz's generator); the structure never depends on the names.
* A name policy must give distinct names to distinct slots of a program (checked).
* Dedup is by skeleton (placeholder text, numbers included); Ibrahim dedups by the named trace
  text, Aziz by skeleton text, as here.
* Length filter: `max_length` is checked on the trace text with every slot replaced by a name of
  spec.max_name_length letters, the worst case for any policy, so the filter is
  name-independent. The historical "determinism filter" (two consecutive steps <= 512 tokens)
  can be passed as `keep=`.
* mixed_ops: the original requires both operators among executed *top-level* assignment lines
  (its regex does not allow a leading tab); here any executed assignment counts.
* The tracer runs with only `range` as a builtin; the trace format is the original's.
Statistics (program length, statement kinds, trace length) agree loosely with generate_rq:
see tests/test_tinypy.py::test_native_alpha_statistics_match_legacy.
"""
import random
import re
import sys

from ..records import Dataset, Record, Span
from .grammar import keep_structure, language, render, sample_skeleton, slot_name
from .text import STEP, step_spans

SLOT_RE = re.compile(r"__V(\d+)__")
RESERVED = frozenset("""False None True and as assert async await break class continue def del
    elif else except finally for from global if import in is lambda nonlocal not or pass raise
    return try while with yield range""".split())


# ------------------------------------------------------------------ stage 2: execution
class ProgramError(Exception):
    """The program failed: it read an unassigned variable or left the value range."""


def trace_program(code, value_range=(-999, 999)):
    """Run a TinyPy program and return its trace in the original format (record.target).

    The program runs inside a function `func` (line 1 is `def func():`); before every line, and
    at the return, a step is recorded: the code with '@' before the current line and '$' plus
    the local variables (`name?value`, joined by ';') after it. Raises ProgramError when the
    program fails or a variable leaves value_range. Only code produced by this package is run.

        trace_program("a = 1")    # '#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1'
    """
    lines = code.split("\n")
    source = "def func():\n" + "\n".join("\t" + line for line in lines)
    namespace = {}
    exec(compile(source, "<tinypy>", "exec"), {"__builtins__": {"range": range}}, namespace)
    function = namespace["func"]
    low, high = value_range
    steps = []

    def on_line(frame, event, arg):
        state = frame.f_locals
        for key, value in state.items():
            if isinstance(value, (int, float)) and not low <= value <= high:
                raise ProgramError(f"value out of range: {key} = {value}")
        fill = ";".join(f"{key}?{value}" for key, value in state.items())
        if event == "line":
            step = list(lines)
            step[frame.f_lineno - 2] = "@" + step[frame.f_lineno - 2] + "$" + fill
            steps.append(STEP + "\n".join(step))
        elif event == "return":
            steps.append(STEP + "\n".join(lines + ["@^$" + fill]))
        return on_line

    def on_call(frame, event, arg):
        return on_line if frame.f_code is function.__code__ else None

    previous = sys.gettrace()
    sys.settrace(on_call)
    try:
        function()
    except ProgramError:
        raise
    except Exception as error:          # UnboundLocalError: a variable read before assignment
        raise ProgramError(f"{type(error).__name__}: {error}") from None
    finally:
        sys.settrace(previous)
    return "\n".join(steps)


def trace_skeleton(skeleton, spec):
    """Stage 2 for one skeleton: (code, trace) with slot placeholders, or None if it fails.

        trace_skeleton(sample_skeleton("alpha", rng), ALPHA)   # ('__V0__ = 5\\n...', '#STEP...')
    """
    code = render(skeleton)
    try:
        trace = trace_program(code, spec.value_range)
    except ProgramError:
        return None
    if spec.require_both_ops and not _executes_both_ops(trace):
        return None
    return code, trace


def _executes_both_ops(trace):
    ops = set(re.findall(r"^@\t*\S+ = \S+ ([+-]) \S+\$", trace, flags=re.M))
    return {"+", "-"} <= ops


# ------------------------------------------------------------------ stage 3: names
def canonical_name(slot):
    """Default names when no policy is given: a, b, ..., z, ba, bb, ... (keywords skipped).

        [canonical_name(i) for i in (0, 1, 25, 26)]   # ['a', 'b', 'z', 'ba']
    """
    name, k = "", slot
    while True:
        name = chr(ord("a") + k % 26) + name
        k //= 26
        if k == 0:
            break
    return name


class CanonicalNames:
    """Name policy giving slot i the i-th non-keyword canonical name."""

    def choose(self, variable, context):
        i, k = -1, -1
        while k < variable:
            i += 1
            if canonical_name(i) not in RESERVED:
                k += 1
        return canonical_name(i)


def _substitute(text, names):
    """Replace every placeholder by its name; return the text and the variable spans."""
    out, spans, seen, last, position = [], [], {}, 0, 0
    for match in SLOT_RE.finditer(text):
        slot = int(match.group(1))
        out.append(text[last:match.start()])
        position += match.start() - last
        name = names[slot]
        spans.append(Span("variable", position, position + len(name), name=name, id=slot,
                          occurrence=seen.get(slot, 0)))
        seen[slot] = seen.get(slot, 0) + 1
        out.append(name)
        position += len(name)
        last = match.end()
    out.append(text[last:])
    return "".join(out), spans


def fill_names(code, trace, names, meta=None):
    """Stage 3 for one program: substitute names (a list, index = slot) into placeholder code and
    trace, and build the Record with variable spans (code and trace) and trace-step spans.

        rec = fill_names("__V0__ = 1", trace_program("__V0__ = 1"), ["xy"])
        rec.code                     # 'xy = 1'
    """
    new_code, spans = _substitute(code, names)
    new_trace, target_spans = _substitute(trace, names)
    target_spans = sorted(target_spans + step_spans(new_trace),
                          key=lambda s: (s.start, s.kind != "trace_step"))
    return Record(new_code, spans, new_trace, target_spans, dict(meta or {}))


def choose_names(n_slots, policy, context, attempts=100):
    """Ask the policy for one distinct, non-keyword name per slot.

    The policy is any object with `choose(variable, context)` (data/names.py). `context` is a
    dict; this function adds "used" (the set of names already given in this program) and
    "candidates" (all slots). Policies with `choose_all(variable_ids, context)` (names.NamePolicy,
    needed by group policies such as exchange) name the whole program at once; the result must
    still be distinct, non-keyword names.

        choose_names(3, CanonicalNames(), {})   # ['a', 'b', 'c']
    """
    context = {**context, "candidates": list(range(n_slots)), "group": 0}
    if hasattr(policy, "choose_all"):
        given = policy.choose_all(list(range(n_slots)), {**context, "used": set()})
        names = [given[slot] for slot in range(n_slots)]
        if len(set(names)) < n_slots or RESERVED & set(names):
            raise ValueError(f"name policy gave repeated or reserved names: {names}")
        return names
    names, used = [], set()
    for slot in range(n_slots):
        for _ in range(attempts):
            name = policy.choose(slot, {**context, "used": used})
            if name not in used and name not in RESERVED:
                break
        else:
            raise ValueError(f"name policy gave no new name for slot {slot} after {attempts} tries")
        names.append(name)
        used.add(name)
    return names


# ------------------------------------------------------------------ the generator
def generate(spec="alpha", n=1000, seed=0, names=None, max_length=None, length_fn=len,
             keep=None, dedup=True, max_attempts=None):
    """Generate n TinyPy programs with their traces as a Dataset of Records.

    spec        a grammar.GrammarSpec or a language name ("alpha", "beta", ...)
    names       a name policy (`choose(variable, context)`); None gives canonical names a, b, ...
                The context passed to the policy is {"record_index", "seed", "language",
                "code" (placeholder code), "n_slots", "used"}.
    max_length  drop programs whose "trace" text (worst-case names) has length_fn(text) above it
    keep        extra predicate on the (placeholder-named) Record, e.g. a token-window check
    Record meta: source, generator, language, seed, index, skeleton (key for splits), lines,
    depth, steps, variables.

        ds = generate("beta", n=100, seed=1)
        ds[0].code, ds[0].target, ds[0].spans_of("variable")
    """
    spec = language(spec)
    programs = generate_programs(spec, n, seed, max_length, length_fn, keep, dedup, max_attempts)
    policy = names if names is not None else CanonicalNames()
    records = []
    for index, (skeleton, code, trace) in enumerate(programs):
        context = {"record_index": index, "seed": seed, "language": spec.name, "code": code,
                   "n_slots": skeleton.n_slots}
        meta = {"source": "tinypy", "generator": "native", "language": spec.name, "seed": seed,
                "index": index, "skeleton": skeleton.key, "lines": skeleton.lines,
                "depth": skeleton.max_depth, "steps": trace.count(STEP),
                "variables": skeleton.n_slots}
        records.append(fill_names(code, trace, choose_names(skeleton.n_slots, policy, context),
                                  meta))
    return Dataset(records, name=f"tinypy-{spec.name}")


def generate_programs(spec, n, seed=0, max_length=None, length_fn=len, keep=None, dedup=True,
                      max_attempts=None):
    """Stages 1 and 2: n (skeleton, placeholder code, placeholder trace) that pass every filter.

        programs = generate_programs(ALPHA, 10, seed=0)
    """
    spec = language(spec)
    rng = random.Random(seed)
    max_attempts = max_attempts or 1000 * n + 1000
    seen, programs, attempts = set(), [], 0
    worst = "z" * spec.max_name_length
    while len(programs) < n:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"only {len(programs)} of {n} programs after {max_attempts} tries")
        skeleton = sample_skeleton(spec, rng)                       # 1. structure
        if not keep_structure(skeleton, spec):
            continue
        traced = trace_skeleton(skeleton, spec)                     # 2. execution
        if traced is None:
            continue
        code, trace = traced
        if max_length is not None:
            text = SLOT_RE.sub(worst, code + "\n" + trace + "\n\n")
            if length_fn(text) > max_length:
                continue
        if keep is not None and not keep(fill_names(code, trace,
                                                     [slot_name(i) for i in range(skeleton.n_slots)])):
            continue
        if dedup:
            if skeleton.key in seen:
                continue
            seen.add(skeleton.key)
        programs.append((skeleton, code, trace))
    return programs


def split_by_skeleton(dataset, sizes, seed=0):
    """Split so that all records of one skeleton land in the same part (no program leaks between
    train and test, whatever names it was given).

        train, val, test = split_by_skeleton(ds, [0.8, 0.1, 0.1], seed=0)
    """
    return dataset.split(sizes, seed=seed, key=lambda r: r.meta["skeleton"])


# ------------------------------------------------------------------ statistics
def program_stats(dataset):
    """Summary statistics of TinyPy records, to compare generators.

    lines/steps/trace_chars/variables are means; statement_kinds are shares of all code lines;
    depth is the share of programs per maximum depth.

        program_stats(generate("alpha", 500))["lines"]   # about 6.7
    """
    n = len(dataset)
    kinds = {"assign": 0, "if": 0, "for": 0}
    depth, totals = {}, {"lines": 0, "steps": 0, "trace_chars": 0, "variables": 0}
    for r in dataset:
        lines = r.code.split("\n")
        for line in lines:
            word = line.lstrip("\t").split(" ", 1)[0]
            kinds[word if word in ("if", "for") else "assign"] += 1
        d = max(len(l) - len(l.lstrip("\t")) for l in lines)
        depth[d] = depth.get(d, 0) + 1
        totals["lines"] += len(lines)
        totals["steps"] += r.target.count(STEP)
        totals["trace_chars"] += len(r.target)
        totals["variables"] += len({s.id for s in r.spans if s.kind == "variable"})
    n_lines = sum(kinds.values())
    stats = {key: value / n for key, value in totals.items()}
    stats["statement_kinds"] = {k: v / n_lines for k, v in kinds.items()}
    stats["depth"] = {d: c / n for d, c in sorted(depth.items())}
    return stats
