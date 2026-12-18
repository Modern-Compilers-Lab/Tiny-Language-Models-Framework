"""TinyPy text: turning trace text into records (with spans) and records back into text.

Every TinyPy generator (the two historical ones and the native one) writes the same text for one
program, the "trace" layout introduced by Ibrahim's generator:

    x = 5                       <- the program (record.code), lines indented with tabs
    if x > 3:
    \ty = x - 1
    #STEP                       <- record.target starts here: one step per executed line
    @x = 5$                     <- '@' marks the line about to run, '$' the state before it
    if x > 3:
    \ty = x - 1
    #STEP
    ...
    #STEP
    x = 5
    if x > 3:
    \ty = x - 1
    @^$x?5;y?4                  <- final step: '^' (return) and the final state

Training files separate programs with a blank line, so the training text of one program is
code + "\\n" + target + "\\n\\n" (format "trace").

    rec = parse_trace("a = 1\\n#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1")
    to_text(rec, "trace")       # 'a = 1\\n#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1\\n\\n'
    measured_diversity([rec])   # {1: {'distinct': 1, 'space': 26, 'coverage': 0.038...}, ...}
"""
import ast
import re

from ..records import Dataset, Record, Span

STEP = "#STEP\n"
SEPARATOR = "\n\n"
FORMATS = ("trace", "code", "output")


# ------------------------------------------------------------------ spans
def variable_names(code):
    """The variables of a TinyPy program, in order of first appearance in the code.

    A variable is any name that is assigned (an assignment target or a for-loop index). Names
    that are only read (e.g. `range`) are not variables.

        variable_names("b = 1\\na = b + 2")   # ['b', 'a']
    """
    try:
        stored = {node.id for node in ast.walk(ast.parse(code))
                  if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    except SyntaxError:
        # A stored program that is not valid Python (one in Ibrahim's simple_alpha data_10_p/test.txt
        # has a line " > > -75:"): take the assignment targets and for-loop indices by pattern.
        stored = set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", code, re.M)
                     + re.findall(r"^\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b", code, re.M))
    order = []
    for match in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", code):
        if match.group() in stored and match.group() not in order:
            order.append(match.group())
    return order


def find_variable_spans(text, names):
    """Spans of every whole-word occurrence of the given variables in `text`.

    id = position of the variable in `names` (order of first appearance in the code), occurrence
    = how many times that variable appeared before in this same text.

        find_variable_spans("ab = 1\\nb = ab", ["ab", "b"])   # ab@0, b@7, ab@11 (occurrence 1)
    """
    if not names:
        return []
    ids = {name: i for i, name in enumerate(names)}
    alternatives = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    pattern = re.compile(r"(?<![A-Za-z0-9_])(?:%s)(?![A-Za-z0-9_])" % alternatives)
    seen = {}
    spans = []
    for match in pattern.finditer(text):
        name = match.group()
        spans.append(Span("variable", match.start(), match.end(), name=name, id=ids[name],
                          occurrence=seen.get(name, 0)))
        seen[name] = seen.get(name, 0) + 1
    return spans


def step_spans(target):
    """One span per trace step ("#STEP\\n..." up to the next step), id = step number.

        step_spans("#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1")   # 2 spans
    """
    starts = [m.start() for m in re.finditer(re.escape(STEP), target)]
    ends = [s - 1 for s in starts[1:]] + [len(target)]       # the '\n' before a step is not in it
    return [Span("trace_step", s, e, id=i) for i, (s, e) in enumerate(zip(starts, ends))]


def make_record(code, target, meta=None):
    """A Record for a named TinyPy program and its trace, with variable and step spans.

        rec = make_record("a = 1", "#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1", {"source": "tinypy"})
        [s.text(rec.target) for s in rec.target_spans if s.kind == "variable"]   # ['a', 'a', 'a']
    """
    names = variable_names(code)
    spans = find_variable_spans(code, names)
    target_spans = find_variable_spans(target, names) + step_spans(target)
    target_spans.sort(key=lambda s: (s.start, s.kind != "trace_step"))
    return Record(code, spans, target, target_spans, dict(meta or {}))


def parse_trace(snippet, meta=None):
    """Split one program's trace text (as written in raw_ID.txt) into a Record.

        rec = parse_trace("a = 1\\n#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1")
        rec.code, rec.target[:5]       # ('a = 1', '#STEP')
    """
    code, rest = snippet.split("\n" + STEP, 1)
    return make_record(code, STEP + rest, meta)


def split_blob(text):
    """The program texts of a training file (programs separated by a blank line).

        split_blob("p1\\n\\np2\\n\\n")   # ['p1', 'p2']
    """
    return [part for part in text.split(SEPARATOR) if part]


# ------------------------------------------------------------------ formats
def final_state(record):
    """The final variable state of a traced program, e.g. 'a?1;b?3' (from its last step).

        final_state(parse_trace("a = 1\\n#STEP\\n@a = 1$\\n#STEP\\na = 1\\n@^$a?1"))   # 'a?1'
    """
    last_line = record.target.rsplit("\n", 1)[-1]
    if not last_line.startswith("@^$"):
        raise ValueError("trace does not end with a return step")
    return last_line[3:]


def to_text(record, format="trace"):
    """The training/testing text of one record.

    "trace"  : program + full trace, exactly as the original generators write it to raw_ID.txt
               and as the original tokenizers encode it (each program followed by "\\n\\n").
    "code"   : the program alone + "\\n\\n" (the code-only language-modelling format of
               tiny_scale/repro/make_data.py --code-only).
    "output" : the program + one step with the final state only: code + "\\n#STEP\\n@^$" + state
               + "\\n\\n". A CodeLab convention (no historical script wrote it); it uses only
               characters of the original TinyPy vocabulary.

        to_text(rec, "code")   # 'a = 1\\n\\n'
    """
    if format == "trace":
        return record.code + "\n" + record.target + SEPARATOR
    if format == "code":
        return record.code + SEPARATOR
    if format == "output":
        return record.code + "\n" + STEP + "@^$" + final_state(record) + SEPARATOR
    raise ValueError(f"unknown format {format!r}; choose one of {FORMATS}")


def to_texts(dataset, format="trace"):
    """to_text for every record; "".join(to_texts(ds)) is the content of a training file.

        open("raw_ID.txt", "w").write("".join(to_texts(ds)))
    """
    return [to_text(r, format) for r in dataset]


def read_trace_file(path, meta=None):
    """Read a historical training/test file (raw_ID.txt, test.txt, 24M_10_snippets_train.txt...)
    into a Dataset; record i gets meta {"index": i, **meta}.

        ds = read_trace_file("data_10_p/test.txt", {"source": "tinypy"})
    """
    with open(path) as f:
        parts = split_blob(f.read())
    return Dataset([parse_trace(p, {**(meta or {}), "index": i}) for i, p in enumerate(parts)])


# ------------------------------------------------------------------ name diversity
def measured_diversity(dataset, lengths=range(1, 6)):
    """Share of the identifier space actually used, per name length.

    For each length L: distinct = number of different variable names of length L in the dataset,
    space = 26**L, coverage = distinct / space. This is what Ibrahim's generator measures at the
    end of a run (it counts the distinct 5-letter words of raw_ID.txt and prints them as "unique
    apparent strings of length 5"), and what make_data.py stores as diversity_train. The
    generator's further "saturation" percentages need run statistics: see
    legacy.rq_saturation_report.

        measured_diversity(ds)[5]["distinct"]    # 150 for generate_rq(200, num_processes=4)
    """
    names = {L: set() for L in lengths}
    for record in dataset:
        for span in record.spans:
            if span.kind == "variable" and len(span.name) in names:
                names[len(span.name)].add(span.name)
    return {L: {"distinct": len(found), "space": 26 ** L, "coverage": len(found) / 26 ** L}
            for L, found in names.items()}
