"""Stage 1 of the native TinyPy generator: the grammar spec and program skeletons.

A GrammarSpec describes a TinyPy language (which statements, operators, how deep, how long,
which numbers). `sample_skeleton(spec, rng)` draws one program whose variables are numbered
slots instead of names; `render(skeleton)` prints it with slot placeholders `__V0__`, `__V1__`,
... (slot i is the i-th variable to appear in the code).

    rng = random.Random(0)
    skeleton = sample_skeleton(ALPHA, rng)
    print(render(skeleton))         # __V0__ = -23 - -85\\nif __V0__ > 7:\\n\\t__V1__ = ...

Language variants are specs, not copies of the generator (LANGUAGES below):
  alpha            Ibrahim's research_question_2 language (the published diversity sweep)
  beta             alpha + `for v in range(k)` loops (research_question_1/beta_0.X)
  alpha_1/2/d,     deeper and longer variants of research_question_1 (alpha_1.X, alpha_2.X,
  beta_1/2/d       alpha_D and the beta counterparts)
  deeper_nesting, longer_snippets, denser_snippets, mixed_ops, hidden_numbers
                   the OOD test languages of research_question_{1,2}/.../OOD
  alpha_dry        the grammar of Aziz's skeleton-first generator (dry_framework_new): 30%
                   of assignments reassign an existing variable, numbers uniform in -999..999
The OOD variants hidden_variables and longer_variable_names change names only; they are name
policies (data/names.py), not grammars.
"""
import hashlib
from dataclasses import dataclass, field, replace

# ------------------------------------------------------------------ the spec


@dataclass(frozen=True)
class GrammarSpec:
    """Everything that decides the shape of a TinyPy program (names excluded)."""
    name: str = "alpha"
    statements: tuple = ("assign", "if")     # add "for" for beta
    arithmetic: tuple = ("+", "-")
    comparisons: tuple = ("<", ">")
    one_op_per_program: bool = True          # alpha: every assignment of a program uses one op
    max_depth: int = 2                       # deepest indentation level
    min_lines: int = 5                       # the program may end only after this many lines
    max_lines: int = 10                      # it must end at this many (+1 to close a block)
    max_branches_per_depth: int = 2          # keep only programs with <= this many if/for
                                             # statements at every depth (None: no limit)
    digits: int = 3
    numbers: str = "by_length"               # "by_length": digit count uniform, then value
                                             # (Ibrahim); "uniform": value uniform (Aziz)
    number_team: int = 0                     # keep only numbers whose hash bit is this team
                                             # (half the numbers never appear; None: all)
    value_range: tuple = (-999, 999)         # every variable must stay inside, at every step
    loop_counts: tuple = (1, 3)              # range(k) with k uniform in this interval
    p_number: float = 0.15                   # assignment rhs: a number ...
    p_copy: float = 0.15                     # ... a variable, else a binary operation
    p_operand_variable: float = 0.5          # an operand is a variable (when one exists)
    p_reassign: float = 0.0                  # an assignment reuses an existing variable
    keep_min_lines: int = None               # OOD filters on the finished program
    keep_min_depth: int = None
    keep_min_branches: int = None            # some depth has at least this many if/for
    require_both_ops: bool = False           # both + and - in executed assignments
    max_name_length: int = 5                 # longest name a policy may give (length filter)
    notes: str = field(default="", compare=False)


ALPHA = GrammarSpec(notes="research_question_2/data_generation (Ibrahim), the published sweep")
BETA = replace(ALPHA, name="beta", statements=("assign", "if", "for"),
               notes="research_question_1/data_generation/beta_0.X")
LANGUAGES = {
    "alpha": ALPHA,
    "beta": BETA,
    "alpha_1": replace(ALPHA, name="alpha_1", max_depth=5, max_lines=15),
    "alpha_2": replace(ALPHA, name="alpha_2", max_depth=6, max_lines=15),
    "alpha_d": replace(ALPHA, name="alpha_d", max_depth=10, max_lines=15),
    "beta_1": replace(BETA, name="beta_1", max_depth=5, max_lines=15),
    "beta_2": replace(BETA, name="beta_2", max_depth=6, max_lines=15),
    "beta_d": replace(BETA, name="beta_d", max_depth=10, max_lines=15),
    "deeper_nesting": replace(ALPHA, name="deeper_nesting", max_depth=5, keep_min_depth=3),
    "longer_snippets": replace(ALPHA, name="longer_snippets", max_lines=20, keep_min_lines=11),
    "denser_snippets": replace(ALPHA, name="denser_snippets", max_branches_per_depth=None,
                               keep_min_branches=3),
    "mixed_ops": replace(ALPHA, name="mixed_ops", one_op_per_program=False,
                         require_both_ops=True),
    "hidden_numbers": replace(ALPHA, name="hidden_numbers", number_team=1),
    "alpha_dry": replace(ALPHA, name="alpha_dry", numbers="uniform", number_team=None,
                         p_reassign=0.3, notes="dry_framework_new (Aziz)"),
}


def language(spec):
    """A GrammarSpec from a spec or a language name.

        language("beta").statements    # ('assign', 'if', 'for')
    """
    return LANGUAGES[spec] if isinstance(spec, str) else spec


# ------------------------------------------------------------------ skeletons
@dataclass
class Var:
    slot: int


@dataclass
class Num:
    value: int


@dataclass
class BinOp:
    left: object
    op: str
    right: object


@dataclass
class Assign:
    slot: int
    value: object                 # Num, Var or BinOp


@dataclass
class If:
    left: object
    op: str
    right: object
    body: list


@dataclass
class For:
    slot: int
    count: int
    body: list


@dataclass
class Skeleton:
    """A program whose variables are slots 0..n_slots-1, plus facts used by the filters."""
    body: list
    n_slots: int
    lines: int
    max_depth: int
    branches_per_depth: dict      # depth -> number of if/for statements at that depth

    @property
    def key(self):
        """Identity of the skeleton (its placeholder text), for dedup and splits."""
        return hashlib.sha1(render(self).encode()).hexdigest()[:16]


def slot_name(slot):
    return f"__V{slot}__"


def _expr(e):
    if isinstance(e, Num):
        return str(e.value)
    if isinstance(e, Var):
        return slot_name(e.slot)
    return f"{_expr(e.left)} {e.op} {_expr(e.right)}"


def render(skeleton_or_body, depth=0):
    """The program text with slot placeholders, in the original layout (tabs, `a = b + c`).

        render(Skeleton([Assign(0, Num(5))], 1, 1, 0, {}))   # '__V0__ = 5'
    """
    body = skeleton_or_body.body if isinstance(skeleton_or_body, Skeleton) else skeleton_or_body
    lines = []
    for stmt in body:
        tabs = "\t" * depth
        if isinstance(stmt, Assign):
            lines.append(f"{tabs}{slot_name(stmt.slot)} = {_expr(stmt.value)}")
        elif isinstance(stmt, If):
            lines.append(f"{tabs}if {_expr(stmt.left)} {stmt.op} {_expr(stmt.right)}:")
            lines.append(render(stmt.body, depth + 1))
        else:
            lines.append(f"{tabs}for {slot_name(stmt.slot)} in range({stmt.count}):")
            lines.append(render(stmt.body, depth + 1))
    return "\n".join(lines)


def number_team(value):
    """Ibrahim's number 'team' (0 or 1): one bit of a hash of the value.

        number_team(5) in (0, 1)       # True
    """
    digest = hashlib.blake2b(value.to_bytes(8, byteorder="little", signed=True), digest_size=1)
    return digest.digest()[0] & 1


class _Sampler:
    """Draws one skeleton by emitting statements one at a time, like the original generators:
    at each step the allowed next keywords depend on the line count, the depth and whether the
    current block already has a line; one is chosen uniformly."""

    def __init__(self, spec, rng):
        self.spec, self.rng = spec, rng

    def sample(self):
        spec, rng = self.spec, self.rng
        self.op = rng.choice(spec.arithmetic)
        self.readable = []                   # slots assigned so far (textually), readable later
        self.n_slots = 0
        self.lines = 0
        self.max_depth = 0
        self.branches = {}
        program = []
        blocks = [program]                   # blocks[-1] receives the next statement
        while True:
            self.max_depth = max(self.max_depth, len(blocks) - 1)
            for keyword in self._next_keywords(len(blocks) - 1, bool(blocks[-1])):
                if keyword == "end":
                    return Skeleton(program, self.n_slots, self.lines, self.max_depth,
                                    self.branches)
                if keyword == "unindent":
                    blocks.pop()
                    continue
                stmt = self._statement(keyword, len(blocks) - 1)
                blocks[-1].append(stmt)
                self.lines += 1
                if keyword != "assign":
                    blocks.append(stmt.body)

    def _next_keywords(self, depth, block_has_lines):
        """The rules of Ibrahim's construct_skeleton: grow until min_lines, then may end,
        and must end at max_lines; a new block always gets at least one line."""
        spec = self.spec
        branch = [s for s in spec.statements if s != "assign"]
        if self.lines >= spec.max_lines:
            return ["assign", "end"] if depth > 0 and not block_has_lines else ["end"]
        options = ["assign"] + (branch if depth < spec.max_depth else [])
        if depth > 0 and block_has_lines:
            options.append("unindent")
        if self.lines >= spec.min_lines:
            options.append("end")
        choice = self.rng.choice(options)
        if choice == "end" and depth > 0 and not block_has_lines:
            return ["assign", "end"]
        return [choice]

    def _statement(self, keyword, depth):
        if keyword == "assign":
            return self._assignment()
        self.branches[depth] = self.branches.get(depth, 0) + 1
        if keyword == "if":
            left, right = self._operand(), self._operand()
            return If(left, self.rng.choice(self.spec.comparisons), right, [])
        slot = self._new_slot()              # loop index: a fresh variable, never read
        return For(slot, self.rng.randint(*self.spec.loop_counts), [])

    def _assignment(self):
        spec, rng = self.spec, self.rng
        reuse = self.readable and rng.random() < spec.p_reassign
        target = rng.choice(self.readable) if reuse else None
        u = rng.random()
        if u < spec.p_number:
            value = self._number()
        elif u < spec.p_number + spec.p_copy:
            value = Var(rng.choice(self.readable)) if self.readable else self._number()
        else:
            left, right = self._operand(), self._operand()
            op = self.op if spec.one_op_per_program else rng.choice(spec.arithmetic)
            value = BinOp(left, op, right)
        if target is None:
            target = self._new_slot()
            self.readable.append(target)
        return Assign(target, value)

    def _new_slot(self):
        self.n_slots += 1
        return self.n_slots - 1

    def _operand(self):
        if self.readable and self.rng.random() < self.spec.p_operand_variable:
            return Var(self.rng.choice(self.readable))
        return self._number()

    def _number(self):
        spec, rng = self.spec, self.rng
        if spec.numbers == "uniform":
            return Num(rng.choice((-1, 1)) * rng.randint(0, 10 ** spec.digits - 1))
        length = rng.randint(1, spec.digits)
        sign = rng.choice((-1, 1))
        while True:
            value = sign * rng.randrange(10 ** (length - 1) - 1, 10 ** length - 1)
            if spec.number_team is None or number_team(value) == spec.number_team:
                return Num(value)


def sample_skeleton(spec, rng):
    """Draw one program skeleton of the language `spec` (a GrammarSpec or a name).

        skeleton = sample_skeleton("alpha", random.Random(0))
        skeleton.lines, skeleton.n_slots, render(skeleton)
    """
    return _Sampler(language(spec), rng).sample()


def keep_structure(skeleton, spec):
    """The structural filters (before running the program): length, branches per depth, and
    the OOD variants' requirements.

        keep_structure(sample_skeleton("alpha", rng), ALPHA)   # True or False
    """
    spec = language(spec)
    branches = skeleton.branches_per_depth.values()
    if skeleton.lines > spec.max_lines:
        return False
    if spec.max_branches_per_depth is not None and any(b > spec.max_branches_per_depth
                                                       for b in branches):
        return False
    if spec.keep_min_lines is not None and skeleton.lines < spec.keep_min_lines:
        return False
    if spec.keep_min_depth is not None and skeleton.max_depth < spec.keep_min_depth:
        return False
    if spec.keep_min_branches is not None and not any(b >= spec.keep_min_branches
                                                      for b in branches):
        return False
    return True
