"""Name policies: which new name each variable gets.

A name policy is a small object with one method,

    policy.choose(variable_id, context) -> str

where `context` is a dict describing the situation. The keys a policy may read:

    "old_name"   the variable's current name
    "used"       a set of names that must not be returned (words already in the code, keywords,
                 names given to other variables of the same record); the caller keeps it updated
    "old_names"  {variable_id: current name} for every variable being renamed together
    "candidates" every variable id that could be renamed in this group (record or function)
    "code"       the code being renamed;  "group" the group number (0 for a whole record,
                 the function index for per-function renaming)
    "u"          a float in [0, 1) from the caller's random stream (only `fresh` reads it)

Callers pass what they know and policies must not require more: codelab.data.tinypy.generate
passes used, candidates, group, code, n_slots, record_index, seed and language (no old names,
since a skeleton's slots have none), and calls choose_all when the policy has it. Policies that
need old names (`exchange`; `window` and `same_length` options for the length) say so.

`choose_all(variable_ids, context)` names a whole group at once; the default calls `choose`
once per variable. Policies that must see the whole group (`exchange`, `familiar`) override it.

    policy = coverage(0.1, seed=0)          # the TinyTracer diversity knob
    policy.choose(0, {})                    # -> 'smymc'
    rename(record, policy)                  # in codelab.data.transforms

Policies that reproduce original code (each is checked against the original in
tests/test_names_transforms.py):

    coverage(q)      Ibrahim's RQ2 generator, research_question_2/data_generation/
                     tinypy_code_tracing_generator_parallel.py (TinyPyGenerator2.generate_string)
    reserved()       the RQ2 evaluator's renamer, research_question_2/evaluation/
                     semantic_preserving_edits_scripts/indistrebution_perturbator.py (VariableRenamer)
    window(q, part)  Aziz's skeleton-first generator, dry_framework_new/01_data/
                     generate_training_snippets.py (NameSampler.draw)
    fresh()          the ICLR renaming library, lib/corpus.py (FreshNames); also Zakaria's
                     `random` condition
    exchange()       Zakaria's `exchange` condition (other_models/experiments/
                     robustness_to_variable_renaming/augment.py, Chooser + derangement)
    familiar(pool)   Zakaria's `familiar` condition (same file)

Policies with no original: pool(n), unseen(of), natural(), from_list(names).
"""
import builtins
import json
import keyword
import random
import sys
import zlib
from pathlib import Path

ALPHABET = "abcdefghijklmnopqrstuvwxyz"

# The reserved-word list of the TinyPy generators and of the RQ2 renamer, as written there.
TINYPY_RESERVED = frozenset([
    "False", "await", "else", "import", "pass",
    "None", "break", "except", "in", "raise",
    "True", "class", "finally", "is", "return",
    "and", "continue", "for", "lambda", "try",
    "as", "def", "from", "nonlocal", "while",
    "assert", "del", "global", "not", "with",
    "async", "elif", "if", "or", "yield",
])

# Never a good new name in Python: keywords (also soft ones like `match`) and builtins.
PYTHON_RESERVED = frozenset(keyword.kwlist) | frozenset(keyword.softkwlist) | frozenset(dir(builtins))

CTE = 123456789          # the orbit anchor of both TinyPy generators: x_0 = CTE mod 26**L


# ----------------------------------------------------------------------------- LCG helpers
def int_to_string(x, length):
    """The base-26 name of the integer x with exactly `length` letters ('a' is 0).

    int_to_string(0, 2) -> 'aa';  int_to_string(27, 2) -> 'bb'
    """
    letters = []
    for _ in range(length):
        letters.append(ALPHABET[x % 26])
        x //= 26
    return "".join(reversed(letters))


def string_to_int(name):
    """Inverse of int_to_string: string_to_int('bb') -> 27."""
    x = 0
    for ch in name:
        x = x * 26 + ALPHABET.index(ch)
    return x


def lcg_multiplier(m):
    """The multiplier both TinyPy generators use for modulus m (Hull-Dobell, with c = 1).

    It is lcm(prime factors of m, and 4 if 4 divides m) + 1. For m = 26**L with L >= 2 this is
    lcm(2, 4, 13) + 1 = 53, so the walk x -> 53 x + 1 (mod m) visits every integer once.
    """
    factors, n, p = set(), m, 2
    while p * p <= n:
        while n % p == 0:
            factors.add(p)
            n //= p
        p += 1
    if n > 1:
        factors.add(n)
    if m % 4 == 0:
        factors.add(4)
    lcm = 1
    for f in factors:
        lcm = lcm * f // _gcd(lcm, f)
    return lcm + 1


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def lcg_jump(x0, a, c, m, k):
    """x_k of the walk x_{n+1} = (a x_n + c) mod m, in O(log k) steps (as Aziz's lcg_jump)."""
    a_total, c_total = 1, 0
    a_step, c_step = a, c
    while k:
        if k & 1:
            a_total, c_total = (a_total * a_step) % m, (c_total * a_step + c_step) % m
        a_step, c_step = (a_step * a_step) % m, (c_step * a_step + c_step) % m
        k >>= 1
    return (a_total * x0 + c_total) % m


def orbit_name(length, k, cte=CTE):
    """The k-th name of the orbit of names of this length: orbit_name(3, 0) -> 'ghu'."""
    m = 26 ** length
    return int_to_string(lcg_jump(cte % m, lcg_multiplier(m), 1, m, k), length)


def _orbit_marks(length, lo, hi, cte=CTE):
    """A bytearray over all 26**length names, 1 for the names at orbit positions [lo, hi).

    Used to answer "can this policy produce that name?". It walks hi - lo steps, which takes
    a few seconds for 5-letter names, so callers cache the result.
    """
    m = 26 ** length
    a = lcg_multiplier(m)
    marks = bytearray(m)
    x = lcg_jump(cte % m, a, 1, m, lo)
    for _ in range(hi - lo):
        marks[x] = 1
        x = (a * x + 1) % m
    return marks


# ----------------------------------------------------------------------------- base class
class NamePolicy:
    """Base class of name policies. Subclasses implement `choose` (and `produces` if they can).

    rng: every policy draws from its own random.Random (pass seed=... or rng=...), so two
    policies never disturb each other's stream.
    """

    def choose(self, variable_id, context):
        raise NotImplementedError

    def choose_all(self, variable_ids, context):
        """{variable_id: new name} for a group of variables, choosing them one by one.

        context["used"] grows with every name given, so a group never gets a name twice.
        context["draws"], when given, holds one float per variable (passed on as context["u"]).
        """
        used = context.setdefault("used", set())
        old_names = context.get("old_names", {})
        draws = context.get("draws")
        new_names = {}
        for k, vid in enumerate(variable_ids):
            one = dict(context, old_name=old_names.get(vid), u=draws[k] if draws else None)
            name = self.choose(vid, one)
            new_names[vid] = name
            used.add(name)
        return new_names

    def produces(self, name):
        """True when this policy can ever return `name` (used by `unseen`)."""
        raise NotImplementedError(f"{type(self).__name__} cannot list the names it produces")


def _make_rng(seed, rng):
    return rng if rng is not None else random.Random(seed)


def _forbidden(name, context, reserved=TINYPY_RESERVED):
    return name in reserved or name in context.get("used", ())


# ----------------------------------------------------------------------------- coverage (RQ2)
class _CoverageWalk:
    """The LCG walk over the names of one length, exactly as TinyPyGenerator2.next_rand.

    The walk starts at x_0 = CTE mod m. Each draw moves `workers` steps forward (a corpus was
    generated by several worker processes, worker w taking positions w, w + W, w + 2W, ...).
    After `limit` = floor(q m) positions the walk restarts at x_0 (then moves `worker` steps).
    So the names ever produced are those at orbit positions [0, limit): a share q of all names.
    """

    def __init__(self, length, q, workers, worker, cte):
        self.m = 26 ** length
        self.a = lcg_multiplier(self.m)
        self.limit = max(1, int(self.m * q))
        self.workers, self.worker, self.cte = workers, worker, cte
        self.x, self.count = cte % self.m, 0
        self.advance(worker % self.limit)            # each worker starts at its own position

    def advance(self, steps):
        if steps >= self.limit:                      # original quirk: such a step never moves
            return
        for _ in range(steps):
            self.x = (self.a * self.x + 1) % self.m
        self.count += steps
        if self.count >= self.limit:
            self.restart()

    def restart(self):
        self.x, self.count = self.cte % self.m, 0
        for _ in range(self.worker):
            self.x = (self.a * self.x + 1) % self.m
        self.count += self.worker

    def next(self):
        self.advance(self.workers)
        return self.x


class Coverage(NamePolicy):
    """Names from the first share q of every length's orbit: the TinyTracer diversity knob.

    Reproduces TinyPyGenerator2.generate_string of the RQ2 generator draw for draw, given the
    same random stream: the length is lengths[rng.randint(0, len(lengths) - 1)]; a 1-letter name
    is rng.choice(a..z) (all 26 letters, whatever q); longer names come from the LCG walk, and a
    reserved word is skipped by drawing again. The original uses lengths=(1, 2, 3, 4, 5); the
    default here leaves out 1-letter names, which q cannot restrict.

    workers / worker: the original ran W worker processes and worker w produced the positions
    w, w + W, ...; use them to regenerate one worker's names. With the defaults (1, 0) the
    walk visits positions 0, 1, 2, ... in order.

    Collisions: a name in context["used"] is skipped like a reserved word (the original only
    skipped reserved words; the stream is the same whenever nothing collides).

        policy = coverage(0.1, seed=0)
        names = [policy.choose(i, {}) for i in range(5)]
        policy.produces(names[0])   # -> True
    """

    def __init__(self, q, lengths=(2, 3, 4, 5), seed=None, rng=None, workers=1, worker=0,
                 same_length=False, cte=CTE):
        if not 0 < q <= 1:
            raise ValueError("q must be in (0, 1]")
        self.q, self.lengths, self.same_length, self.cte = q, tuple(lengths), same_length, cte
        self.rng = _make_rng(seed, rng)
        self.workers, self.worker = workers, worker
        self.walks = {L: _CoverageWalk(L, q, workers, worker, cte) for L in self.lengths if L > 1}
        self._marks = {}

    def _length(self, context):
        if self.same_length and context.get("old_name"):
            return len(context["old_name"])
        return self.lengths[self.rng.randint(0, len(self.lengths) - 1)]

    def choose(self, variable_id, context):
        length = self._length(context)
        if length == 1:
            return self.rng.choice(ALPHABET)        # the original never checks 1-letter names
        walk = self.walks[length]
        name = int_to_string(walk.next(), length)
        tries = 1
        while _forbidden(name, context):
            if tries > walk.limit + 1:     # the whole share has been tried: nothing is free
                raise RuntimeError(f"coverage q={self.q}: every one of the {walk.limit} names of "
                                   f"length {length} is used or reserved")
            name = int_to_string(walk.next(), length)
            tries += 1
        return name

    def produces(self, name):
        """True if the corpus (all workers together) can contain `name`."""
        length = len(name)
        if length not in self.lengths or name in TINYPY_RESERVED:
            return False
        if length == 1:
            return True
        if length not in self._marks:
            self._marks[length] = _orbit_marks(length, 0, self.walks[length].limit, self.cte)
        return bool(self._marks[length][string_to_int(name)])

    def reserved(self, seed=None, rng=None):
        """The RQ2 evaluator's renamer over the same lengths: names unseen at this q.

        Raises when q is so large that the training names reach the reserve (q > 85%).
        """
        policy = Reserved(seed=seed, rng=rng, lengths=[L for L in self.lengths if L > 1],
                          cte=self.cte)
        for L, walk in self.walks.items():
            if walk.limit > policy.starts[L]:
                raise ValueError(f"q={self.q} reaches the reserved names of length {L}")
        return policy


def coverage(q, lengths=(2, 3, 4, 5), seed=None, rng=None, workers=1, worker=0,
             same_length=False):
    """A share q of all names of each length (see Coverage).

        policy = coverage(0.01, seed=0)
        policy.choose(0, {})
        policy.reserved()           # names this coverage never produces
    """
    return Coverage(q, lengths, seed, rng, workers, worker, same_length)


# ----------------------------------------------------------------------------- reserved (RQ2)
# Orbit positions where the RQ2 renamer starts, per length. They are m - floor(0.15 m) - 1:
# the renamer's hard-coded state "at 85% of m". The renamer moves before it returns, so its
# first name is at start + 1; it returns the name at `start` itself only after wrapping.
RQ2_RENAMER_START = {2: 574, 3: 14939, 4: 388429, 5: 10099169}


class Reserved(NamePolicy):
    """Names from the last 15% of every length's orbit: the RQ2 renamer (VariableRenamer).

    Reproduces VariableRenamer.generate_string draw for draw, given the same random stream:
    length = lengths[rng.randint(0, 3)] (the original: index = randint(1, 4), length index + 1),
    then one LCG step from a fixed state at about 85% of the orbit; after position m - 1 it
    wraps back to that state. The state persists across records, as in test_prep.py where one
    renamer serves the whole test set. Reserved words are skipped; so are names in
    context["used"] (the original did not check, the stream is the same whenever nothing
    collides).

    Disjoint from coverage(q) whenever q <= 0.85: coverage uses positions [0, floor(q m)) and
    floor(0.85 m) <= start for every length.

        policy = reserved(seed=564)        # test_prep.py seeds the global random with 564
        policy.choose(0, {})
    """

    def __init__(self, seed=None, rng=None, lengths=(2, 3, 4, 5), cte=CTE):
        self.rng = _make_rng(seed, rng)
        self.lengths, self.cte = tuple(lengths), cte
        self.starts, self.state = {}, {}
        for L in self.lengths:
            m = 26 ** L
            self.starts[L] = m - int(m * 0.15) - 1
            self.state[L] = self._start_state(L)
        self._marks = {}

    def _start_state(self, length):
        m = 26 ** length
        start = self.starts[length]
        return [lcg_jump(self.cte % m, lcg_multiplier(m), 1, m, start), start]

    def _next(self, length):
        m = 26 ** length
        x, count = self.state[length]
        x = (lcg_multiplier(m) * x + 1) % m
        count += 1
        self.state[length] = [x, count]
        if count >= m:                               # wrap back to the 85% state
            self.state[length] = self._start_state(length)
            return self.state[length][0]
        return x

    def choose(self, variable_id, context):
        length = self.lengths[self.rng.randint(0, len(self.lengths) - 1)]
        name = int_to_string(self._next(length), length)
        tries, size = 1, 26 ** length - self.starts[length]
        while _forbidden(name, context):
            if tries > size:
                raise RuntimeError(f"every reserved name of length {length} is used")
            name = int_to_string(self._next(length), length)
            tries += 1
        return name

    def produces(self, name):
        length = len(name)
        if length not in self.lengths or name in TINYPY_RESERVED:
            return False
        if length not in self._marks:
            self._marks[length] = _orbit_marks(length, self.starts[length], 26 ** length, self.cte)
        return bool(self._marks[length][string_to_int(name)])


def reserved(seed=None, rng=None, lengths=(2, 3, 4, 5)):
    """The RQ2 renamer: names never seen in training at q <= 85% (see Reserved).

        policy = reserved(seed=564)
        rename_all(test_set, policy)
    """
    return Reserved(seed, rng, lengths)


# ----------------------------------------------------------------------------- window (Aziz)
class Window(NamePolicy):
    """Names drawn uniformly from a window of the orbit: Aziz's NameSampler.

    part="id":  orbit positions [0, floor(q m)), the training names at diversity q;
    part="ood": positions [m - floor(0.15 m), m), the test names never seen in training.
    The length is the old name's length (context["length"] if given, else len(old_name)), as in
    Aziz's generator where a skeleton fixes every slot's length. When the context gives
    neither (e.g. codelab's own TinyPy skeletons), the length is drawn uniformly from `lengths`
    with self.rng (this case has no original to reproduce). A name already used or reserved
    is drawn again (at most 4096 times), exactly as NameSampler.draw.

        policy = window(0.1, "id", seed=0)
        policy.choose(0, {"length": 3})
    """

    def __init__(self, q=None, part="id", seed=None, rng=None, lengths=(2, 3, 4, 5), cte=CTE):
        if part not in ("id", "ood"):
            raise ValueError("part is 'id' or 'ood'")
        if part == "id" and q + 0.15 > 1.0:
            raise ValueError("an ID window above 85% overlaps the OOD names")
        self.rng = _make_rng(seed, rng)
        self.lengths, self.cte, self.part = tuple(lengths), cte, part
        self.windows = {}                            # length -> (first position, size)
        for L in self.lengths:
            m = 26 ** L
            if part == "id":
                self.windows[L] = (0, max(1, int(m * q)))
            else:
                size = max(1, int(m * 0.15))
                self.windows[L] = (m - size, size)
        self._marks = {}

    def choose(self, variable_id, context):
        length = context.get("length") or len(context.get("old_name") or "")
        if not length:
            length = self.lengths[self.rng.randint(0, len(self.lengths) - 1)]
        m = 26 ** length
        x0, a = self.cte % m, lcg_multiplier(m)
        lo, size = self.windows[length]
        for _ in range(4096):
            name = int_to_string(lcg_jump(x0, a, 1, m, lo + self.rng.randrange(size)), length)
            if not _forbidden(name, context):
                return name
        raise RuntimeError(f"no free name of length {length} in the window")

    def produces(self, name):
        length = len(name)
        if length not in self.lengths or name in TINYPY_RESERVED:
            return False
        if length not in self._marks:
            lo, size = self.windows[length]
            self._marks[length] = _orbit_marks(length, lo, lo + size, self.cte)
        return bool(self._marks[length][string_to_int(name)])


def window(q=None, part="id", seed=None, rng=None, lengths=(2, 3, 4, 5)):
    """Aziz's name windows (see Window): window(0.1) for training, window(part="ood") for tests.

        train_names = window(0.1, "id", seed=0)
        test_names = window(part="ood", seed=0)
    """
    return Window(q, part, seed, rng, lengths)


# ----------------------------------------------------------------------------- fresh (library)
FRESH_LENGTHS = (5, 6, 7, 8)
FRESH_WEIGHTS = (0.10, 0.30, 0.35, 0.25)


def _splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


class _Feistel:
    """A keyed shuffle of [0, n): a 4-round Feistel network, retried until it lands below n."""

    def __init__(self, n, key):
        self.n, self.key = n, key
        bits = max(2, (n - 1).bit_length())
        self.half = (bits + 1) // 2
        self.mask = (1 << self.half) - 1

    def __call__(self, x):
        while True:
            left, right = x >> self.half, x & self.mask
            for round_ in range(4):
                f = _splitmix64(((right << 8) | round_) ^ self.key) & self.mask
                left, right = right, left ^ f
            x = (left << self.half) | right
            if x < self.n:
                return x


class Fresh(NamePolicy):
    """A name never given before, anywhere in the corpus: the renaming library's FreshNames.

    Reproduces lib/corpus.py FreshNames.next(u) (used by rename_document_halfvar for the
    ICLR StarCoder corpora) and Zakaria's `random` condition (key = his seed). The length
    (5 to 8 letters, weights 10/30/35/25%) is chosen by a float u: context["u"] when the caller
    passes one (the library spends one draw of the document stream per name), else self.rng.
    For each length, a counter runs through [0, 26**L) and a keyed shuffle turns it into a
    name, so two calls never give the same name. Shard s of n_shards uses counters s, s + n, ...
    It does not look at context["used"] (neither does the original).

        policy = fresh(key=2)
        policy.choose(0, {"u": 0.5})     # 'evnjnph' (u picks the length: 7)
    """

    def __init__(self, key=0xC0FFEE, shard=0, n_shards=1, seed=None, rng=None):
        self.shard, self.n_shards = shard, n_shards
        self.rng = _make_rng(seed, rng)
        self.counter = {L: 0 for L in FRESH_LENGTHS}
        self.shuffle = {L: _Feistel(26 ** L, key ^ (L * 0x5DEECE66D)) for L in FRESH_LENGTHS}
        total, self.cumulative = 0.0, []
        for w in FRESH_WEIGHTS:
            total += w
            self.cumulative.append(total)
        self.cumulative = [c / total for c in self.cumulative]

    def choose(self, variable_id, context):
        u = context.get("u")
        if u is None:
            u = self.rng.random()
        length = FRESH_LENGTHS[-1]
        for i, c in enumerate(self.cumulative):
            if u < c:
                length = FRESH_LENGTHS[i]
                break
        for _ in range(len(FRESH_LENGTHS)):
            index = self.counter[length] * self.n_shards + self.shard
            if index < 26 ** length:
                self.counter[length] += 1
                return int_to_string(self.shuffle[length](index), length)
            length = length + 1 if length + 1 in self.shuffle else FRESH_LENGTHS[0]
        raise RuntimeError("every name length is exhausted")

    def produces(self, name):
        return len(name) in FRESH_LENGTHS and all(ch in ALPHABET for ch in name)


def fresh(key=0xC0FFEE, shard=0, n_shards=1, seed=None, rng=None):
    """Corpus-unique random names (see Fresh).

        policy = fresh(key=2)
        rename_halfvar(code, policy, random.Random(0).random)
    """
    return Fresh(key, shard, n_shards, seed, rng)


# ----------------------------------------------------------------------------- Zakaria's conditions
def scope_rng(code, group, seed, mode):
    """Zakaria's per-function random stream (augment.scope_rng): a pure function of the code,
    the function index, the seed and the condition name."""
    key = zlib.crc32(("%s|%d|%d" % (mode, group, seed)).encode()) ^ zlib.crc32(
        code.encode("utf-8", "surrogatepass"))
    return random.Random(key)


def derangement(names, rng):
    """Every name mapped to a different one of the list (augment.derangement): up to 64
    shuffles, then a rotation."""
    names = list(names)
    for _ in range(64):
        shuffled = names[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(names, shuffled)):
            return dict(zip(names, shuffled))
    return dict(zip(names, names[1:] + names[:1]))


class Exchange(NamePolicy):
    """The variables of a group exchange their names (a derangement): Zakaria's `exchange`.

    Every renamed variable gets the name of another variable of the same group, so names stay
    natural and familiar but point to the wrong variable. A group with one variable is paired
    with another candidate of the group (both change); with no other candidate it is left
    unchanged. The random stream is scope_rng(code, group, seed, "exchange"), as in augment.py.

        policy = exchange(seed=2)
        rename(record, policy)        # e.g. x, y, z -> y, z, x
    """

    def __init__(self, seed=2):
        self.seed = seed

    def choose(self, variable_id, context):
        raise TypeError("exchange names a whole group: use choose_all")

    def choose_all(self, variable_ids, context):
        old_names = context.get("old_names")
        if not old_names:
            raise ValueError("exchange needs the variables' current names (context['old_names']);"
                             " a program skeleton has none to exchange")
        rng = scope_rng(context.get("code", ""), context.get("group", 0), self.seed, "exchange")
        group = list(variable_ids)
        if len(group) == 1:
            others = [v for v in context.get("candidates", group) if v not in group]
            if not others:
                return {}
            group.append(rng.choice(others))
        id_of = {old_names[v]: v for v in group}
        swapped = derangement([old_names[v] for v in group], rng)
        return {id_of[old]: new for old, new in swapped.items()}


def exchange(seed=2):
    """Swap names among the variables of a record or function (see Exchange).

        policy = exchange(seed=2)
        policy.choose_all([0, 1], {"old_names": {0: "x", 1: "y"}})   # {0: 'y', 1: 'x'}
    """
    return Exchange(seed)


class Familiar(NamePolicy):
    """Frequent names of the training data, unrelated to the variable: Zakaria's `familiar`.

    For each variable, the pool names of the closest length (ties: the shorter) that the code
    does not already use (context["used"]) are candidates, and one is drawn with
    scope_rng(code, group, seed, "familiar"). A variable is left unchanged when every pool name
    is taken (augment.py counts it as "familiar_exhausted").

        policy = familiar(["data", "result", "value", "items"], seed=2)
        rename(record, policy)
    """

    def __init__(self, pool, seed=2):
        self.seed = seed
        self.by_length = {}
        for name in pool:
            self.by_length.setdefault(len(name), []).append(name)
        self.names = frozenset(pool)

    def choose(self, variable_id, context):
        one = dict(context, old_names={variable_id: context.get("old_name")})
        new = self.choose_all([variable_id], one)
        if variable_id not in new:
            raise RuntimeError("every name of the familiar pool is already used")
        return new[variable_id]

    def choose_all(self, variable_ids, context):
        rng = scope_rng(context.get("code", ""), context.get("group", 0), self.seed, "familiar")
        used = context.setdefault("used", set())
        new_names = {}
        for vid in variable_ids:
            old = context.get("old_names", {}).get(vid) or ""    # no old name: shortest first
            for length in sorted(self.by_length, key=lambda n: (abs(n - len(old)), n)):
                free = [n for n in self.by_length[length] if n not in used]
                if free:
                    new_names[vid] = rng.choice(free)
                    used.add(new_names[vid])
                    break
        return new_names

    def produces(self, name):
        return name in self.names


def familiar(pool, seed=2):
    """Frequent, natural names drawn at random (see Familiar).

        policy = familiar(frequent_pool("lexicon/"), seed=2)
    """
    return Familiar(pool, seed)


def frequent_pool(lexicon, size=3000):
    """The `size` most frequent usable variable names of a lexicon folder (variables.json maps
    name -> count), as augment.frequent_pool: no builtins, keywords, self/cls/_, stdlib module
    names or dunders.

        pool = frequent_pool("work/lexicon", 3000)
    """
    counts = json.loads((Path(lexicon) / "variables.json").read_text())
    excluded = set(dir(builtins)) | set(keyword.kwlist) | {"self", "cls", "_"}
    excluded |= set(getattr(sys, "stdlib_module_names", ()))
    names = [n for n in sorted(counts, key=lambda x: (-counts[x], x))
             if n not in excluded and not (n.startswith("__") and n.endswith("__"))
             and n.isascii() and n.isidentifier()]
    if not names:
        raise ValueError("the lexicon has no usable variable names")
    return names[:size]


def condition(mode, seed=2, pool=None, shard=0, n_shards=1):
    """The policy of one of Zakaria's renaming conditions, by name ("plain" gives None).

        policy = condition("exchange", seed=2)
    """
    if mode == "plain":
        return None
    if mode == "random":
        return Fresh(key=seed, shard=shard, n_shards=n_shards)
    if mode == "exchange":
        return Exchange(seed)
    if mode == "familiar":
        if not pool:
            raise ValueError("the familiar condition needs a pool of frequent names")
        return Familiar(pool, seed)
    raise ValueError(f"unknown condition {mode!r}")


# ----------------------------------------------------------------------------- simple policies
class FromList(NamePolicy):
    """Names drawn at random from a given list, never one already used in the record.

        policy = from_list(["alpha", "beta", "gamma"], seed=0)
    """

    def __init__(self, names, seed=None, rng=None):
        self.names = list(dict.fromkeys(names))
        self.rng = _make_rng(seed, rng)

    def choose(self, variable_id, context):
        free = [n for n in self.names if not _forbidden(n, context, PYTHON_RESERVED)]
        if not free:
            raise RuntimeError("every name of the list is already used")
        return self.rng.choice(free)

    def produces(self, name):
        return name in self.names


def from_list(names, seed=None, rng=None):
    """Names from your own list (see FromList).

        policy = from_list(["alpha", "beta"], seed=0)
    """
    return FromList(names, seed, rng)


def random_name(length, rng):
    """A random lowercase name of the given length: random_name(3, random.Random(0))."""
    return "".join(rng.choice(ALPHABET) for _ in range(length))


class Pool(FromList):
    """A fixed pool of n random names (lengths drawn from `lengths`), used over and over.

    The pool depends only on (n, seed, lengths); choices come from a second stream, so the
    pool stays the same whatever is renamed.

        policy = pool(10, seed=0)
        policy.names          # the 10 names
    """

    def __init__(self, n, seed=0, lengths=(2, 3, 4, 5)):
        maker = random.Random(seed)
        names = set()
        while len(names) < n:
            name = random_name(maker.choice(lengths), maker)
            if name not in PYTHON_RESERVED:
                names.add(name)
        super().__init__(sorted(names), rng=random.Random(seed + 1))


def pool(n, seed=0, lengths=(2, 3, 4, 5)):
    """A fixed pool of n names (see Pool).

        policy = pool(100, seed=0)
    """
    return Pool(n, seed, lengths)


class Unseen(NamePolicy):
    """Random names that another policy (or a set of names) never produces.

    of: a policy with `produces(name)`, or any collection of names.
    same_length: keep the old name's length (else a length from `lengths`).

        train = coverage(0.1)
        test = unseen(of=train, seed=0)
        test.choose(0, {"old_name": "abc"})   # a 3-letter name outside the 10% coverage
    """

    def __init__(self, of, same_length=True, lengths=(2, 3, 4, 5), seed=None, rng=None,
                 max_tries=100000):
        if isinstance(of, NamePolicy):
            self.seen = of.produces
        else:
            names = frozenset(of)
            self.seen = names.__contains__
        self.same_length, self.lengths, self.max_tries = same_length, tuple(lengths), max_tries
        self.rng = _make_rng(seed, rng)

    def choose(self, variable_id, context):
        old = context.get("old_name")
        length = len(old) if self.same_length and old else self.rng.choice(self.lengths)
        for _ in range(self.max_tries):
            name = random_name(length, self.rng)
            if not self.seen(name) and not _forbidden(name, context, PYTHON_RESERVED):
                return name
        raise RuntimeError(f"found no unseen name of length {length}")

    def produces(self, name):
        return not self.seen(name)


def unseen(of, same_length=True, lengths=(2, 3, 4, 5), seed=None, rng=None):
    """Names that `of` never produces (see Unseen).

        policy = unseen(of=coverage(0.1), seed=0)
    """
    return Unseen(of, same_length, lengths, seed, rng)


# Common identifier words of real Python code (lowercase, no builtins), for `natural()`.
NATURAL_WORDS = """
a b c d e f g h i j k m n p q r s t u v w x y z
acc age amount answer arr args array base batch begin best block body buf buffer cache
callback cell char child children col color cols column config count counter current cursor
data date day delta depth diff dist distance doc done dst due edge edges elem element end
entry error event extra factor field fields file filename first flag flags found frame
graph grid group head header height hi high idx image index info inner item items key keys
label last left length level limit line lines lo low mask matrix mid mode msg name names
node nodes num number obj offset old opts order out output pair parent part parts path
point points pos prev price queue rate ratio raw record records res result results ret
right root row rows scale score seen size source src stack start state status step
store string sub table target temp text tmp token tokens top total tree url user val
value values word words width x0 x1 y0 y1
""".split()


class Natural(FromList):
    """Realistic names: common identifier words of real code (NATURAL_WORDS).

        policy = natural(seed=0)
        policy.choose(0, {})     # 'item'
    """

    def __init__(self, seed=None, rng=None, words=None):
        super().__init__(words or NATURAL_WORDS, seed, rng)


def natural(seed=None, rng=None, words=None):
    """Realistic names (see Natural).

        policy = natural(seed=0)
    """
    return Natural(seed, rng, words)
