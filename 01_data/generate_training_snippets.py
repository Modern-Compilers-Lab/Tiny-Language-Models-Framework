#!/usr/bin/env python3
"""
TinyPy ID/OOD corpus builder -- skeleton-first pipeline, trace-once edition.

  1. SKELETONS  Generate structures with variable slots (__V0__, __V1__...) and
                TRACE THEM ONCE. Values, control flow, line numbers and step
                count are all name-independent, so the skeleton's trace is the
                trace of every renamed variant, modulo the names themselves.
                seed1 -> train skeletons, seed2 -> test skeletons.
                Stored as JSONL: {"skel":..., "trace":..., "lens":[...]}

  2. ID NAMING  For each percentage p, fill slots from the FIRST p% of the
                per-length LCG orbit. Pure regex substitution on the stored
                trace -- no exec, no settrace. ~100x faster than re-tracing.

  3. OOD NAMING Same test skeletons, filled from the LAST 15% of the same orbit.

ID and OOD share one LCG per length (same a, c, m). Disjointness is guaranteed
by index: ID occupies orbit positions [0, p*m), OOD occupies [m-0.15m, m). The
LCG is full-period by Hull-Dobell, so the windows never overlap for p <= 85%.

Outputs
    data/24M_skeleton_snippets.txt        JSONL (skel + trace + lens)
    data/1024_skeleton_snippets.txt       JSONL
    data/24M_{pct}_snippets_train.txt     raw traces, separated by a blank line
    data/1024_{pct}_snippets_test_ID.txt  raw traces, separated by a blank line
    data/1024_snippets_test_OOD.txt       raw traces, separated by a blank line

Usage (what run_all.sh does; --min-pct 0.5 must stay fixed for every call so the
skeleton set is identical at every diversity)
    python3 generate_training_snippets.py --stage all --min-pct 0.5 \
        --percentages 0.5 1 10 20 30 40 50 60 70 80 \
        --num-train 24000000 --num-test 1024 --num-processes 64 --data-dir DATA

    # add a diversity later without regenerating skeletons
    python3 generate_training_snippets.py --stage naming --min-pct 0.5 --percentages 80 ...

Note: names have length 2..5 (MIN_VAR_LENGTH = 2); single-letter names are never drawn.
Deduplication is within each skeleton file (train / test), not across files.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
from collections import deque, Counter
from functools import reduce
from math import gcd
from multiprocessing import Pool

from tqdm import tqdm


# ====================================================================
# Configuration
# ====================================================================
MIN_VAR_LENGTH = 2          # length-1 names are forbidden (only 26 exist)
MAX_STRING_LENGTH = 5
CTE = 123456789             # orbit anchor, position 0 of every length's series
OOD_FRACTION = 0.15         # OOD is the last 15% of the orbit

SEED_TRAIN_SKELETONS = 454647
SEED_TEST_SKELETONS = 909091
SEED_NAMING = 20260811      # shared across percentages on purpose: the draw
                            # order stays aligned, only the pool changes

SKELETON_BATCH = 20000      # skeletons per worker per round
NAMING_CHUNK = 20000        # skeletons per worker task in stage 2/3

RESERVED_WORDS = frozenset([
    "False", "await", "else", "import", "pass",
    "None", "break", "except", "in", "raise",
    "True", "class", "finally", "is", "return",
    "and", "continue", "for", "lambda", "try",
    "as", "def", "from", "nonlocal", "while",
    "assert", "del", "global", "not", "with",
    "async", "elif", "if", "or", "yield",
])

# The trailing __ is required, so __V1__ can never match inside __V12__.
SLOT_RE = re.compile(r"__V(\d+)__")


# ====================================================================
# LCG machinery
# ====================================================================
def prime_factors(n):
    factors = set()
    while n % 2 == 0:
        factors.add(2)
        n //= 2
    i = 3
    while i * i <= n:
        while n % i == 0:
            factors.add(i)
            n //= i
        i += 2
    if n > 1:
        factors.add(n)
    return sorted(factors)


def _lcm(a, b):
    return a * b // gcd(a, b)


def generate_multiplier(m):
    """Smallest a satisfying Hull-Dobell for c=1, giving full period m."""
    req = set(prime_factors(m))
    if m % 4 == 0:
        req.add(4)
    a = reduce(_lcm, req, 1) + 1
    if a >= m:
        raise ValueError("no valid multiplier < m")
    return a


def lcg_jump(x0, a, c, m, k):
    """x_k for x_{n+1} = a*x_n + c mod m, in O(log k)."""
    a_acc, c_acc = 1, 0
    a_cur, c_cur = a, c
    while k:
        if k & 1:
            a_acc, c_acc = (a_acc * a_cur) % m, (c_acc * a_cur + c_cur) % m
        a_cur, c_cur = (a_cur * a_cur) % m, (c_cur * a_cur + c_cur) % m
        k >>= 1
    return (a_acc * x0 + c_acc) % m


def int_to_string(x, length):
    s = []
    for _ in range(length):
        s.append(chr(ord('a') + x % 26))
        x //= 26
    return ''.join(reversed(s))


class NameSampler:
    """Draws names of a given length from a contiguous window of the orbit.

    kind='id'  -> window [0, floor(frac*m))     the first frac of the series
    kind='ood' -> window [m - floor(.15*m), m)  the last 15% of the series
    """

    def __init__(self, frac, kind="id", max_len=MAX_STRING_LENGTH, cte=CTE):
        if kind not in ("id", "ood"):
            raise ValueError(kind)
        if kind == "id" and frac + OOD_FRACTION > 1.0:
            raise ValueError(
                f"ID fraction {frac} overlaps the OOD tail; keep p <= {1.0-OOD_FRACTION}"
            )
        self.kind = kind
        self.frac = frac
        self.params = {}    # L -> (x0, a, c, m)
        self.window = {}    # L -> (lo, size)
        for L in range(MIN_VAR_LENGTH, max_len + 1):
            m = 26 ** L
            self.params[L] = (cte % m, generate_multiplier(m), 1, m)
            if kind == "id":
                lo, size = 0, max(1, int(m * frac))
            else:
                size = max(1, int(m * OOD_FRACTION))
                lo = m - size
            self.window[L] = (lo, size)

    @property
    def capacity(self):
        return {L: size for L, (_, size) in self.window.items()}

    def draw(self, L, rng, used, max_attempts=4096):
        x0, a, c, m = self.params[L]
        lo, size = self.window[L]
        for _ in range(max_attempts):
            name = int_to_string(lcg_jump(x0, a, c, m, lo + rng.randrange(size)), L)
            if name in used or name in RESERVED_WORDS:
                continue
            return name
        raise RuntimeError(
            f"NameSampler: exhausted length-{L} window (size={size}, kind={self.kind})"
        )


def assign_names(slot_lengths, sampler, rng):
    """Map every slot to a distinct name AT THE LENGTH THE SKELETON RECORDED.
    Lengths are never changed here -- skeleton generation already guaranteed
    that every snippet's per-length slot count fits the smallest pool in the
    sweep, so this can always be satisfied exactly."""
    caps = sampler.capacity
    used_per_len = Counter()
    used = set()
    names = []
    for L in slot_lengths:
        used_per_len[L] += 1
        if used_per_len[L] > caps[L]:
            raise RuntimeError(
                f"snippet needs {used_per_len[L]} length-{L} names but the pool "
                f"holds {caps[L]}. Skeletons were built for a higher --min-pct "
                f"than the percentage being named."
            )
        name = sampler.draw(L, rng, used)
        used.add(name)
        names.append(name)
    return names


def fill_slots(text, names):
    return SLOT_RE.sub(lambda mt: names[int(mt.group(1))], text)


# ====================================================================
# Skeleton generation (structure only, no names)
# ====================================================================
class Context:
    def __init__(self, init_dict, init_queue):
        self.GID = init_dict
        self.keywords_queue = init_queue

    def enqueue(self, keywords):
        for kw in keywords:
            self.keywords_queue.append(kw)

    def dequeue(self):
        if not self.keywords_queue:
            raise IndexError("dequeue from empty queue")
        return self.keywords_queue.popleft()


class ContextStack:
    def __init__(self):
        self.context_stack = []
        self.push()

    def push(self, init_dict=None, init_queue=None):
        self.context_stack.append(
            Context(dict() if init_dict is None else init_dict,
                    deque() if init_queue is None else init_queue)
        )

    def pop(self):
        return self.context_stack.pop()

    def top(self):
        return self.context_stack[-1]

    def depth(self):
        return len(self.context_stack) - 1


class SkeletonGenerator:
    """Same grammar as the original TinyPy generator, but every new variable is
    emitted as a slot token __Vi__ and its intended name length is recorded."""

    def __init__(self):
        self.VarSizeDist = [0] * 10
        self.SnipDepthDist = [0] * 11
        self.SnipLengthDist = [0] * 22

    def new_slot(self):
        # Length is drawn uniformly and is FINAL. If the resulting snippet
        # cannot be named at the sweep's smallest percentage, the whole snippet
        # is discarded (see _skeleton_worker) -- lengths are never adjusted.
        L = random.randint(MIN_VAR_LENGTH, MAX_STRING_LENGTH)
        idx = len(self.slot_lengths)
        self.slot_lengths.append(L)
        self.VarSizeDist[L - 1] += 1
        return f"__V{idx}__"

    def generate_number(self, power_limit):
        x = random.randint(0, 10 ** power_limit - 1)
        return random.choice((-1, 1)) * x

    def _operand(self):
        if self.generated_variables and random.random() < 0.5:
            return random.choice(self.generated_variables)
        return self.generate_number(self.max_digit_count)

    def initiate_code(self):
        while self.context_stack.top().keywords_queue:
            self.keyword = self.context_stack.top().dequeue()

            if self.keyword == "ASSIGNMENT":
                if random.random() < 0.3 and self.generated_variables:
                    lhs = random.choice(self.generated_variables)
                else:
                    lhs = self.new_slot()

                u = random.random()
                if u < 0.15:
                    rhs = self.generate_number(self.max_digit_count)
                elif u < 0.3:
                    rhs = (random.choice(self.generated_variables)
                           if self.generated_variables
                           else self.generate_number(self.max_digit_count))
                else:
                    op1 = self._operand()
                    op2 = self._operand()
                    rhs = f'{op1} {self.main_op} {op2}'

                tabs = '\t' * self.context_stack.depth()
                self.code_snippet += f'{tabs}{lhs} = {rhs}\n'
                if lhs not in self.generated_variables:
                    self.generated_variables.append(lhs)
                self.context_stack.top().GID["block_line_count"] += 1
                self.line_count += 1

            elif self.keyword == "IF_STATEMENT":
                self.if_count[self.context_stack.depth()] += 1
                op1 = self._operand()
                op2 = self._operand()
                cond = f"{op1} {random.choice(['<', '>'])} {op2}"
                tabs = '\t' * self.context_stack.depth()
                self.code_snippet += f'{tabs}if {cond}:\n'
                self.context_stack.top().GID["block_line_count"] += 1
                self.line_count += 1
                self.context_stack.push(init_dict={"block_line_count": 0})

            elif self.keyword == "UNINDENT":
                self.context_stack.pop()

            elif self.keyword == "END":
                pass

            else:
                raise Exception(f"No match for keyword {self.keyword}")

    def construct_skeleton(self):
        self.max_actual_nesting_depth = max(self.max_actual_nesting_depth,
                                            self.context_stack.depth())
        seq = []
        depth = self.context_stack.depth()
        block_lines = self.context_stack.top().GID.get("block_line_count")

        if self.line_count < self.min_line_count:
            if depth == 0:
                seq.append(random.choice(["ASSIGNMENT", "IF_STATEMENT"]))
            elif depth < self.max_nesting_depth:
                seq.append(random.choice(["ASSIGNMENT", "IF_STATEMENT", "UNINDENT"])
                           if block_lines != 0
                           else random.choice(["ASSIGNMENT", "IF_STATEMENT"]))
            else:
                seq.append(random.choice(["ASSIGNMENT", "UNINDENT"])
                           if block_lines != 0 else "ASSIGNMENT")
        elif self.line_count < self.max_line_count:
            if depth == 0:
                seq.append(random.choice(["ASSIGNMENT", "IF_STATEMENT", "END"]))
            elif depth < self.max_nesting_depth:
                if block_lines != 0:
                    seq.append(random.choice(
                        ["ASSIGNMENT", "IF_STATEMENT", "UNINDENT", "END"]))
                else:
                    kw = random.choice(["ASSIGNMENT", "IF_STATEMENT", "END"])
                    seq.extend(["ASSIGNMENT", "END"] if kw == "END" else [kw])
            else:
                if block_lines != 0:
                    seq.append(random.choice(["ASSIGNMENT", "UNINDENT", "END"]))
                else:
                    kw = random.choice(["ASSIGNMENT", "END"])
                    seq.extend(["ASSIGNMENT", "END"] if kw == "END" else [kw])
        else:
            if depth != 0 and block_lines == 0:
                seq.extend(["ASSIGNMENT", "END"])
            else:
                seq.append("END")
        self.context_stack.top().enqueue(seq)

    def generate(self):
        self.code_snippet = ""
        self.keyword = "[START]"
        self.context_stack = ContextStack()
        self.context_stack.top().GID["block_line_count"] = 0
        self.if_count = [0] * 11
        self.main_op = random.choice(['+', '-'])
        self.max_actual_nesting_depth = 0
        self.slot_lengths = []
        self.generated_variables = []
        self.max_digit_count = 3
        self.max_nesting_depth = 2
        self.line_count = 0
        self.min_line_count = 5
        self.max_line_count = 10

        while self.keyword != "END":
            self.construct_skeleton()
            self.initiate_code()
        return self.code_snippet


# ====================================================================
# Tracer (tinytracer framework, unchanged semantics)
# ====================================================================
TRACING_ENV = """
from sys import settrace

def line_tracer(frame, event, arg):
    current_step = code.split("\\n")
    for key, value in frame.f_locals.items():
        if isinstance(value, (int, float)):
            if value < -999 or value > 999:
                raise ValueError(f"Value out of range: {key} = {value}")
    state_fill = ";".join([f"{key}?{value:}" for key, value in frame.f_locals.items()])
    if event == "line":
        current_step[frame.f_lineno - 2] = "@" + current_step[frame.f_lineno - 2] + "$" + state_fill
        trace.append("#STEP\\n" + "\\n".join(current_step))
    elif event == 'return':
        current_step.append("@^" + "$" + state_fill)
        trace.append("#STEP\\n" + "\\n".join(current_step))
    return line_tracer

def global_tracer(frame, event, arg):
    return line_tracer

settrace(global_tracer)
try:
    func()
finally:
    settrace(None)
"""


def trace_snippet(snippet):
    indented = "\n".join(f"\t{line}" for line in snippet.split("\n"))
    program = "def func():\n" + indented + TRACING_ENV
    trace = []
    try:
        exec(program, {"__builtins__": __builtins__, "code": snippet, "trace": trace})
    except Exception as e:
        return None, type(e).__name__, str(e)
    return snippet + "\n" + "\n".join(trace), None, None


# ====================================================================
# Stage 1 -- skeletons (generated AND traced once)
# ====================================================================
def _skeleton_worker(args):
    worker_id, batch_size, seed, round_id, len_caps = args
    random.seed((seed * 1_000_003 + round_id * 9176 + worker_id) % (2 ** 32))
    gen = SkeletonGenerator()
    out = []
    stats = Counter()
    attempts = 0
    max_attempts = batch_size * 8
    while len(out) < batch_size and attempts < max_attempts:
        attempts += 1
        skel = gen.generate().strip("\n")
        if gen.line_count > gen.max_line_count or any(c > 2 for c in gen.if_count):
            stats["rejected_shape"] += 1
            continue
        # Kill any snippet that cannot be named at the sweep's smallest
        # percentage. Lengths stay exactly as drawn; infeasible snippets simply
        # never enter the corpus, so every percentage sees the same set.
        need = Counter(gen.slot_lengths)
        if any(need[L] > len_caps[L] for L in need):
            stats["rejected_pool"] += 1
            continue
        traced, err, _ = trace_snippet(skel)
        if err is not None:
            stats[err] += 1
            continue
        stats["ok"] += 1
        out.append((skel, traced, list(gen.slot_lengths)))
    return out, dict(stats)


def build_skeletons(path, target, seed, num_processes, len_caps, dedupe=True):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    seen = set()
    written = 0
    totals = Counter()
    per_worker = max(1, min(SKELETON_BATCH, target // num_processes + 1))

    with open(path, "w", encoding="utf-8") as fh, \
         Pool(processes=num_processes) as pool, \
         tqdm(total=target, desc=f"skeletons -> {os.path.basename(path)}",
              mininterval=1.0) as pbar:
        rnd = 0
        stall = 0
        while written < target:
            args = [(w, per_worker, seed, rnd, len_caps) for w in range(num_processes)]
            before = written
            for batch, stats in pool.imap(_skeleton_worker, args):
                totals.update(stats)
                lines = []
                for skel, traced, lens in batch:
                    if written + len(lines) >= target:
                        break
                    if dedupe:
                        h = hashlib.blake2b(skel.encode(), digest_size=8).digest()
                        if h in seen:
                            totals["dup"] += 1
                            continue
                        seen.add(h)
                    lines.append(json.dumps(
                        {"skel": skel, "trace": traced, "lens": lens}))
                if lines:
                    fh.write("\n".join(lines) + "\n")
                    written += len(lines)
                    pbar.update(len(lines))
            rnd += 1
            stall = stall + 1 if written == before else 0
            if stall >= 3:
                print(f"\n  no new unique skeletons in 3 rounds; stopping at {written}/{target}")
                break
    print(f"  {path}: {written} skeletons | stats={dict(totals)}")
    return written


def load_skeletons(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            yield rec["trace"], rec["lens"]


def count_lines(path):
    n = 0
    with open(path, "rb") as fh:
        while True:
            block = fh.read(1 << 22)
            if not block:
                return n
            n += block.count(b"\n")


# ====================================================================
# Stages 2 and 3 -- naming by substitution (no tracing)
# ====================================================================
_SAMPLER = None


def _naming_init(frac, kind):
    global _SAMPLER
    _SAMPLER = NameSampler(frac, kind=kind)


def _naming_worker(args):
    """args = (start_index, [(skel_trace, lens), ...])
    Returns one pre-joined blob so the parent only does a single write."""
    start, chunk = args
    parts = []
    for offset, (skel_trace, lens) in enumerate(chunk):
        rng = random.Random((SEED_NAMING * 1_000_003 + start + offset) % (2 ** 63))
        names = assign_names(lens, _SAMPLER, rng)
        parts.append(fill_slots(skel_trace, names))
    return "\n\n".join(parts), len(parts)


def name_corpus(skeleton_path, out_path, frac, kind, num_processes, label=""):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    total = count_lines(skeleton_path)

    def chunks():
        buf, start = [], 0
        for i, item in enumerate(load_skeletons(skeleton_path)):
            if not buf:
                start = i
            buf.append(item)
            if len(buf) == NAMING_CHUNK:
                yield (start, buf)
                buf = []
        if buf:
            yield (start, buf)

    written = 0
    with open(out_path, "w", encoding="utf-8") as fh, \
         Pool(processes=num_processes, initializer=_naming_init,
              initargs=(frac, kind)) as pool, \
         tqdm(total=total, desc=f"naming {label}", mininterval=1.0) as pbar:
        # imap preserves order -> snippet N is the same structure in every file
        for blob, n in pool.imap(_naming_worker, chunks(), chunksize=1):
            fh.write(blob)
            fh.write("\n\n")
            written += n
            pbar.update(n)
    print(f"  {out_path}: {written} snippets")
    return written


# ====================================================================
# Main
# ====================================================================
def pct_token(p):
    return "%g" % p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["skeletons", "naming", "all"], default="all")
    ap.add_argument("--percentages", type=float, nargs="+",
                    default=[0.5, 1, 10, 20, 30, 40, 50, 60, 70, 80],
                    help="ID diversity in PERCENT (0.5 means 0.5%%)")
    ap.add_argument("--num-train", type=int, default=24_000_000)
    ap.add_argument("--num-test", type=int, default=1024)
    ap.add_argument("--num-processes", type=int, default=64)
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--train-tag", default="24M")
    ap.add_argument("--min-pct", type=float, default=None,
                    help="smallest ID percentage the skeletons must support "
                         "(default: min of --percentages). Snippets that cannot "
                         "be named at this percentage are discarded at stage 1.")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="skip skeleton dedup (saves ~1.5GB RAM at 24M)")
    args = ap.parse_args()

    d = args.data_dir
    train_skel = os.path.join(d, f"{args.train_tag}_skeleton_snippets.txt")
    test_skel = os.path.join(d, f"{args.num_test}_skeleton_snippets.txt")

    for p in args.percentages:
        if p / 100.0 + OOD_FRACTION > 1.0:
            sys.exit(f"percentage {p}% overlaps the OOD tail "
                     f"(max {100*(1-OOD_FRACTION):g}%)")

    min_pct = args.min_pct if args.min_pct is not None else min(args.percentages)
    len_caps = NameSampler(min_pct / 100.0, "id").capacity

    if args.stage in ("skeletons", "all"):
        print("\n=== STAGE 1: skeletons (generate + trace once) ===")
        print(f"  lengths drawn uniformly over {MIN_VAR_LENGTH}..{MAX_STRING_LENGTH} "
              f"and never adjusted; pools at {min_pct:g}% are {len_caps}, so any "
              f"snippet exceeding those per-length counts is discarded outright")
        build_skeletons(train_skel, args.num_train, SEED_TRAIN_SKELETONS,
                        args.num_processes, len_caps, dedupe=not args.no_dedupe)
        build_skeletons(test_skel, args.num_test, SEED_TEST_SKELETONS,
                        args.num_processes, len_caps, dedupe=not args.no_dedupe)

    if args.stage in ("naming", "all"):
        print("\n=== STAGE 2: ID naming ===")
        for p in args.percentages:
            tok = pct_token(p)
            frac = p / 100.0
            print(f"\n-- {tok}%  pool sizes per length: "
                  f"{NameSampler(frac, 'id').capacity}")
            name_corpus(train_skel,
                        os.path.join(d, f"{args.train_tag}_{tok}_snippets_train.txt"),
                        frac, "id", args.num_processes, label=f"ID {tok}% train")
            name_corpus(test_skel,
                        os.path.join(d, f"{args.num_test}_{tok}_snippets_test_ID.txt"),
                        frac, "id", args.num_processes, label=f"ID {tok}% test")

        print("\n=== STAGE 3: OOD naming ===")
        name_corpus(test_skel,
                    os.path.join(d, f"{args.num_test}_snippets_test_OOD.txt"),
                    OOD_FRACTION, "ood", args.num_processes, label="OOD test")

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()