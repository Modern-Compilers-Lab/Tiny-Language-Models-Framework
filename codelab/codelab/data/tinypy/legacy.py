"""The two historical TinyPy generators, run unchanged, returning CodeLab records.

    ds = generate_rq(200, rarity=0.8, num_processes=4)            # Ibrahim (TinyLM paper)
    ds = generate_skeleton(200, pct=10, num_processes=4)          # Aziz (ICLR paper)
    "".join(to_texts(ds)) == open("data/raw_ID.txt").read()       # byte for byte (gate G-D1)

How the originals are run
-------------------------
The original files are imported by path (importlib), never copied or edited. Their main loops
(`create_corpus`, `build_skeletons`, `name_corpus`) run as written; only their surroundings are
swapped, by assigning names in the freshly loaded module object:

* `Pool` -> a serial pool that runs the worker tasks in this process, in submission order, which
  is the order `pool.map` / `pool.imap` return results in. Each task receives a fresh deep copy
  of a bound-method worker, as a real worker receives a fresh unpickled copy (Ibrahim's workers
  mutate their LCG table `self.arr`). Every worker re-seeds the global `random` at its start, so
  the serial run draws exactly the numbers the parallel run drew. The output therefore depends
  on `num_processes` (it partitions the work and steps the name LCG), exactly as in the original.
* `open` / `os` -> an in-memory file system, so nothing is written to ./data.
* `tqdm` / `print` -> silent; prints are kept in `dataset.meta["log"]`.

The caller's global `random` state is saved and restored around every call.

Seeds
-----
Ibrahim's script has no seed option: worker w of batch b seeds `random.seed(454647 + b*P + w)`.
`generate_rq(seed=s)` passes s - 454647 extra through the worker's own `seed_offset` argument,
so seed=454647 (the default) is the published stream. Seeds closer than b*P apart share worker
streams; use seeds at least 1_000_000 apart.
Aziz's script takes the skeleton seed as an argument (454647 train, 909091 test, 8675309471923
for the 10240 evaluation pool); naming always uses his fixed SEED_NAMING.

Run statistics (error counts, size distributions, printed lines) are attached as
`dataset.meta` (saved by Dataset.save as meta.json).
"""
import copy
import hashlib
import importlib.util
import io
import json
import os
import random
import types
from itertools import count
from pathlib import Path

from ..records import Dataset
from .text import SEPARATOR, measured_diversity, parse_trace, split_blob

RELEASE = Path(os.environ.get("CODELAB_RELEASE_2026",
                              Path(__file__).resolve().parents[4] / "release_2026"))
_RQ1 = RELEASE / "research_question_1" / "data_generation"
_RQ2 = RELEASE / "research_question_2" / "data_generation"
_SCRIPT = "tinypy_code_tracing_generator_parallel.py"

# Ibrahim-style generator scripts. "alpha" produced the published diversity sweep.
RQ_SCRIPTS = {
    "alpha": _RQ2 / _SCRIPT,                      # rarity is a module global (default 0.8)
    "alpha_rq1": _RQ1 / "alpha_0.X" / _SCRIPT,    # same grammar, batch 2000, local dedup
    "beta": _RQ1 / "beta_0.X" / _SCRIPT,          # + for loops
    "alpha_1": _RQ1 / "alpha_1.X" / _SCRIPT, "alpha_2": _RQ1 / "alpha_2.X" / _SCRIPT,
    "alpha_d": _RQ1 / "alpha_D" / _SCRIPT, "beta_1": _RQ1 / "beta_1.X" / _SCRIPT,
    "beta_2": _RQ1 / "beta_2.X" / _SCRIPT, "beta_d": _RQ1 / "beta_D" / _SCRIPT,
}
OOD_VARIANTS = ("deeper_nesting", "denser_snippets", "hidden_numbers", "hidden_variables",
                "longer_snippets", "longer_variable_names", "mixed_ops")
SKELETON_SCRIPT = RELEASE / "dry_framework_new" / "01_data" / "generate_training_snippets.py"
RQ_BASE_SEED = 454647


def rq_script(name, folder="1"):
    """Path of an Ibrahim-style script: a key of RQ_SCRIPTS, an OOD variant (from the RQ2
    folder OOD/data_{folder}_p/, whose rarity is fixed inside the file), or a path.

        rq_script("beta"); rq_script("deeper_nesting", folder="10")
    """
    if name in RQ_SCRIPTS:
        return RQ_SCRIPTS[name]
    if name in OOD_VARIANTS:
        return _RQ2 / "OOD" / f"data_{folder}_p" / name / _SCRIPT
    return Path(name)


# ------------------------------------------------------------------ running originals
_module_ids = count()


def load_original(path):
    """Import an original script by path as a fresh module (its top level has no side effects
    beyond imports; everything else is under `if __name__ == "__main__"`).

        mod = load_original(rq_script("alpha")); mod.rarity   # 0.8
    """
    spec = importlib.util.spec_from_file_location(f"_codelab_legacy_{next(_module_ids)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _MemoryFiles:
    """A dict of path -> text standing in for the disk, with an `open` like the builtin."""

    def __init__(self):
        self.files = {}
        self.sinks = {}           # path -> _StreamFile factory: written text is streamed, not kept

    def open(self, path, mode="r", *args, **kwargs):
        path = os.path.normpath(str(path))
        if "w" in mode and path in self.sinks:
            return self.sinks[path]()
        if "w" in mode or "a" in mode:
            return _MemoryFile(self, path, self.files.get(path, "") if "a" in mode else "")
        if "b" in mode:
            return io.BytesIO(self.files[path].encode("utf-8"))
        return io.StringIO(self.files[path])


class _MemoryFile(io.StringIO):
    def __init__(self, owner, path, initial):
        super().__init__()
        self.write(initial)
        self.owner, self.path = owner, path

    def close(self):
        if not self.closed:
            self.owner.files[self.path] = self.getvalue()
        super().close()


class _StreamFile:
    """A write-only file whose text goes to `consume(texts)` in chunks of `chunk` programs: the
    programs split_blob would cut from the whole text, each followed by SEPARATOR (the
    generate_rq_texts form). The text after the last separator is held until more arrives, so
    the cut is the same as cutting the whole text at once."""

    def __init__(self, consume, chunk):
        self.consume, self.chunk = consume, chunk
        self.rest, self.ready, self.closed = "", [], False

    def write(self, text):
        self.rest += text
        if SEPARATOR in self.rest:
            *parts, self.rest = self.rest.split(SEPARATOR)
            self.ready.extend(p + SEPARATOR for p in parts if p)
            if len(self.ready) >= self.chunk:
                self._flush()
        return len(text)

    def _flush(self):
        if self.ready:
            ready, self.ready = self.ready, []
            self.consume(ready)

    def close(self):
        if not self.closed:
            if self.rest:
                self.ready.append(self.rest + SEPARATOR)
                self.rest = ""
            self._flush()
            self.closed = True


class _SerialPool:
    """Runs the tasks a multiprocessing.Pool would run, in this process and in order."""

    def __init__(self, processes=None, initializer=None, initargs=(), change_args=None):
        self.change_args = change_args
        if initializer is not None:
            initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, function, iterable, chunksize=1):
        for args in iterable:
            # a real worker unpickles its own copy of a bound method's object
            worker = copy.deepcopy(function) if isinstance(function, types.MethodType) else function
            yield worker(self.change_args(args) if self.change_args else args)

    def map(self, function, iterable, chunksize=None):
        return list(self.imap(function, iterable))


_FORK_TASK = None          # (function, change_args) seen by forked pool workers


def _fork_call(args):
    """One task in a forked worker: a fresh deep copy of the bound-method worker per task, as
    _SerialPool (and a real Pool at chunksize 1) gives it."""
    function, change_args = _FORK_TASK
    worker = copy.deepcopy(function) if isinstance(function, types.MethodType) else function
    return worker(change_args(args) if change_args else args)


class _ForkPool(_SerialPool):
    """_SerialPool's tasks run in forked processes, results returned in submission order.

    Ibrahim's workers are pure (each re-seeds the global `random` at its start and returns its
    snippets; only the parent writes), so the output is byte-identical to the serial run; it
    only takes 1/processes of the time. The worker is not pickled: forked children inherit it
    through _FORK_TASK. Prints made inside workers are not collected into meta["log"] (the
    original prints nothing there). CODELAB_SERIAL_GENERATION=1 keeps the serial pool."""

    def __init__(self, processes=None, initializer=None, initargs=(), change_args=None):
        super().__init__(processes, initializer, initargs, change_args)
        self.processes = max(1, min(int(processes or 1), os.cpu_count() or 1,
                                    int(os.environ.get("CODELAB_GENERATION_PROCESSES", 64))))

    def imap(self, function, iterable, chunksize=1):
        yield from self.map(function, iterable)

    def map(self, function, iterable, chunksize=None):
        global _FORK_TASK
        import multiprocessing
        tasks = list(iterable)
        _FORK_TASK = (function, self.change_args)
        try:
            with multiprocessing.get_context("fork").Pool(min(self.processes, len(tasks))) as pool:
                return pool.map(_fork_call, tasks, chunksize=1)
        finally:
            _FORK_TASK = None


class _Silent:
    """Stands in for tqdm: iterates like its argument, ignores progress calls."""

    def __init__(self, iterable=None, *args, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, *args):
        pass

    def close(self):
        pass

    def set_description(self, *args, **kwargs):
        pass


def _sandbox(module, change_args=None, parallel=False):
    """Swap the module's Pool, open, os, tqdm and print; return (files, log). parallel: run the
    pool's tasks in forked processes (_ForkPool, same output) unless CODELAB_SERIAL_GENERATION=1."""
    files, log = _MemoryFiles(), []
    pool = _ForkPool if parallel and os.environ.get("CODELAB_SERIAL_GENERATION") != "1" else _SerialPool
    module.Pool = lambda *a, **k: pool(*a, change_args=change_args, **k)
    module.open = files.open
    module.os = types.SimpleNamespace(makedirs=lambda *a, **k: None, path=os.path)
    module.tqdm = _Silent
    module.print = lambda *args, **kwargs: log.append(" ".join(str(a) for a in args))
    return files, log


def _keep_random_state(function):
    def wrapper(*args, **kwargs):
        state = random.getstate()
        try:
            return function(*args, **kwargs)
        finally:
            random.setstate(state)
    wrapper.__doc__, wrapper.__name__ = function.__doc__, function.__name__
    return wrapper


def _records(text, meta):
    return [parse_trace(snippet, {**meta, "index": i}) for i, snippet in enumerate(split_blob(text))]


def _shape(record):
    lines = record.code.split("\n")
    return {"lines": len(lines), "depth": max(len(l) - len(l.lstrip("\t")) for l in lines),
            "steps": record.target.count("#STEP"),
            "variables": len({s.id for s in record.spans})}


# ------------------------------------------------------------------ Ibrahim
@_keep_random_state
def generate_rq(n, seed=RQ_BASE_SEED, rarity=0.8, num_processes=64, script="alpha"):
    """Ibrahim's generator (research_question_2), run unchanged: the programs the script writes
    to data/raw_ID.txt for `--num-snippets n --num-processes num_processes`, same order.

    Returns exactly what the script writes, which can be a few more than n: each batch gives
    every worker remaining//P + 1 programs. Set `rarity` (the script's module global, i.e. the
    share q of the name space) to None for scripts whose rarity is fixed inside the file (OOD).
    The published sweep used num_processes=64.

        ds = generate_rq(200, rarity=0.01, num_processes=4)
        ds.meta["stats"]["value_errors"]; ds[0].meta["lines"]
    """
    path = rq_script(script)
    module = load_original(path)
    if rarity is not None:
        if not hasattr(module, "rarity"):
            raise ValueError(f"{path} fixes its rarity inside the file; pass rarity=None")
        module.rarity = rarity
    shift = seed - RQ_BASE_SEED

    def change_args(args):          # (worker_id, batch_size, seed_offset, max_dup, P)
        worker_id, batch_size, seed_offset, max_dup, processes = args
        return worker_id, batch_size, seed_offset + shift, max_dup, processes

    files, log = _sandbox(module, change_args, parallel=True)
    module.ParallelTinyPyCodeTracingGenerator(num_snippets=n).create_corpus(num_processes)
    used_rarity = rarity if rarity is not None else _fixed_rarity(module)
    meta = {"source": "tinypy", "generator": "rq", "script": _relative(path), "seed": seed,
            "rarity": used_rarity, "num_processes": num_processes}
    records = _records(files.files[os.path.normpath("data/raw_ID.txt")], meta)
    for r in records:
        r.meta.update(_shape(r))
    dataset = Dataset(records, name=f"tinypy-rq-{script}")
    dataset.meta = {**meta, "n_requested": n, "log": log,
                    "stats": json.loads(files.files[os.path.normpath("data/stats.txt")])}
    return dataset


@_keep_random_state
def generate_rq_texts(n, seed=RQ_BASE_SEED, rarity=0.8, num_processes=64, script="alpha"):
    """The program texts of generate_rq (same programs, same order), without parsing records:
    texts[i] == to_text(generate_rq(...)[i], "trace"), i.e. each program followed by the blank
    line that separates programs in raw_ID.txt. For callers that only write or pack the trace
    text (tinylm_tracers.trained): parsing 20M records took hours and hundreds of GB.

        texts = generate_rq_texts(200, rarity=0.01, num_processes=4)
    """
    path = rq_script(script)
    module = load_original(path)
    if rarity is not None:
        if not hasattr(module, "rarity"):
            raise ValueError(f"{path} fixes its rarity inside the file; pass rarity=None")
        module.rarity = rarity
    shift = seed - RQ_BASE_SEED

    def change_args(args):
        worker_id, batch_size, seed_offset, max_dup, processes = args
        return worker_id, batch_size, seed_offset + shift, max_dup, processes

    files, _ = _sandbox(module, change_args, parallel=True)
    module.ParallelTinyPyCodeTracingGenerator(num_snippets=n).create_corpus(num_processes)
    return [p + SEPARATOR for p in split_blob(files.files.pop(os.path.normpath("data/raw_ID.txt")))]


@_keep_random_state
def generate_rq_stream(n, consume, seed=RQ_BASE_SEED, rarity=0.8, num_processes=64, script="alpha",
                       chunk=1_000_000):
    """generate_rq_texts without holding the texts: consume(texts) receives them in order, in
    chunks of about `chunk` programs, while the script runs (the concatenation of the chunks is
    generate_rq_texts(...)). Returns the script's stats. For sets too large for one list
    (tracing/data_scaling_300m: 300M programs).

        generate_rq_stream(10_000, lambda texts: print(len(texts)), chunk=4_000)
    """
    path = rq_script(script)
    module = load_original(path)
    if rarity is not None:
        if not hasattr(module, "rarity"):
            raise ValueError(f"{path} fixes its rarity inside the file; pass rarity=None")
        module.rarity = rarity
    shift = seed - RQ_BASE_SEED

    def change_args(args):
        worker_id, batch_size, seed_offset, max_dup, processes = args
        return worker_id, batch_size, seed_offset + shift, max_dup, processes

    files, _ = _sandbox(module, change_args, parallel=True)
    files.sinks[os.path.normpath("data/raw_ID.txt")] = lambda: _StreamFile(consume, chunk)
    module.ParallelTinyPyCodeTracingGenerator(num_snippets=n).create_corpus(num_processes)
    return json.loads(files.files[os.path.normpath("data/stats.txt")])


def _fixed_rarity(module):
    """The rarity a script hard-codes in TinyPyGenerator2.__init__ (OOD variants)."""
    try:
        return module.TinyPyGenerator2([[0, 0, 0, 0, 1] for _ in range(5)], 0, 1, 1).rarity
    except Exception:
        return None


def _relative(path):
    try:
        return str(Path(path).resolve().relative_to(RELEASE.resolve().parent))
    except ValueError:
        return str(path)


def rq_saturation_report(dataset, length=5):
    """The diversity numbers Ibrahim's script prints after a run (its __main__ block), computed
    the same way from the dataset and its run statistics (dataset.meta from generate_rq):

      unique            distinct names of `length` letters ("unique apparent strings")
      total_snippets    generated + all rejected programs
      estimated_actual  (total_snippets / generated) * unique
      saturation_achievable_pct   100 * estimated_actual / (names of that length drawn)
      saturation_theory_pct       100 * estimated_actual / (rarity * 26**length)

        rq_saturation_report(generate_rq(200, num_processes=4))["unique"]   # 150
    """
    stats, rarity = dataset.meta["stats"], dataset.meta["rarity"]
    unique = measured_diversity(dataset, [length])[length]["distinct"]
    generated = stats.get("generated", 0)
    total = (stats.get("value_errors", 0) + stats.get("unbound_errors", 0)
             + stats.get("other_errors", 0) + generated)
    actual = (total / generated) * unique
    return {"generated": generated, "unique": unique, "total_snippets": total,
            "estimated_actual": actual,
            "saturation_achievable_pct": 100 * actual / stats["StringSizeDist"][length - 1],
            "saturation_theory_pct": 100 * actual / (rarity * (26 ** length))}


def rq_split(dataset, test=2048, val=10_000):
    """The positional split of data_preparation_CB_parallel.py: first `test` programs -> test,
    next `val` -> val, the rest -> train (that script reads raw_ID.txt directly, so no oversize
    filter is applied; tiny_scale/repro/make_data.py drops oversize programs first).

        test, val, train = rq_split(ds)
    """
    return dataset[:test], dataset[test:test + val], dataset[test + val:]


# ------------------------------------------------------------------ Aziz
@_keep_random_state
def generate_skeleton(n, seed=454647, pct=10.0, kind="id", min_pct=0.5, num_processes=64,
                      dedupe=True):
    """Aziz's skeleton-first generator (dry_framework_new/01_data), run unchanged.

    Stage 1 builds n skeletons with `seed` (454647 = the 24M train file, 909091 = the 1024 test
    file, 8675309471923 = the 10240 evaluation pool) and traces them once; stages 2/3 fill the
    slots with names from the first pct% (kind="id") or the last 15% (kind="ood") of each
    length's LCG orbit. The result equals the file the script writes for
    `--num-train n --percentages pct --min-pct min_pct --num-processes num_processes`
    (24M_{pct}_snippets_train.txt for the train seed, {n}_{pct}_snippets_test_ID.txt or
    {n}_snippets_test_OOD.txt for the others). Keep min_pct equal to the sweep's (0.5).

        ds = generate_skeleton(64, seed=909091, kind="ood", num_processes=4)
        ds[0].meta["skeleton"], ds[0].meta["slot_lengths"]
    """
    module = load_original(SKELETON_SCRIPT)
    files, log = _sandbox(module)
    caps = module.NameSampler(min_pct / 100.0, "id").capacity
    module.build_skeletons("skeletons.jsonl", n, seed, num_processes, caps, dedupe=dedupe)
    frac = pct / 100.0 if kind == "id" else module.OOD_FRACTION
    module.name_corpus("skeletons.jsonl", "named.txt", frac, kind, num_processes)

    skeletons = [json.loads(line) for line in files.files["skeletons.jsonl"].splitlines()]
    meta = {"source": "tinypy", "generator": "skeleton", "seed": seed, "kind": kind,
            "pct": pct if kind == "id" else None, "min_pct": min_pct,
            "num_processes": num_processes}
    records = _records(files.files["named.txt"], meta)
    for r, skel in zip(records, skeletons):
        r.meta.update(_shape(r))
        r.meta.update(skeleton=hashlib.blake2b(skel["skel"].encode(), digest_size=8).hexdigest(),
                      skeleton_index=r.meta["index"], slot_lengths=skel["lens"])
    dataset = Dataset(records, name=f"tinypy-skeleton-{kind}")
    dataset.meta = {**meta, "log": log, "skeletons": [s["skel"] for s in skeletons]}
    return dataset
