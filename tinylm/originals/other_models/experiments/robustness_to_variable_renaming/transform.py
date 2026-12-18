"""Rename local variables in a training JSONL to create a training condition.

Modes:
  plain     nothing is renamed;
  halfvar   half of the local variables get names that are unique across the corpus;
  highdiv   all of them do;
  slots     half of the local variables are replaced by reference tokens (slots.py), numbered
            in order of first appearance within the document;
  slotsall  all of them are.

Every mode can run in several processes (--workers), and the result does not depend on their
number. The choice of variables depends on the document and the seed only. For the unique names of
halfvar and highdiv, the input is cut into FRESH_SHARDS blocks, and every block draws from its own
part of the name space, so no name is ever given twice in the corpus.
"""

import argparse
import json
import random
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env  # noqa: E402

MODES = ("plain", "halfvar", "highdiv", "slots", "slotsall")
SLOT_MODES = {"slots": 0.5, "slotsall": 1.0}
FRESH_MODES = {"halfvar": 0.5, "highdiv": 1.0}
FRESH_SHARDS = 64                   # fixed: the output must not depend on the number of workers


def document_rng(code, seed):
    """One random stream per document, so that documents can be processed in any order."""
    return random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass")) ^ (seed * 0x9E3779B1))


def slot_document(code, mix, seed, C=None, names=None):
    """One document with a share `mix` of its local variables replaced by reference tokens.
    The choice of variables depends on the document and the seed only."""
    from slots import SlotNames

    C = C or env.lib_module("corpus")
    names = names or SlotNames()
    names.reset()
    rng = document_rng(code, seed)
    return C.rename_document_halfvar(code, names, rng.random, mix_frac=mix)


_STATE = {}


def _start(mode, seed):
    from slots import SlotNames

    _STATE.update(C=env.lib_module("corpus"), names=SlotNames(), mix=SLOT_MODES[mode], seed=seed)


def _slot_lines(lines):
    """Worker: JSON lines in, JSON lines and counts out."""
    out, stats = [], Counter()
    for line in lines:
        row = json.loads(line)
        code = row.get("code")
        if not isinstance(code, str):
            raise ValueError("Every row needs a string 'code' field")
        new, status, n_names, _ = slot_document(
            code, _STATE["mix"], _STATE["seed"], _STATE["C"], _STATE["names"]
        )
        stats["rows"] += 1
        stats[status] += 1
        stats["changed"] += new != code
        stats["renamed_bindings"] += n_names
        out.append(json.dumps(dict(row, code=new), ensure_ascii=False))
    return out, stats


def _chunks(path, size):
    chunk = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunk.append(line)
                if len(chunk) == size:
                    yield chunk
                    chunk = []
    if chunk:
        yield chunk


def transform_slots(source, destination, mode, seed=2, workers=1, chunk=256):
    from other_models.runtime import digest, write_json

    stats = Counter()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as out:
            if workers > 1:
                import multiprocessing

                with multiprocessing.Pool(workers, _start, (mode, seed)) as pool:
                    for lines, part in pool.imap(_slot_lines, _chunks(source, chunk)):
                        out.write("\n".join(lines) + "\n")
                        stats.update(part)
            else:
                _start(mode, seed)
                for lines, part in map(_slot_lines, _chunks(source, chunk)):
                    out.write("\n".join(lines) + "\n")
                    stats.update(part)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    report = dict(
        stats,
        seed=seed,
        mode=mode,
        source_sha256=digest(source),
        output_sha256=digest(destination),
    )
    write_json(str(destination) + ".manifest.json", report)
    return report


def _blocks(path, n):
    """`n` byte ranges that cover the file, each starting at the start of a line."""
    size = Path(path).stat().st_size
    starts = [0]
    with open(path, "rb") as f:
        for k in range(1, n):
            f.seek(size * k // n)
            f.readline()
            starts.append(max(starts[-1], f.tell()))
    return list(zip(starts, starts[1:] + [size]))


def _fresh_block(task):
    """Worker: rename the documents of one block and write them to one part file."""
    source, part, shard, start, end, mode, seed = task
    C = env.lib_module("corpus")
    fresh = C.FreshNames(shard=shard, n_shards=FRESH_SHARDS, key=seed)
    stats = Counter()
    with open(source, "rb") as f, open(part, "w", encoding="utf-8", newline="\n") as out:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line.strip():
                continue
            row = json.loads(line)
            code = row.get("code")
            if not isinstance(code, str):
                raise ValueError("Every row needs a string 'code' field")
            new, status, n_names, _ = C.rename_document_halfvar(
                code, fresh, document_rng(code, seed).random, mix_frac=FRESH_MODES[mode]
            )
            stats["rows"] += 1
            stats[status] += 1
            stats["changed"] += new != code
            stats["renamed_bindings"] += n_names
            out.write(json.dumps(dict(row, code=new), ensure_ascii=False) + "\n")
    stats["other_length"] += fresh.exhausted
    return stats


def transform_fresh(source, destination, mode, seed=2, workers=1):
    import shutil

    from other_models.runtime import digest, write_json

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    parts = [destination.with_suffix(".part%02d" % k) for k in range(FRESH_SHARDS)]
    tasks = [
        (str(source), str(part), k, start, end, mode, seed)
        for k, (part, (start, end)) in enumerate(zip(parts, _blocks(source, FRESH_SHARDS)))
    ]
    tmp = destination.with_suffix(".tmp")
    stats = Counter()
    try:
        if workers > 1:
            import multiprocessing

            with multiprocessing.Pool(workers) as pool:
                for part in pool.imap_unordered(_fresh_block, tasks, chunksize=1):
                    stats.update(part)
        else:
            for task in tasks:
                stats.update(_fresh_block(task))
        with open(tmp, "wb") as out:
            for part in parts:
                with open(part, "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 24)
                part.unlink()
        tmp.replace(destination)
    finally:
        for path in (tmp, *parts):
            path.unlink(missing_ok=True)
    report = dict(
        stats,
        seed=seed,
        mode=mode,
        name_shards=FRESH_SHARDS,
        source_sha256=digest(source),
        output_sha256=digest(destination),
        **_diversity(source, destination),
    )
    write_json(str(destination) + ".manifest.json", report)
    return report


def _diversity(source, destination, rows=2000):
    """Distinct variable names over the first rows, before and after."""
    import itertools

    from other_models.runtime import read_jsonl

    C = env.lib_module("corpus")
    report = {}
    for key, path in (("distinct_before", source), ("distinct_after", destination)):
        names, errors = set(), 0
        for row in itertools.islice(read_jsonl(path), rows):
            try:
                names.update(C.extract_variables(row["code"], "python"))
            except Exception:  # noqa: BLE001
                errors += 1
        report.update({key: len(names), key.replace("distinct", "parse_errors"): errors})
    return report


def transform(source, destination, mode="halfvar", seed=2, workers=1):
    from other_models.runtime import digest, read_jsonl, write_json, write_jsonl

    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("The output must differ from the input")
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {', '.join(MODES)}")
    if mode in SLOT_MODES:
        return transform_slots(source, destination, mode, seed, workers)
    if mode in FRESH_MODES:
        return transform_fresh(source, destination, mode, seed, workers)
    stats = Counter()

    def rows():
        for row in read_jsonl(source):
            if not isinstance(row.get("code"), str):
                raise ValueError("Every row needs a string 'code' field")
            stats["rows"] += 1
            stats["plain"] += 1
            yield row

    write_jsonl(destination, rows())
    report = dict(stats, changed=0, renamed_bindings=0, seed=seed, mode=mode, source_sha256=digest(source),
                  output_sha256=digest(destination), **_diversity(source, destination))
    write_json(str(destination) + ".manifest.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=MODES, default="halfvar")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--workers", type=int, default=1, help="processes")
    a = p.parse_args()
    print(json.dumps(transform(a.input, a.output, a.mode, a.seed, a.workers), indent=2))
