"""Rename local variables in a training JSONL to create a training condition.

Modes:
  plain     nothing is renamed;
  halfvar   half of the local variables get names that are unique across the corpus;
  highdiv   all of them do;
  slots     half of the local variables are replaced by reference tokens (slots.py), numbered
            in order of first appearance within the document;
  slotsall  all of them are.

The slot modes do not share state between documents, so they can run in several processes
(--workers); the result does not depend on the number of workers.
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


def slot_document(code, mix, seed, C=None, names=None):
    """One document with a share `mix` of its local variables replaced by reference tokens.
    The choice of variables depends on the document and the seed only."""
    from slots import SlotNames

    C = C or env.lib_module("corpus")
    names = names or SlotNames()
    names.reset()
    rng = random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass")) ^ (seed * 0x9E3779B1))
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


def transform(source, destination, mode="halfvar", seed=2, workers=1):
    from other_models.runtime import digest, read_jsonl, write_json, write_jsonl

    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("The output must differ from the input")
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {', '.join(MODES)}")
    if mode in SLOT_MODES:
        return transform_slots(source, destination, mode, seed, workers)
    C = env.lib_module("corpus")
    fresh = C.FreshNames(key=seed)
    rng = random.Random(seed)
    stats = Counter()
    before, after = set(), set()

    def rows():
        for row in read_jsonl(source):
            if not isinstance(row.get("code"), str):
                raise ValueError("Every row needs a string 'code' field")
            code = out = row["code"]
            status, names = "plain", 0
            if mode != "plain":
                out, status, names, _sites = C.rename_document_halfvar(
                    code, fresh, rng.random, mix_frac=0.5 if mode == "halfvar" else 1.0
                )
            stats["rows"] += 1
            stats[status] += 1
            stats["changed"] += out != code
            stats["renamed_bindings"] += names
            # Distinct variable names over the first 2,000 rows, before and after.
            if stats["rows"] <= 2000:
                try:
                    before.update(C.extract_variables(code, "python"))
                    after.update(C.extract_variables(out, "python"))
                except Exception:
                    stats["diversity_parse_errors"] += 1
            yield dict(row, code=out)

    write_jsonl(destination, rows())
    report = dict(
        stats,
        seed=seed,
        mode=mode,
        source_sha256=digest(source),
        output_sha256=digest(destination),
        distinct_before=len(before),
        distinct_after=len(after),
    )
    write_json(str(destination) + ".manifest.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=MODES, default="halfvar")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--workers", type=int, default=1, help="processes, for the slot modes")
    a = p.parse_args()
    print(json.dumps(transform(a.input, a.output, a.mode, a.seed, a.workers), indent=2))
