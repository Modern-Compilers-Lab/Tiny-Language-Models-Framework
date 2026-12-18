"""Record which names a model saw in training, so that OOD names can be checked against it.

Writes seen_names.npy and variables.json, with optional token_counts.npy and audit.json.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import chain
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env  # noqa: E402

MAX_NAME = 32
LOWER_RUN = re.compile(r"[a-z]+")
FLUSH_EVERY = 5_000_000


def name_hash(name):
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "big")


class Lexicon:
    def __init__(self, folder):
        import numpy as np

        self.folder = Path(folder)
        self.hashes = np.load(self.folder / "seen_names.npy", mmap_mode="r")
        self.variables = json.loads((self.folder / "variables.json").read_text())
        self.manifest = json.loads((self.folder / "manifest.json").read_text())

    def __contains__(self, name):
        import numpy as np

        value = name_hash(name)
        # A plain int below 2**63 would make NumPy copy the whole array to float64.
        i = int(np.searchsorted(self.hashes, np.uint64(value)))
        return i < len(self.hashes) and int(self.hashes[i]) == value

    def __len__(self):
        return len(self.hashes)


def token_counts(path, tokenizer, batch=512, limit=0):
    """Occurrences of every token in a training JSONL."""
    import numpy as np
    from other_models.runtime import read_jsonl

    counts = np.zeros(len(tokenizer), dtype=np.int64)
    rows = []

    def flush():
        ids = tokenizer(rows, add_special_tokens=False)["input_ids"]
        flat = np.fromiter(chain.from_iterable(ids), dtype=np.int64)
        counts[:] += np.bincount(flat, minlength=len(counts))
        rows.clear()

    for n, row in enumerate(read_jsonl(path)):
        if limit and n >= limit:
            break
        rows.append(row["code"])
        if len(rows) == batch:
            flush()
    if rows:
        flush()
    return counts


def packed_counts(folder, data, chunk=1 << 27):
    """Token counts read from the packed training tokens of data, without the EOS separators."""
    import numpy as np
    from other_models.runtime import digest

    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["limit"] or meta["data_sha256"] != digest(data):
        raise ValueError(f"{folder} does not hold the whole of {data}")
    tokens = np.memmap(folder / "tokens.bin", dtype=meta["dtype"], mode="r")
    counts = np.zeros(meta["vocab_size"], dtype=np.int64)
    for start in range(0, len(tokens), chunk):
        counts += np.bincount(tokens[start : start + chunk], minlength=len(counts))
    counts[meta["eos_token_id"]] -= meta["documents"]
    return counts


def build(
    inputs,
    output,
    tokenizer=None,
    variable_docs=200_000,
    min_count=5,
    limit=0,
    packed=None,
):
    import numpy as np
    from other_models.runtime import digest, read_jsonl, write_json

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    C = env.lib_module("corpus")
    chunks, pending, rows = [], set(), Counter()

    def flush():
        if pending:
            chunks.append(
                np.fromiter((name_hash(x) for x in pending), np.uint64, len(pending))
            )
            pending.clear()

    variables = Counter()
    for index, path in enumerate(inputs):
        for n, row in enumerate(read_jsonl(path)):
            if limit and n >= limit:
                break
            code = row["code"]
            rows[str(path)] += 1
            pending.update(
                w for w in set(LOWER_RUN.findall(code)) if len(w) <= MAX_NAME
            )
            if len(pending) >= FLUSH_EVERY:
                flush()
            if index == 0 and n < variable_docs:
                try:
                    variables.update(set(C.extract_variables(code, "python")))
                except Exception:
                    rows["variable_parse_failures"] += 1
    flush()
    if not chunks:
        raise ValueError("The training data has no names")
    seen = np.unique(np.concatenate(chunks))
    np.save(output / "seen_names.npy", seen)
    kept = {
        name: count
        for name, count in variables.most_common()
        if count >= min_count and name.isidentifier() and len(name) <= 20
    }
    (output / "variables.json").write_text(json.dumps(kept))
    manifest = dict(
        inputs={str(p): digest(p) for p in inputs},
        documents=dict(rows),
        distinct_seen=len(seen),
        variables=len(kept),
        min_count=min_count,
        variable_docs=variable_docs,
        limit=limit,
        seen_sha256=digest(output / "seen_names.npy"),
    )
    if packed:
        if limit:
            raise ValueError("--packed counts every document; drop --limit")
        counts = packed_counts(packed, inputs[0])
        np.save(output / "token_counts.npy", counts)
        manifest.update(token_total=int(counts.sum()), packed=str(packed))
    elif tokenizer:
        from transformers import AutoTokenizer

        # Either a tokenizer folder or a training run with model/.
        source = Path(tokenizer)
        source = source / "model" if (source / "model").is_dir() else source
        tok = AutoTokenizer.from_pretrained(source)
        counts = token_counts(inputs[0], tok, limit=limit)
        np.save(output / "token_counts.npy", counts)
        manifest.update(token_total=int(counts.sum()), tokenizer=str(tokenizer))
    write_json(output / "manifest.json", manifest)
    return manifest


def audit(corpus, folder, rename_seed=564):
    """Share of the names of the unchecked renaming that occur in training, by length."""
    env.setup()
    W = env.lib_module("whyscale")
    W.CACHE = str(Path(corpus).resolve())
    lexicon = Lexicon(folder)
    recs = json.loads((Path(corpus) / "real6_corpus.json").read_text())["recs"]
    by_length = {}
    for i, rec in enumerate(recs):
        # The same per-function stream as the "samelen" view of whyscale._real6_build.
        rng = random_for(rec, i, rename_seed, W)
        mapping = W._real6_map(
            rec["src"], rec["names"], set(rec["others"]), "samelen", None, rng, 0
        )
        for old, new in (mapping or {}).items():
            cell = by_length.setdefault(len(old), [0, 0])
            cell[0] += new in lexicon
            cell[1] += 1
    seen = sum(c[0] for c in by_length.values())
    total = sum(c[1] for c in by_length.values())
    return dict(
        generated_names=total,
        generated_names_in_training=seen,
        share_in_training=seen / total if total else None,
        by_length={
            str(k): dict(in_training=v[0], names=v[1], share=v[0] / v[1])
            for k, v in sorted(by_length.items())
        },
    )


def random_for(rec, index, rename_seed, W):
    import random

    mode = W.REAL6_MODES.index("samelen")
    return random.Random(rename_seed * 1_000_003 + index * 131 + 7919 * mode)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", nargs="+", required=True, help="training JSONL files")
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", help="checkpoint whose tokens to count in --input")
    p.add_argument(
        "--packed", help="count tokens from this packed copy of the first --input"
    )
    p.add_argument("--variable-docs", type=int, default=200_000)
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--limit", type=int, default=0, help="first N documents per input")
    p.add_argument("--audit-corpus", help="corpus folder to audit the old renaming on")
    a = p.parse_args(argv)
    if a.packed and a.tokenizer:
        p.error("--packed and --tokenizer exclude each other")
    manifest = build(
        a.input,
        a.output,
        a.tokenizer,
        a.variable_docs,
        a.min_count,
        a.limit,
        a.packed,
    )
    print(json.dumps(manifest, indent=2))
    if a.audit_corpus:
        result = audit(a.audit_corpus, a.output)
        env.write_json(Path(a.output) / "audit.json", result)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
