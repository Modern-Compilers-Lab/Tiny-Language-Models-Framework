#!/usr/bin/env python3
"""
Shard a TinyPy train corpus into fixed-size .bin files of token ids.

Input   data/24M_{pct}_snippets_train.txt   snippets separated by a blank line
Output  data/1M_{pct}_{index}_train.bin     uint8 token ids, flat stream
        data/1M_{pct}_{index}_train.json    per-shard meta (counts, checksum)

Sharding is by SNIPPET COUNT, not token count: every shard holds exactly
--shard-size snippets except possibly the last. Because the corpora for
different percentages are structurally identical, shard k of 0.5% and shard k
of 30% contain the same snippets under different names -- so a curriculum that
swaps percentage at a checkpoint keeps the data aligned step for step.

Snippet boundaries survive inside the token stream: each snippet is encoded
with its trailing '\\n\\n', which is a single token id. Splitting a shard back
into snippets is a split on that id.

Usage (run_all.sh tokenizes one percentage per call)
    python3 tokenize_corpus.py --input ../data/24M_0.5_snippets_train.txt \\
        --pct 0.5 --num-processes 64

    # every percentage in a directory
    python3 tokenize_corpus.py --data-dir ../data --train-tag 24M \\
        --percentages 0.5 1 10 20 30 --num-processes 64
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from multiprocessing import Pool

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer, UnknownTokenError


SEPARATOR = "\n\n"
BATCH = 20000          # snippets per worker task


# ====================================================================
# Streaming reader: never loads the whole file
# ====================================================================
def iter_snippets(path):
    """Yield snippets from a corpus whose records are separated by a blank
    line. Streams, so a 35 GB file costs a few MB of RAM."""
    buf = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line == "\n":
                if buf:
                    yield "".join(buf).rstrip("\n")
                    buf = []
                continue
            buf.append(line)
    if buf:
        yield "".join(buf).rstrip("\n")


def batched(iterable, n):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


# ====================================================================
# Worker
# ====================================================================
_TOK = None


def _init():
    global _TOK
    _TOK = TinypyTokenizer()


def _encode_batch(snippets):
    try:
        return _TOK.encode_snippets(snippets, SEPARATOR)
    except UnknownTokenError as e:
        return ("ERROR", str(e))


# ====================================================================
# Shard writer
# ====================================================================
class ShardWriter:
    """Writes a stream of (blob, n_snippets) into shards of exactly
    shard_size snippets. A batch that straddles a boundary is split at the
    separator token so no snippet is ever cut in half."""

    def __init__(self, out_dir, prefix, shard_size, sep_id, verbose=True):
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = shard_size
        self.sep_id = sep_id
        self.verbose = verbose
        self.index = 0
        self.fh = None
        self.n_in_shard = 0
        self.tokens_in_shard = 0
        self.hasher = None
        self.manifest = []

    def _open(self):
        path = os.path.join(self.out_dir, f"{self.prefix}_{self.index:03d}_train.bin")
        self.fh = open(path, "wb")
        self.path = path
        self.n_in_shard = 0
        self.tokens_in_shard = 0
        self.hasher = hashlib.blake2b(digest_size=8)

    def _close(self):
        if self.fh is None:
            return
        self.fh.close()
        meta = {
            "shard": self.index,
            "path": os.path.basename(self.path),
            "n_snippets": self.n_in_shard,
            "n_tokens": self.tokens_in_shard,
            "dtype": "uint8",
            "separator_token_id": self.sep_id,
            "blake2b_8": self.hasher.hexdigest(),
        }
        with open(self.path.replace(".bin", ".json"), "w") as f:
            json.dump(meta, f, indent=2)
        self.manifest.append(meta)
        if self.verbose:
            print(f"  {meta['path']}: {meta['n_snippets']} snippets, "
                  f"{meta['n_tokens']} tokens")
        self.fh = None
        self.index += 1

    def _write(self, blob, n_snippets):
        self.fh.write(blob)
        self.hasher.update(blob)
        self.n_in_shard += n_snippets
        self.tokens_in_shard += len(blob)

    def add(self, blob, n_snippets):
        """Append a batch, splitting it across as many shards as needed."""
        while n_snippets > 0:
            if self.fh is None:
                self._open()
            room = self.shard_size - self.n_in_shard
            if n_snippets <= room:
                self._write(blob, n_snippets)
                if self.n_in_shard >= self.shard_size:
                    self._close()
                return
            # Straddles a boundary: cut the blob after the `room`-th separator.
            cut, seen = -1, 0
            for i, b in enumerate(blob):
                if b == self.sep_id:
                    seen += 1
                    if seen == room:
                        cut = i + 1
                        break
            if cut < 0:
                raise RuntimeError(
                    f"could not find cut point: wanted separator #{room} but the "
                    f"batch holds {seen}"
                )
            self._write(blob[:cut], room)
            self._close()
            blob = blob[cut:]
            n_snippets -= room

    def finish(self):
        if self.fh is not None and self.n_in_shard > 0:
            self._close()
        elif self.fh is not None:
            self.fh.close()
            os.remove(self.path)
            self.fh = None
        return self.manifest


# ====================================================================
# Driver
# ====================================================================
def tokenize_file(input_path, out_dir, prefix, shard_size, num_processes,
                  total_hint=None):
    tok = TinypyTokenizer()
    sep_id = tok.encod_map[SEPARATOR]
    os.makedirs(out_dir, exist_ok=True)

    writer = ShardWriter(out_dir, prefix, shard_size, sep_id)
    n_snippets = 0
    n_tokens = 0

    with Pool(processes=num_processes, initializer=_init) as pool, \
         tqdm(total=total_hint, desc=f"tokenizing {os.path.basename(input_path)}",
              mininterval=1.0) as pbar:
        stream = batched(iter_snippets(input_path), BATCH)
        for result in pool.imap(_encode_batch, stream, chunksize=1):
            if isinstance(result, tuple) and result and result[0] == "ERROR":
                pool.terminate()
                sys.exit(f"\nTOKENIZER ERROR: {result[1]}")
            blob, ntok = result
            count = blob.count(bytes([sep_id]))
            writer.add(blob, count)
            n_snippets += count
            n_tokens += ntok
            pbar.update(count)

    manifest = writer.finish()
    summary = {
        "source": os.path.basename(input_path),
        "n_snippets": n_snippets,
        "n_tokens": n_tokens,
        "n_shards": len(manifest),
        "shard_size": shard_size,
        "vocab_size": tok.vocab_size,
        "separator_token_id": sep_id,
        "shards": manifest,
    }
    with open(os.path.join(out_dir, f"{prefix}_manifest.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  -> {len(manifest)} shards, {n_snippets} snippets, {n_tokens} tokens")
    return summary


def pct_token(p):
    return "%g" % p


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="single corpus .txt to tokenize")
    ap.add_argument("--pct", help="percentage label for --input (e.g. 0.5)")
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out-dir", default=None,
                    help="where the .bin shards go (default: --data-dir)")
    ap.add_argument("--train-tag", default="24M")
    ap.add_argument("--percentages", type=float, nargs="*",
                    default=[0.5, 1, 10, 20, 30, 40, 50, 60, 70, 80])
    ap.add_argument("--shard-size", type=int, default=1_000_000,
                    help="snippets per shard (default: 1000000)")
    ap.add_argument("--shard-tag", default="1M",
                    help="filename tag for the shard size (default: 1M)")
    ap.add_argument("--num-processes", type=int, default=64)
    ap.add_argument("--expect", type=int, default=None,
                    help="expected snippet count, for the progress bar only")
    args = ap.parse_args()

    out_dir = args.out_dir or args.data_dir

    if args.input:
        if not args.pct:
            sys.exit("--input requires --pct for the output filename")
        prefix = f"{args.shard_tag}_{args.pct}"
        tokenize_file(args.input, out_dir, prefix, args.shard_size,
                      args.num_processes, args.expect)
    else:
        for p in args.percentages:
            tok = pct_token(p)
            path = os.path.join(args.data_dir,
                                f"{args.train_tag}_{tok}_snippets_train.txt")
            if not os.path.exists(path):
                print(f"  skipping {tok}%: {path} not found")
                continue
            print(f"\n=== {tok}% ===")
            tokenize_file(path, out_dir, f"{args.shard_tag}_{tok}",
                          args.shard_size, args.num_processes, args.expect)

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()