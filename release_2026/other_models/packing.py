"""Tokenize a training JSONL once into a flat array of token ids for packed training.

Documents follow each other, each one ended by the EOS token, in source order. The
trainer cuts the array into blocks of max_len tokens and reads them in random order.
"""

import json
import os
from itertools import islice
from pathlib import Path

from .runtime import digest, read_jsonl, write_json

_TOKENIZER = None


def _load(name):
    global _TOKENIZER
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(name)


def _encode(codes):
    import numpy as np

    ids = _TOKENIZER(codes, add_special_tokens=False)["input_ids"]
    eos = _TOKENIZER.eos_token_id
    flat = [t for seq in ids for t in (*seq, eos)]
    return np.asarray(flat, dtype=np.uint32), len(codes)


def pack(data, tokenizer, out, workers=1, chunk=1000, limit=0):
    """Write tokens.bin, the tokenizer and manifest.json into out."""
    import multiprocessing

    import numpy as np
    from transformers import AutoTokenizer

    data, out = Path(data), Path(out)
    if (out / "manifest.json").exists():
        raise ValueError(f"{out} already holds packed data; choose a new folder")
    if workers < 1 or chunk < 1 or limit < 0:
        raise ValueError("workers and chunk must be positive, limit nonnegative")
    tok = AutoTokenizer.from_pretrained(tokenizer)
    if tok.eos_token_id is None:
        raise ValueError("Packing needs a tokenizer with an EOS token")
    dtype = np.uint16 if len(tok) <= 2**16 else np.uint32
    out.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out / "tokenizer")
    # Workers load the saved copy, so that every process uses the same files.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    def chunks():
        rows = read_jsonl(data)
        if limit:
            rows = islice(rows, limit)
        while True:
            codes = [row["code"] for row in islice(rows, chunk)]
            if not codes:
                return
            yield codes

    tokens = documents = 0
    partial = out / "tokens.bin.partial"
    with open(partial, "wb") as f:
        if workers == 1:
            _load(out / "tokenizer")
            results = map(_encode, chunks())
            pool = None
        else:
            pool = multiprocessing.get_context("spawn").Pool(
                workers, _load, (str(out / "tokenizer"),)
            )
            results = pool.imap(_encode, chunks())
        try:
            for ids, n in results:
                f.write(ids.astype(dtype).tobytes())
                tokens += len(ids)
                documents += n
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    if not tokens:
        raise ValueError("No documents to pack")
    partial.replace(out / "tokens.bin")
    manifest = dict(
        data=str(data.resolve()),
        data_sha256=digest(data),
        tokenizer=str(tokenizer),
        vocab_size=len(tok),
        eos_token_id=tok.eos_token_id,
        dtype=np.dtype(dtype).name,
        tokens=tokens,
        documents=documents,
        limit=limit,
    )
    write_json(out / "manifest.json", manifest)
    return manifest


class PackedTokens:
    """Blocks of a packed array; the last eval_blocks blocks are held out."""

    def __init__(self, folder, block, eval_blocks=0):
        import numpy as np

        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        self.tokens = np.memmap(
            self.folder / "tokens.bin", dtype=self.manifest["dtype"], mode="r"
        )
        if len(self.tokens) != self.manifest["tokens"]:
            raise ValueError("tokens.bin does not match its manifest")
        self.block = block
        blocks = len(self.tokens) // block
        if eval_blocks < 0 or blocks - eval_blocks < 1:
            raise ValueError("Packed data has too few blocks for training")
        self.train_blocks = blocks - eval_blocks
        self.eval_blocks = eval_blocks
        self._order = (None, None)

    def _block(self, index):
        start = index * self.block
        return self.tokens[start : start + self.block].astype("int64")

    def train_batch(self, position, size, seed):
        """Blocks position..position+size of the training stream, a new order each epoch."""
        import numpy as np

        rows = []
        for p in range(position, position + size):
            epoch, offset = divmod(p, self.train_blocks)
            if self._order[0] != epoch:
                rng = np.random.default_rng([seed, epoch])
                self._order = (epoch, rng.permutation(self.train_blocks))
            rows.append(self._block(int(self._order[1][offset])))
        return np.stack(rows)

    def eval_batches(self, size):
        import numpy as np

        first = self.train_blocks
        for start in range(first, first + self.eval_blocks, size):
            stop = min(start + size, first + self.eval_blocks)
            yield np.stack([self._block(i) for i in range(start, stop)])
