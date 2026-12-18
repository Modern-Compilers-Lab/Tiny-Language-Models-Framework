"""Token streams: the packed training data, and the batches a recipe reads from them.

A token stream is a folder:
    tokens.bin    every document's token ids, one after another (numpy memmap)
    mask.bin      optional, uint8, aligned with tokens.bin: 1 = this token is a prediction target
                  (counts in the loss), 0 = it is not
    header.json   {"dtype", "vocab_size", "num_tokens", "has_mask", "eos_token_id", "documents"}

    stream = pack(texts, tokenizer, "store/tokens/plain")       # write once
    stream = TokenStream("store/tokens/plain")                  # open
    stream = TokenStream("work/data_p1/train.bin")              # a legacy raw file (TinyPy:
                                                                # dtype from vocab_size.txt)

A stream is cut into blocks of context+1 tokens that overlap by one token: block b holds tokens
[b * context, (b + 1) * context]; the input is its first `context` tokens and the targets its
last `context` (every source does this). The mask of block b is the mask of its targets.

`Batches` decides which blocks each step reads, from the recipe alone, so the same recipe gives
the same batches and a resumed run reads the same remaining batches:
    permutation    epoch 0 reads blocks in np.random.default_rng(order_seed).permutation order
                   (R3, StarCoder trainers), epoch e > 0 in default_rng([order_seed, e]).
    random_offset  each micro-batch reads `micro_batch` consecutive blocks starting at a random
                   token offset from random.Random(order_seed) (TinyPy trainers).
    sequential     blocks in order (Aziz's trainer).
Replay: round(replay_share * batch) sequences of EVERY step come from the "replay" stream (own
order, seed replay_order_seed); the step's main and replay sequences are then shuffled together
with default_rng(order_seed * 100003 + step) (r3f_cpt_train2.py:158-161).
Under DDP, process r of W takes the r-th contiguous share of the main and of the replay rows of
the step, so the global batch is the same for any number of processes.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def _dtype_for(vocab_size):
    if vocab_size <= 256:
        return np.uint8
    return np.uint16 if vocab_size <= 65536 else np.uint32


class TokenStream:
    """A packed token file (+ optional mask channel), read through numpy memmaps.

    path        a stream folder (with header.json) or a raw .bin file
    dtype       for a raw file: numpy dtype name; default from a vocab_size.txt next to the file
                (TinyPy layout: uint8 up to 256 tokens, else uint16), else uint32 (R3)
    mask        for a raw file: path of a uint8 mask file aligned with it (1 = target)

    Example:
        s = TokenStream("work/data_p1/train.bin")
        s.num_tokens, s.vocab_size, s.has_mask
    """

    def __init__(self, path, dtype=None, mask=None):
        self._args = (str(path), dtype, None if mask is None else str(mask))
        self.path = Path(path)
        if self.path.is_dir():
            self.header = json.loads((self.path / "header.json").read_text())
            token_file = self.path / "tokens.bin"
            mask_file = self.path / "mask.bin" if self.header.get("has_mask") else None
            dtype = self.header["dtype"]
        else:
            token_file, mask_file = self.path, Path(mask) if mask else None
            vocab_file = self.path.with_name("vocab_size.txt")
            vocab = int(vocab_file.read_text()) if vocab_file.exists() else None
            if dtype is None:
                dtype = np.dtype(_dtype_for(vocab)).name if vocab else "uint32"
            self.header = dict(dtype=dtype, vocab_size=vocab, has_mask=mask_file is not None)
        self.tokens = np.memmap(token_file, dtype=dtype, mode="r")
        self.mask = np.memmap(mask_file, dtype=np.uint8, mode="r") if mask_file else None
        if self.mask is not None and len(self.mask) != len(self.tokens):
            raise ValueError(f"mask length {len(self.mask)} != tokens length {len(self.tokens)}")
        self.header["num_tokens"] = len(self.tokens)

    def __reduce__(self):
        """Pickled as its arguments (re-opened memmaps), not as the token data: the processes
        `train` starts for several GPUs each open the same files."""
        return (TokenStream, self._args)

    @property
    def num_tokens(self):
        return len(self.tokens)

    @property
    def vocab_size(self):
        return self.header.get("vocab_size")

    @property
    def has_mask(self):
        return self.mask is not None

    @property
    def store_key(self):
        """Identifies the stream in store keys: its location and size."""
        return f"{self.path.resolve()}:{self.num_tokens}"

    def num_blocks(self, context):
        return (self.num_tokens - 1) // context

    def rows(self, starts, context):
        """Token rows of context+1 tokens starting at `starts` -> (ids int64, target mask or None)."""
        idx = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(context + 1)[None, :]
        ids = np.asarray(self.tokens[idx], dtype=np.int64)
        mask = None if self.mask is None else np.asarray(self.mask[idx[:, 1:]], dtype=np.uint8)
        return ids, mask

    def __repr__(self):
        return f"TokenStream({str(self.path)!r}, tokens={self.num_tokens:,}, mask={self.has_mask})"


def pack(items, tokenizer, out, eos_token_id="auto", vocab_size=None):
    """Tokenize documents into a token stream folder and return it.

    items         iterable of documents, each a string, a list of token ids, or a dict
                  {"ids": [...], "mask": [...]} whose mask (1 = target) travels with the tokens
    tokenizer     anything with .encode(text) (TinyPy or Hugging Face tokenizers); special tokens
                  are not added. May be None when every item is already token ids.
    eos_token_id  appended after every document (as a target); "auto" = the tokenizer's
                  eos_token_id if it has one; None = nothing appended
    vocab_size    default: len(tokenizer) or tokenizer.vocab_size

    Example:
        s = pack(["x=1\\n", "y=2\\n"], tinypy(), out="store/tokens/demo", eos_token_id=None)
        s = pack([{"ids": [5, 6, 7], "mask": [0, 1, 1]}], None, out="m", vocab_size=52)
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if eos_token_id == "auto":
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if vocab_size is None:
        try:
            vocab_size = len(tokenizer)
        except TypeError:
            vocab_size = tokenizer.vocab_size
    dtype = _dtype_for(vocab_size)

    def encode(text):
        try:
            return tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            return tokenizer.encode(text)

    n_tokens = documents = 0
    any_masked = False
    with open(out / "tokens.bin.partial", "wb") as ft, open(out / "mask.bin.partial", "wb") as fm:
        for item in items:
            if isinstance(item, str):
                ids, mask = list(encode(item)), None
            elif isinstance(item, dict):
                ids, mask = list(item["ids"]), item.get("mask")
            else:
                ids, mask = list(item), None
            mask = [1] * len(ids) if mask is None else [int(m) for m in mask]
            if len(mask) != len(ids):
                raise ValueError("a document's mask must have one value per token")
            if eos_token_id is not None:
                ids, mask = ids + [eos_token_id], mask + [1]
            if ids and max(ids) >= vocab_size:
                raise ValueError(f"token id {max(ids)} >= vocab_size {vocab_size}")
            any_masked = any_masked or 0 in mask
            ft.write(np.asarray(ids, dtype=dtype).tobytes())
            fm.write(np.asarray(mask, dtype=np.uint8).tobytes())
            n_tokens += len(ids)
            documents += 1
    os.replace(out / "tokens.bin.partial", out / "tokens.bin")
    if any_masked:
        os.replace(out / "mask.bin.partial", out / "mask.bin")
    else:
        os.remove(out / "mask.bin.partial")
    header = dict(dtype=np.dtype(dtype).name, vocab_size=vocab_size, num_tokens=n_tokens,
                  has_mask=any_masked, eos_token_id=eos_token_id, documents=documents,
                  mask_meaning="1 = the token is a prediction target (counts in the loss)")
    (out / "header.json").write_text(json.dumps(header, indent=2) + "\n")
    return TokenStream(out)


_PACK_TASK = None          # (tokenizer, eos_token_id, vocab_size, dtype, texts) for forked workers


def _encode_text(tokenizer, text):
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def _encode_range(bounds):
    tokenizer, eos_token_id, vocab_size, dtype, texts = _PACK_TASK
    parts, n_tokens = [], 0
    for i in range(*bounds):
        ids = list(_encode_text(tokenizer, texts[i]))
        if eos_token_id is not None:
            ids = ids + [eos_token_id]
        if ids and max(ids) >= vocab_size:
            raise ValueError(f"token id {max(ids)} >= vocab_size {vocab_size}")
        parts.append(np.asarray(ids, dtype=dtype).tobytes())
        n_tokens += len(ids)
    return b"".join(parts), n_tokens


class PackWriter:
    """pack() for text documents that arrive in chunks: the same tokens.bin and header.json as
    pack(all_texts, ...) (no mask file, since text documents are all targets), written chunk by
    chunk, with each chunk tokenized in forked processes (results kept in order). For data too
    large to hold as one list (data_scaling_300m).

        w = PackWriter("store/tokens/x", tok, eos_token_id=None, vocab_size=52)
        for chunk in chunks: w.add(chunk)          # lists of str, in order
        stream = w.close()
    """

    def __init__(self, out, tokenizer, eos_token_id="auto", vocab_size=None, processes=None,
                 piece=2_000):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if eos_token_id == "auto":
            eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if vocab_size is None:
            try:
                vocab_size = len(tokenizer)
            except TypeError:
                vocab_size = tokenizer.vocab_size
        self.tokenizer, self.eos_token_id, self.vocab_size = tokenizer, eos_token_id, vocab_size
        self.dtype = _dtype_for(vocab_size)
        self.processes = processes or min(32, os.cpu_count() or 1)
        self.piece = piece
        self.n_tokens = self.documents = 0
        self._file = open(self.out / "tokens.bin.partial", "wb")

    def add(self, texts):
        global _PACK_TASK
        texts = list(texts)
        if not texts:
            return
        bounds = [(b, min(b + self.piece, len(texts))) for b in range(0, len(texts), self.piece)]
        _PACK_TASK = (self.tokenizer, self.eos_token_id, self.vocab_size, self.dtype, texts)
        try:
            if self.processes <= 1 or len(bounds) == 1:
                results = map(_encode_range, bounds)
                self._write(results)
            else:
                import multiprocessing
                with multiprocessing.get_context("fork").Pool(min(self.processes, len(bounds))) as pool:
                    self._write(pool.imap(_encode_range, bounds))
        finally:
            _PACK_TASK = None
        self.documents += len(texts)

    def _write(self, results):
        for data, n in results:
            self._file.write(data)
            self.n_tokens += n

    def close(self):
        self._file.close()
        os.replace(self.out / "tokens.bin.partial", self.out / "tokens.bin")
        header = dict(dtype=np.dtype(self.dtype).name, vocab_size=self.vocab_size,
                      num_tokens=self.n_tokens, has_mask=False, eos_token_id=self.eos_token_id,
                      documents=self.documents,
                      mask_meaning="1 = the token is a prediction target (counts in the loss)")
        (self.out / "header.json").write_text(json.dumps(header, indent=2) + "\n")
        return TokenStream(self.out)


class _Order:
    """Block order of one stream: position p -> block index (new permutation per epoch)."""

    def __init__(self, n_blocks, seed, shuffle):
        self.n, self.seed, self.shuffle = n_blocks, seed, shuffle
        self._epoch, self._perm = None, None

    def blocks(self, start, count):
        out = np.empty(count, dtype=np.int64)
        for i, p in enumerate(range(start, start + count)):
            epoch, offset = divmod(p, self.n)
            if not self.shuffle:
                out[i] = offset
                continue
            if self._epoch != epoch:
                rng = np.random.default_rng(self.seed if epoch == 0 else [self.seed, epoch])
                self._epoch, self._perm = epoch, rng.permutation(self.n)
            out[i] = self._perm[offset]
        return out


class Batches:
    """The micro-batches each optimiser step reads, for one process.

        batches = Batches(recipe, {"main": stream, "replay": other}, world=1, rank=0)
        for x, y in batches.step(0): ...      # y = targets, -100 where the mask is 0

    Only random_offset sampling has state (its random generator); state() / load_state() save
    and restore it so a resumed run continues the same sequence.
    """

    def __init__(self, recipe, streams, world=1, rank=0):
        self.recipe, self.world, self.rank = recipe, world, rank
        self.main, self.replay = streams["main"], streams.get("replay")
        B, T = recipe.batch, recipe.context
        self.n_replay = recipe.replay_sequences
        self.n_main = B - self.n_replay
        if self.n_replay and self.replay is None:
            raise ValueError("the recipe has a replay share but no 'replay' stream was given")
        if self.n_main % world or self.n_replay % world:
            raise ValueError(f"main ({self.n_main}) and replay ({self.n_replay}) sequences per "
                             f"step must divide by the number of processes ({world})")
        self.per_rank = B // world
        self.micro = recipe.micro_batch or self.per_rank
        if self.per_rank % self.micro:
            raise ValueError(f"per-process batch {self.per_rank} is not a multiple of "
                             f"micro_batch {self.micro}")
        self.accum = self.per_rank // self.micro
        self.order_seed = recipe.seed if recipe.order_seed is None else recipe.order_seed
        shuffle = recipe.sampling == "permutation"
        self._main_order = _Order(self.main.num_blocks(T), self.order_seed, shuffle)
        if self.replay is not None and self.n_replay:
            rseed = (self.order_seed + 7 if recipe.replay_order_seed is None
                     else recipe.replay_order_seed)
            self._replay_order = _Order(self.replay.num_blocks(T), rseed, shuffle)
        self._rng = random.Random(self.order_seed)       # random_offset only

    def state(self):
        return {"random_offset_rng": self._rng.getstate()}

    def load_state(self, state):
        self._rng.setstate(state["random_offset_rng"])

    def _to_tensors(self, ids, mask):
        x = torch.from_numpy(ids[:, :-1].copy())
        y = torch.from_numpy(ids[:, 1:].copy())
        if mask is not None and self.recipe.loss_mask:
            y[torch.from_numpy(mask) == 0] = -100
        return x, y

    def step(self, step):
        """List of (inputs, targets) micro-batches of this process for 0-based `step`."""
        T = self.recipe.context
        if self.recipe.sampling == "random_offset":
            # One offset per micro-batch, drawn for the whole global step in order, so W
            # processes x A micro-batches read what one process with W*A micro-batches reads.
            span = self.micro * T
            offsets = [self._rng.randint(0, self.main.num_tokens - span - 1)
                       for _ in range(self.world * self.accum)]
            mine = offsets[self.rank * self.accum:(self.rank + 1) * self.accum]
            return [self._to_tensors(*self.main.rows(o + T * np.arange(self.micro), T))
                    for o in mine]
        pm, pr = self.n_main // self.world, self.n_replay // self.world
        rows = [(self.main, b) for b in
                self._main_order.blocks(step * self.n_main + self.rank * pm, pm)]
        if pr:
            rows += [(self.replay, b) for b in
                     self._replay_order.blocks(step * self.n_replay + self.rank * pr, pr)]
            mix = np.random.default_rng(self.order_seed * 100003 + step).permutation(len(rows))
            rows = [rows[i] for i in mix]
        out = []
        for m in range(self.accum):
            chunk = rows[m * self.micro:(m + 1) * self.micro]
            parts = [stream.rows([b * T], T) for stream, b in chunk]
            ids = np.concatenate([p[0] for p in parts])
            masks = [p[1] if p[1] is not None else np.ones((1, T), np.uint8) for p in parts]
            has_mask = any(p[1] is not None for p in parts)
            out.append(self._to_tensors(ids, np.concatenate(masks) if has_mask else None))
        return out

    def is_replay(self, step):
        """For tests: for each of this process's rows of `step`, True if it is a replay row."""
        pm, pr = self.n_main // self.world, self.n_replay // self.world
        flags = [False] * pm + [True] * pr
        if pr:
            mix = np.random.default_rng(self.order_seed * 100003 + step).permutation(len(flags))
            flags = [flags[i] for i in mix]
        return flags
