"""The three kinds of evaluation task (design §4.4), and the pieces they share.

    scores = generate_and_check(model, tok, ds, prompt_fn, check_fn, max_new_tokens=64)
    scores = predict_at_positions(model, tok, ds, positions_fn)
    scores = rank_candidates(model, tok, ds, candidates_fn, gold_fn=...)
    results.add("accuracy.csv", **scores.summary());  results.save("per_item.csv", scores.per_item)

Every helper takes `edits=[...]` (tinylm.models.hooks edits): the forward passes then run
through `hooks.run`, so "accuracy with these heads removed" needs no new code. Generation under
edits uses hooks.generate (KV cache, edits applied to the new positions); `cache=False` instead
reruns the whole sequence at every step (same tokens, slower).

Tokenizers: a TinyPy tokenizer (tinylm.data.tokenizers.TinyPyTokenizer) or any Hugging Face
tokenizer. `encode` returns token ids and character offsets for both, so spans of a record can be
mapped to token positions (`span_tokens`).

Batching matters for exact reproduction: a padded batch gives slightly different logits than an
unpadded one (we measured 1.6e-3 on the 19M GPT-BigCode). The helpers therefore batch the way
the originals did: sorted by length, longest first (`sort=True`), or in dataset order.
"""
import weakref
from dataclasses import dataclass, field

import pandas as pd
import torch

from ..data.tokenizers import TinyPyTokenizer
from ..models import hooks


# ============================================================================ scores
@dataclass
class Scores:
    """One row per scored item (`per_item`) plus aggregate metrics.

    `per_item` always has a boolean column `correct`; `accuracy`, `correct`, `n` are computed
    from it. Extra metrics (retention, soft accuracy ...) live in `metrics`.

        scores.accuracy, scores.correct, scores.n
        results.add("acc.csv", **scores.summary())
    """
    per_item: pd.DataFrame
    metrics: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.per_item)

    @property
    def correct(self):
        if "correct" not in self.per_item or self.per_item["correct"].isna().any():
            return None                           # e.g. rank_candidates without gold_fn
        return int(self.per_item["correct"].astype(bool).sum())

    @property
    def accuracy(self):
        return self.correct / self.n if self.n and self.correct is not None else None

    def summary(self):
        """{accuracy, correct, n, **metrics} for results.add."""
        return {"accuracy": self.accuracy, "correct": self.correct, "n": self.n, **self.metrics}

    def __getitem__(self, name):
        return self.summary()[name]


def make_scores(rows, columns=("correct",), **metrics):
    """Scores from a list of dicts (an empty list gives an empty table with `columns`)."""
    table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(columns))
    return Scores(table, metrics)


def retention(before, after, on, column="correct"):
    """Paired comparison of two runs on the same items (e.g. original vs renamed code).

    Items are matched on the columns `on`; only items present in both runs count.
    Returns the two denominators side by side (tiny_scale: ID vs RV):
        retention       k / n_before_correct   (k = correct before AND after)
        paired_accuracy k / n_paired           (shared denominator)
    plus n_paired, n_before_correct, k.

        r = retention(scores_orig, scores_renamed, on=["function", "occurrence_index"])
        r["retention"]
    """
    on = list(on)
    a = before.per_item if isinstance(before, Scores) else before
    b = after.per_item if isinstance(after, Scores) else after
    both = a[on + [column]].merge(b[on + [column]], on=on, suffixes=("_before", "_after"))
    was = both[column + "_before"].astype(bool)
    still = both[column + "_after"].astype(bool)
    k, n_before = int((was & still).sum()), int(was.sum())
    return {"retention": k / n_before if n_before else None,
            "paired_accuracy": k / len(both) if len(both) else None,
            "k": k, "n_before_correct": n_before, "n_paired": len(both)}


# ============================================================================ tokens
def is_tinypy(tokenizer):
    return isinstance(tokenizer, TinyPyTokenizer)


def encode(tokenizer, text, max_len=None, add_special_tokens=False):
    """Token ids and character offsets of `text`: (ids, [(start, end), ...]).

    TinyPy: offsets come from the tokenizer's regex (spaces are not tokens). Hugging Face: the
    fast tokenizer's offset mapping, truncated to `max_len` tokens when given.

        ids, offsets = encode(tok, "x = 1")
    """
    if is_tinypy(tokenizer):
        matches = list(tokenizer.regex.finditer(text))
        if max_len is not None:
            matches = matches[:max_len]
        return [tokenizer.ids[m.group()] for m in matches], [m.span() for m in matches]
    enc = tokenizer(text, truncation=max_len is not None, max_length=max_len,
                    return_offsets_mapping=True, add_special_tokens=add_special_tokens)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def pad_id(tokenizer):
    """Padding id: the tokenizer's, else its end-of-text id (as decmech.load_lm), else 0."""
    if tokenizer is None or is_tinypy(tokenizer):
        return 0
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0


def effective_starts(text, offsets):
    """Start of each token after its leading whitespace (a whitespace-only token gets its end).

    Byte-level BPE tokens often begin with a space (' x'); the name starts after it.
    Reproduces `es` in decmech.token_layout.
    """
    out = []
    for a, b in offsets:
        s = text[a:b]
        lead = len(s) - len(s.lstrip())
        out.append(a + lead if lead < len(s) else b)
    return out


def span_tokens(text, offsets, start, end, starts=None):
    """Token positions covering characters [start, end), and whether they line up with it.

    Returns (cover, aligned): cover = indices of the tokens that overlap the span (ignoring
    leading whitespace); aligned = the first token starts exactly at `start`, the last ends
    exactly at `end`, and the span is not cut by truncation. This is decmech.token_layout's
    `cover` and `name_ok`, the rule every identifier task of the October library uses.

        ids, offs = encode(tok, "y = x1 + 2")
        span_tokens("y = x1 + 2", offs, 4, 6)      # ([2], True) if ' x1' is one token
    """
    es = effective_starts(text, offsets) if starts is None else starts
    cover = [k for k, (a, b) in enumerate(offsets) if es[k] < end and b > start and b > es[k]]
    if not cover:
        return [], False
    straddle_in = es[cover[0]] != start
    straddle_out = offsets[cover[-1]][1] > end
    truncated = offsets[cover[-1]][1] < end
    return cover, not (straddle_in or straddle_out or truncated)


# ============================================================================ forward passes
def model_device(model, device=None):
    return torch.device(device) if device is not None else next(model.parameters()).device


def is_tinytracer(model):
    return getattr(model.config, "model_type", None) == "tinytracer"


def logits_of(model, input_ids, attention_mask=None, edits=()):
    """Logits of one batch, with edits applied through hooks.run when there are any."""
    inputs = {"input_ids": input_ids}
    if attention_mask is not None:
        inputs["attention_mask"] = attention_mask
    with torch.no_grad():
        if edits:
            return hooks.run(model, inputs, edits)
        return model(**inputs).logits


def batch_order(lengths, sort=True, min_length=1):
    """Indices to process: longest first (stable) when sort, else in order; shorter than
    `min_length` left out (the originals skip sequences with fewer than 2 tokens)."""
    keep = [i for i in range(len(lengths)) if lengths[i] >= min_length]
    if sort:
        keep = sorted(keep, key=lambda i: lengths[i], reverse=True)
    return keep


def teacher_forced(model, id_lists, batch_size=16, sort=True, edits=(), device=None,
                   pad=0, min_length=2):
    """Run every sequence teacher-forced; yield (index, logits (T, V) float32 on CPU).

    Right padding. Hugging Face models get an attention mask (as decmech.lm_argmax / seq_ll);
    TinyTracer gets none (as tiny_scale/repro/interp.tf_logits; the model is causal, so the
    padding never reaches real positions).

        for i, logits in teacher_forced(model, [ids1, ids2]):
            pred = logits.argmax(-1)
    """
    dev = model_device(model, device)
    order = batch_order([len(x) for x in id_lists], sort, min_length)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        T = max(len(id_lists[i]) for i in idx)
        inp = torch.full((len(idx), T), pad, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for j, i in enumerate(idx):
            inp[j, :len(id_lists[i])] = torch.tensor(id_lists[i])
            att[j, :len(id_lists[i])] = 1
        mask = None if is_tinytracer(model) else att.to(dev)
        logits = logits_of(model, inp.to(dev), mask, edits).float().cpu()
        for j, i in enumerate(idx):
            yield i, logits[j, :len(id_lists[i])]


# ============================================================================ generation
def greedy_generate(model, prompts, max_new_tokens, edits=(), device=None, pad=0,
                    select="argmax", cache=True, window=None, stop=None):
    """See _greedy_generate. max_new_tokens may also be a list, one budget per prompt: each
    sequence is then cut at its own budget (as if generated alone), and the TinyTracer loops
    stop a sequence once it has reached it."""
    if not isinstance(max_new_tokens, list):
        return _greedy_generate(model, prompts, max_new_tokens, edits, device, pad, select, cache,
                                window, stop)
    if len(max_new_tokens) != len(prompts):
        raise ValueError("one budget per prompt")
    out = _greedy_generate(model, prompts, max(max_new_tokens, default=0), edits, device, pad,
                           select, cache, window, stop, budgets=max_new_tokens)
    return [list(o)[:b] for o, b in zip(out, max_new_tokens)]


def _greedy_generate(model, prompts, max_new_tokens, edits=(), device=None, pad=0,
                     select="argmax", cache=True, window=None, stop=None, budgets=None):
    """Greedy continuation of each prompt (lists of ids), left-padded in one batch.

    Returns the generated ids of each prompt (always exactly max_new_tokens of them; cut them
    yourself at a stop token). Without edits: TinyTracer uses its KV-cached `generate_greedy`
    (= simple_arch.py `generate`), Hugging Face models use `model.generate(do_sample=False)`.
    With edits: hooks.generate (KV cache, edits applied at each step to the new positions), or
    with cache=False every step reruns the whole sequence through hooks.run (same tokens).
    select="softmax_max" picks torch.max(softmax(logits)) instead of argmax(logits), exactly
    as simple_arch.py does (they differ only when two probabilities round to the same value).
    window: attend only to the last `window` positions (hooks.generate's sliding window, = the
    KV-cache truncation of Aziz's eval_harness); a sequence that never exceeds it is unchanged.
    stop: a token id after which a sequence does not matter to the caller. A TinyTracer without
    edits then ends the batch once every sequence has produced it, so the lists can be shorter
    than max_new_tokens; up to the stop token they are the same. A stop token that comes first
    does not count: simple_arch.py cuts at " \\n\\n", so not at the start. Other paths ignore it.
    stop may also be a function of the ids generated so far (a list) that returns True once the
    rest of the sequence does not matter (e.g. its decoded text holds a blank line); the TinyTracer
    loops call it every 64 steps, the first token included.

        new = greedy_generate(model, [[1, 2, 3]], 10)
    """
    dev = model_device(model, device)
    if not edits and is_tinytracer(model) and getattr(model.config, "position", None) in ("ape", "rope", "rpb"):
        # RoPE / RPB as well: the original ROPE_CL and RPB_CL optimus_eval.py generate() use the same window
        return _ape_window_loop(model, prompts, max_new_tokens, dev, select, stop, budgets)
    if window is not None and cache:
        ids, mask = _left_pad(prompts, pad, dev)
        out = hooks.generate(model, {"input_ids": ids, "attention_mask": mask}, max_new_tokens,
                             edits, window=window, pick=lambda logits: _pick(logits, select).view(-1))
        return out[:, ids.shape[1]:].tolist()
    if not edits and select == "argmax":
        if is_tinytracer(model) and stop is None and budgets is None:
            out = model.generate_greedy([torch.tensor(p) for p in prompts], max_new_tokens)
            return [o[len(p):].tolist() for o, p in zip(out, prompts)]
        if is_tinytracer(model):
            return _tinytracer_cached_loop(model, prompts, max_new_tokens, dev, select, stop, budgets)
        ids, mask = _left_pad(prompts, pad, dev)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                 do_sample=False, num_beams=1, pad_token_id=pad)
        return [row[ids.shape[1]:].tolist() for row in out]
    if not edits and is_tinytracer(model):
        return _tinytracer_cached_loop(model, prompts, max_new_tokens, dev, select, stop, budgets)
    if edits and cache:
        ids, mask = _left_pad(prompts, pad, dev)
        out = hooks.generate(model, {"input_ids": ids, "attention_mask": mask}, max_new_tokens,
                             edits, pick=lambda logits: _pick(logits, select).view(-1))
        return out[:, ids.shape[1]:].tolist()
    return _hooked_loop(model, prompts, max_new_tokens, edits, dev, pad, select)


def _pick(logits, select):
    if select == "softmax_max":
        return torch.max(torch.softmax(logits, dim=-1), dim=1, keepdim=True)[1]
    return logits.argmax(dim=-1, keepdim=True)


def _left_pad(prompts, pad, dev):
    L = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p)
        mask[i, L - len(p):] = 1
    return ids.to(dev), mask.to(dev)


def _tinytracer_cached_loop(model, prompts, max_new_tokens, dev, select, stop=None, budgets=None,
                            check_every=64):
    """TinyTracer.generate_greedy with a different token choice (see greedy_generate). With `stop`
    or per-sequence `budgets`, every `check_every` steps: a sequence is done once it has produced
    the stop token or reached its budget; end when all are done, and once at least half of them
    are, drop those from the batch (and its KV cache) and go on with the others."""
    ids, mask = _left_pad(prompts, 0, dev)
    mask = mask.float()
    texts, rows = [[] for _ in prompts], list(range(len(prompts)))      # rows: still in the batch
    done = torch.zeros(len(prompts), dtype=torch.bool, device=dev)
    with torch.no_grad():
        out = model(ids, attention_mask=mask)
        logits, past, new = out.logits[:, -1, :], out.past_key_values, []
        del out
        for step in range(1, max_new_tokens + 1):
            token = _pick(logits, select)
            new.append(token)
            if (stop is not None or budgets is not None) and step % check_every == 0:
                block, new = torch.cat(new, dim=1), []
                for row, ids_ in zip(rows, block.tolist()):
                    texts[row] += ids_
                if callable(stop):
                    done = done | torch.tensor([stop(texts[r]) for r in rows], device=dev)
                elif stop is not None:
                    hit = block == stop
                    if step == check_every:
                        hit[:, 0] = False          # as the first token it does not count (see stop)
                    done = done | hit.any(dim=1)
                if budgets is not None:
                    done = done | torch.tensor([step >= budgets[r] for r in rows], device=dev)
                finished = int(done.sum())
                if finished == len(rows):
                    break
                if 2 * finished >= len(rows):
                    keep = (~done).nonzero().view(-1)
                    rows = [rows[i] for i in keep.tolist()]
                    token, mask, done = token[keep], mask[keep], done[keep]
                    past = [(k[keep], v[keep]) for k, v in past]
            mask = torch.cat((mask, torch.ones((len(rows), 1), device=dev)), dim=1)
            out = model(token, attention_mask=mask, past_key_values=past)
            logits, past = out.logits[:, -1, :], out.past_key_values
            del out
    if new:
        for row, ids_ in zip(rows, torch.cat(new, dim=1).tolist()):
            texts[row] += ids_
    return texts


def _ape_window_loop(model, prompts, max_new_tokens, dev, select, stop=None, budgets=None):
    """Greedy decoding of an APE TinyTracer as Ibrahim's optimus_eval.py `generate` (RQ1 exp4
    APE_CL): no KV cache; each step runs a right-padded block_size window holding the last
    <= block_size tokens of each sequence (real tokens at positions 0..n-1, so the learned
    absolute positions match training), and reads the logits at the last real token. With `stop`,
    a sequence leaves the batch when it has produced it. Left
    padding or a KV cache would shift the absolute positions or run past the position table."""
    block = model.config.block_size
    seqs = [list(p) for p in prompts]
    new, rows = [[] for _ in prompts], list(range(len(prompts)))
    with torch.no_grad():
        for step in range(max_new_tokens):
            if not rows:
                break
            windows = [seqs[r][-block:] for r in rows]
            ids = torch.zeros((len(rows), max(len(w) for w in windows)), dtype=torch.long)
            for i, w in enumerate(windows):
                ids[i, :len(w)] = torch.tensor(w)
            logits = model(ids.to(dev)).logits
            last = torch.tensor([len(w) - 1 for w in windows], device=dev)
            token = _pick(logits[torch.arange(len(rows), device=dev), last], select).view(-1).tolist()
            for r, t in zip(rows, token):
                seqs[r].append(t)
                new[r].append(t)
            if callable(stop):
                if (step + 1) % 64 == 0:
                    rows = [r for r in rows if not stop(new[r])]
            elif stop is not None and step > 0 and stop in token:
                rows = [r for r, t in zip(rows, token) if t != stop]
            if budgets is not None:
                rows = [r for r in rows if len(new[r]) < budgets[r]]
    return new


def _hooked_loop(model, prompts, max_new_tokens, edits, dev, pad, select):
    """Greedy decoding without a cache, every forward through hooks.run (edits applied)."""
    ids, mask = _left_pad(prompts, pad, dev)
    tiny = is_tinytracer(model)
    start = ids.shape[1]
    for _ in range(max_new_tokens):
        inputs = {"input_ids": ids, "attention_mask": mask.float() if tiny else mask}
        if not tiny:   # positions count real tokens only, as model.generate does
            inputs["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            logits = hooks.run(model, inputs, edits) if edits else model(**inputs).logits
        token = _pick(logits[:, -1, :].float(), select)
        ids = torch.cat((ids, token), dim=1)
        mask = torch.cat((mask, torch.ones_like(token)), dim=1)
    return ids[:, start:].tolist()


# ============================================================================ the three kinds
def generate_and_check(model, tokenizer, dataset, prompt_fn, check_fn, max_new_tokens,
                       greedy=True, edits=(), batch_size=64, device=None, sort_key=None,
                       generator=None, cache=True):
    """Generate a completion for every record and let `check_fn` judge it.

    prompt_fn(record) -> prompt text.
    check_fn(record, completion) -> bool, or a dict of columns that includes "correct".
        `completion` is what the generator returns: by default the list of generated ids.
    max_new_tokens: an int, or a function(list of records in the batch) -> int.
    sort_key: when given, records are processed longest first by this key (stable), in batches
        of `batch_size` (simple_arch.py and eval_checkpoint.py sort by reference length).
    generator(model, tokenizer, prompts, max_new_tokens, edits, device) -> completions; the
        default is greedy_generate on the encoded prompts.
    cache: with edits, the default generator decodes with a KV cache (hooks.generate); False
        reruns the whole sequence at every step (the same tokens; kept as a reference path).
    Only greedy decoding is implemented (`greedy=False` raises).

        def check(rec, ids): return tok.decode(ids).startswith(rec.target)
        scores = generate_and_check(model, tok, ds, lambda r: r.code, check, 40)
    """
    if not greedy:
        raise NotImplementedError("only greedy decoding is implemented")
    records = list(dataset)
    order = list(range(len(records)))
    if sort_key is not None:
        order = sorted(order, key=lambda i: sort_key(records[i]), reverse=True)
    generator = generator or (lambda *args: _default_generator(*args, cache=cache))
    rows, step = [], batch_size or max(1, len(order))
    for s in range(0, len(order), step):
        idx = order[s:s + step]
        batch = [records[i] for i in idx]
        n_new = max_new_tokens(batch) if callable(max_new_tokens) else max_new_tokens
        completions = generator(model, tokenizer, [prompt_fn(r) for r in batch], n_new,
                                edits, device)
        for i, record, completion in zip(idx, batch, completions):
            outcome = check_fn(record, completion)
            outcome = outcome if isinstance(outcome, dict) else {"correct": bool(outcome)}
            rows.append({"index": i, **_ids(record), **outcome})
    rows.sort(key=lambda r: r["index"])
    return make_scores(rows)


_TOO_BIG = weakref.WeakKeyDictionary()         # model -> {"size": smallest batch size that did not fit}


def split_when_out_of_memory(generator, label="generate"):
    """`generator` (as generate_and_check takes it) that splits a batch which does not fit on the
    GPU in two halves, recursively, each generated with the batch's max_new_tokens; batches that
    fit are not touched. Completions come back in the prompts' order; one prompt that does not
    fit still raises.

    A long batch can run for an hour before the memory ends. So the smallest size that failed is
    remembered for the model (size = prompts x (longest prompt + max_new_tokens), which the KV
    cache grows with), and a batch at least that big is split at once, without trying it."""
    unkeyed = {}

    def run(model, tokenizer, prompts, max_new_tokens, edits, device):
        try:
            limit = _TOO_BIG.setdefault(model, {})
        except TypeError:                  # not a model object (e.g. None): remember in this wrapper
            limit = unkeyed
        budget = max(max_new_tokens) if isinstance(max_new_tokens, list) else max_new_tokens
        size = len(prompts) * (max((len(p) for p in prompts), default=0) + budget)
        if len(prompts) <= 1 or size < limit.get("size", float("inf")):
            try:
                return list(generator(model, tokenizer, prompts, max_new_tokens, edits, device))
            except torch.OutOfMemoryError:
                if len(prompts) <= 1:
                    raise
            torch.cuda.empty_cache()       # outside the except, so the failed batch is freed
            limit["size"] = size
            print(f"[{label}] CUDA out of memory: {len(prompts)} prompts do not fit, splitting "
                  f"batches of this size (prompts x length >= {size}) from now on", flush=True)
        half = len(prompts) // 2
        first, second = ((max_new_tokens[:half], max_new_tokens[half:]) if isinstance(max_new_tokens, list)
                         else (max_new_tokens, max_new_tokens))
        return (run(model, tokenizer, prompts[:half], first, edits, device)
                + run(model, tokenizer, prompts[half:], second, edits, device))
    return run


def _default_generator(model, tokenizer, prompts, max_new_tokens, edits, device, cache=True):
    ids = [encode(tokenizer, p)[0] for p in prompts]
    return greedy_generate(model, ids, max_new_tokens, edits, device, pad_id(tokenizer),
                           cache=cache)


def _ids(record):
    """Identifying meta fields copied into per-item rows."""
    keep = ("id", "index", "function", "view", "task_id")
    return {("record_" + k if k == "index" else k): v for k, v in record.meta.items() if k in keep}


def predict_at_positions(model, tokenizer, dataset, positions_fn, edits=(), batch_size=16,
                         device=None, max_len=None, text_fn=None, sort=True,
                         add_special_tokens=False):
    """Teacher-forced: is the model's argmax right at chosen token positions?

    positions_fn(record, ids, offsets) -> list of groups, each a dict with "positions" (token
    indices k >= 1; the prediction for token k is read at k - 1) plus any identifying columns.
    A group is correct when every one of its positions is predicted exactly (e.g. every piece
    of an identifier). One row per group: its columns + correct, n_positions, n_ok.
    text_fn(record) -> the text to run (default record.code). Batching: longest first when
    sort (decmech.lm_argmax), right padding.

        def name_tokens(rec, ids, offs):
            return [{"span": i, "positions": span_tokens(rec.code, offs, s.start, s.end)[0]}
                    for i, s in enumerate(rec.spans_of("variable")) if s.occurrence > 0]
        scores = predict_at_positions(model, tok, ds, name_tokens)
    """
    records = list(dataset)
    text_fn = text_fn or (lambda r: r.code)
    encoded = [encode(tokenizer, text_fn(r), max_len, add_special_tokens) for r in records]
    preds = {i: lg.argmax(-1).tolist() for i, lg in teacher_forced(
        model, [e[0] for e in encoded], batch_size, sort, edits, device, pad_id(tokenizer))}
    rows = []
    for i, (record, (ids, offsets)) in enumerate(zip(records, encoded)):
        pred = preds.get(i, [])
        for group in positions_fn(record, ids, offsets):
            positions = list(group["positions"])
            ok = [k >= 1 and k - 1 < len(pred) and pred[k - 1] == ids[k] for k in positions]
            rows.append({"index": i, **_ids(record),
                         **{k: v for k, v in group.items() if k != "positions"},
                         "correct": bool(ok) and all(ok), "n_positions": len(ok),
                         "n_ok": sum(ok)})
    return make_scores(rows)


@dataclass
class Candidate:
    """One alternative: score the tokens of `text` that start at or after character
    `prefix_len` (0 = the whole text; its first token has no prediction and is not scored)."""
    text: str
    label: object = None
    prefix_len: int = 0


def token_logprobs(model, tokenizer, texts, prefix_lens=None, edits=(), batch_size=16,
                   device=None, max_len=None, add_special_tokens=False):
    """Log-probability (float32) of every scored token of every text: a list of 1-D tensors.

    Texts shorter than two tokens get None. Batching: longest first, right padding, as
    decmech.seq_ll. Reproduces seq_ll's numbers exactly: log_softmax of float32 logits,
    gathered at the next token.
    """
    prefix_lens = prefix_lens or [0] * len(texts)
    encoded = [encode(tokenizer, t, max_len, add_special_tokens) for t in texts]
    out = [None] * len(texts)
    for i, logits in teacher_forced(model, [e[0] for e in encoded], batch_size, True, edits,
                                    device, pad_id(tokenizer)):
        ids, offsets = encoded[i]
        first = next((k for k, (a, _) in enumerate(offsets) if a >= prefix_lens[i] and k >= 1),
                     None)
        if first is None:
            continue
        lp = logits.log_softmax(-1)
        target = torch.tensor(ids[first:])
        out[i] = lp[torch.arange(first - 1, len(ids) - 1), target]
    return out


def sum_logprob(lp):
    """Sum of token log-probabilities, as decmech.seq_ll sums them (float32 torch sum)."""
    return float(lp.sum().item())


def mean_logprob(lp):
    """Length-normalised log-likelihood, exactly decmech.seq_ll: float32 sum / n."""
    return float(lp.sum().item() / len(lp))


SCORES = {"sum_logprob": sum_logprob, "mean_logprob": mean_logprob}
MISSING_SCORE = -1e9            # decmech.seq_ll's score for a text with fewer than 2 tokens


def best_candidate(values, tolerance=1e-12):
    """(index of the best value, number of values tied with it), scanning in order exactly as
    decmech.vmloc_score: a later value wins only if larger by more than `tolerance`."""
    best, ties = None, 0
    for k, v in enumerate(values):
        if best is None or v > values[best] + tolerance:
            best, ties = k, 1
        elif abs(v - values[best]) <= tolerance:
            ties += 1
    return best, ties


def rank_candidates(model, tokenizer, dataset, candidates_fn, score="sum_logprob", gold_fn=None,
                    edits=(), batch_size=16, device=None, max_len=None,
                    add_special_tokens=False, tolerance=1e-12):
    """Pick among candidate texts by their likelihood under the model.

    candidates_fn(record) -> list of Candidate. score: "sum_logprob", "mean_logprob" or a
    function(1-D tensor of token log-probs) -> float. gold_fn(record, candidates) -> index of
    the right candidate; correct = the best candidate is the gold one AND it is not tied (ties
    count as wrong, as in decmech.vmloc_score and varmisuse.run_model). All candidate texts of
    all records are scored together, longest first, as decmech.seq_ll does.
    One row per record: prediction (index), prediction_label, ties, n_candidates, scores, correct.

        cands = lambda r: [Candidate(r.code), Candidate(r.meta["corrupted"])]
        scores = rank_candidates(model, tok, ds, cands, "mean_logprob", gold_fn=lambda r, c: 0)
    """
    reduce = SCORES[score] if isinstance(score, str) else score
    records = list(dataset)
    per_record = [candidates_fn(r) for r in records]
    flat = [c for cands in per_record for c in cands]
    lps = token_logprobs(model, tokenizer, [c.text for c in flat], [c.prefix_len for c in flat],
                         edits, batch_size, device, max_len, add_special_tokens)
    values = [MISSING_SCORE if lp is None else reduce(lp) for lp in lps]
    rows, pos = [], 0
    for i, (record, cands) in enumerate(zip(records, per_record)):
        vals = values[pos:pos + len(cands)]
        pos += len(cands)
        best, ties = best_candidate(vals, tolerance)
        row = {"index": i, **_ids(record), "prediction": best, "ties": ties,
               "prediction_label": None if best is None else cands[best].label,
               "n_candidates": len(cands), "scores": vals}
        if gold_fn is not None:
            row["gold"] = gold_fn(record, cands)
            row["correct"] = best is not None and ties == 1 and best == row["gold"]
        rows.append(row)
    return make_scores(rows)
