"""Positions: from the spans of a record to token positions, and probes built from them
(design §4.5.3).

A record's spans are character ranges; a model sees tokens. `tokenize` encodes a record and
keeps every token's character range, so any span maps to its tokens:

    t = tokenize(record, tokenizer)                    # TinyPy tokenizer or any HF fast one
    positions(t, "variable", id=0, at="first_token")   # first token of every occurrence of var 0
    positions(t, "variable", at="before")              # the positions that PREDICT a name

Paired views (a record and its renamed copy) line up by span identity (kind, id, occurrence):

    p = pair(record, renamed, tokenizer)
    p.matches[0]                                       # (TokenSpan in a, TokenSpan in b)
    position_map(p.a, p.b)                             # token of b for each token of a

A Probe is one decision of the model: a token sequence, the query position where the model
predicts, the key positions a head "should" look at, and the correct next token. Two builders
reproduce our two definitions of the copy decision:

    boundary_probes(t)      TinyPy, Aziz 05_xai/build_copy_probes.py: query = LAST token of a
                            name, keys = the token right after every earlier occurrence
    name_start_probes(t)    real code, ablation_engine.py Data.targets: query = the token BEFORE
                            a name, keys = the first token of every earlier occurrence

`split_by_group` splits probes into halves A (select heads) and B (measure) by record.
"""
import bisect
from dataclasses import dataclass, field

import numpy as np

from ..data.tokenizers import TinyPyTokenizer


# ---------------------------------------------------------------------------------------------
# Tokenize a record, keeping character offsets
# ---------------------------------------------------------------------------------------------
@dataclass
class Tokenized:
    """A record encoded for a model: text, token ids and each token's (start, end) characters.
    `code_start` / `target_start` are where record.code / record.target begin in `text`."""
    record: object
    text: str
    ids: list
    offsets: list
    code_start: int = 0
    target_start: int = None


def encode_with_offsets(tokenizer, text, add_special_tokens=False):
    """(ids, offsets) of a text, for the TinyPy tokenizer or a Hugging Face fast tokenizer.

    Example:
        ids, offsets = encode_with_offsets(tinypy(2), "x = 1")   # offsets [(0,1), (2,3), (4,5)]
    """
    if isinstance(tokenizer, TinyPyTokenizer):
        matches = list(tokenizer.regex.finditer(text))
        return [tokenizer.ids[m.group()] for m in matches], [(m.start(), m.end()) for m in matches]
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=add_special_tokens)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def tokenize(record, tokenizer, with_target=None, separator="\n", end="", prefix="",
             add_special_tokens=False):
    """Encode prefix + record.code [+ separator + record.target] + end, keeping offsets.

    with_target=None includes the target when the record has one. The TinyPy "trace" training
    text is separator="\\n", end="\\n\\n" (data.tinypy.to_text).

    Example:
        t = tokenize(rec, tinypy(2), end="\\n\\n")
        t.ids[:5], t.offsets[:5]
    """
    with_target = record.target is not None if with_target is None else with_target
    text = prefix + record.code
    target_start = None
    if with_target:
        target_start = len(text) + len(separator)
        text = text + separator + record.target
    text = text + end
    ids, offsets = encode_with_offsets(tokenizer, text, add_special_tokens)
    return Tokenized(record, text, ids, offsets, len(prefix), target_start)


def char_to_tokens(offsets, start, end):
    """Indices of the tokens whose character range overlaps [start, end).

    Example:
        char_to_tokens([(0, 1), (2, 3), (4, 5)], 2, 5)    # [1, 2]
    """
    ends = [e for _, e in offsets]
    i = bisect.bisect_right(ends, start)
    out = []
    while i < len(offsets) and offsets[i][0] < end:
        if offsets[i][1] > start and offsets[i][1] > offsets[i][0]:
            out.append(i)
        i += 1
    return out


# ---------------------------------------------------------------------------------------------
# Spans as tokens
# ---------------------------------------------------------------------------------------------
@dataclass
class TokenSpan:
    """A span of the record, located in the tokenized text. `index` counts the earlier spans
    with the same (kind, id) in the whole text (code then target); `occurrence` is the record's
    own count (separate for code and target)."""
    kind: str
    id: object
    occurrence: object
    name: str
    in_target: bool
    start: int                # characters in Tokenized.text
    end: int
    tokens: list              # token indices
    index: int = 0
    span: object = None

    @property
    def first(self):
        return self.tokens[0]

    @property
    def last(self):
        return self.tokens[-1]

    def key(self):
        return (self.in_target, self.kind, self.id, self.occurrence)


def token_spans(t, kind=None):
    """Every span of the record (code and target) as a TokenSpan, in text order.

    Example:
        [(s.name, s.tokens) for s in token_spans(t, "variable")]
    """
    out = []
    parts = [(t.record.spans, t.code_start, False)]
    if t.target_start is not None:
        parts.append((t.record.target_spans, t.target_start, True))
    for spans, base, in_target in parts:
        for s in spans:
            if kind is not None and s.kind != kind:
                continue
            a, b = base + s.start, base + s.end
            out.append(TokenSpan(s.kind, s.id, s.occurrence, s.name, in_target, a, b,
                                 char_to_tokens(t.offsets, a, b), span=s))
    out.sort(key=lambda s: (s.start, s.end))
    seen = {}
    for s in out:
        s.index = seen.get((s.kind, s.id), 0)
        seen[(s.kind, s.id)] = s.index + 1
    return [s for s in out if s.tokens]


AT = ("first_token", "last_token", "before", "after", "all")


def positions(t, kind="variable", id=None, occurrence=None, in_target=None, where=None,
              at="first_token"):
    """Token positions of the matching spans of a tokenized record.

    at: "first_token" / "last_token" of each span, "before" (first - 1: the position whose next
    token is the span's first token), "after" (last + 1: the token right after the span) or
    "all" (every token of every span). where(token_span) -> bool filters further.

    Example:
        positions(t, "variable", id=2)                           # first tokens of variable 2
        positions(t, "variable", where=lambda s: s.index > 0, at="before")
    """
    if at not in AT:
        raise ValueError(f"at must be one of {AT}")
    out = []
    for s in token_spans(t, kind):
        if id is not None and s.id != id or occurrence is not None and s.occurrence != occurrence:
            continue
        if in_target is not None and s.in_target != in_target:
            continue
        if where is not None and not where(s):
            continue
        p = {"first_token": [s.first], "last_token": [s.last], "before": [s.first - 1],
             "after": [s.last + 1], "all": s.tokens}[at]
        out.extend(x for x in p if 0 <= x < len(t.ids))
    return out


# ---------------------------------------------------------------------------------------------
# Paired views: a record and its transformed copy (e.g. renamed)
# ---------------------------------------------------------------------------------------------
@dataclass
class Pair:
    a: Tokenized
    b: Tokenized
    matches: list            # [(TokenSpan of a, TokenSpan of b)] with equal key()


def pair(record_a, record_b, tokenizer, kind="variable", **tokenize_kwargs):
    """Tokenize two views of one record and align their spans by (in_target, kind, id,
    occurrence), which transforms keep.

    Example:
        p = pair(rec, rename(rec, policy), tok)
        [(sa.name, sb.name) for sa, sb in p.matches]
    """
    a = tokenize(record_a, tokenizer, **tokenize_kwargs)
    b = tokenize(record_b, tokenizer, **tokenize_kwargs)
    by_key = {s.key(): s for s in token_spans(b, kind)}
    matches = [(s, by_key[s.key()]) for s in token_spans(a, kind) if s.key() in by_key]
    return Pair(a, b, matches)


def position_map(a, b, kind="variable"):
    """For every token of a, the aligned token of b (or -1), for Resample between two views.

    Both texts are cut at the aligned spans into pieces (gap, span, gap, span, ...). Tokens are
    assigned to the piece that contains their first character; a piece with the same number of
    tokens in both views is aligned one to one, otherwise only its first and last tokens are.

    Example:
        m = position_map(p.a, p.b)
        Resample("L2.resid_post", acts_b, position_map=m)
    """
    sa = {s.key(): s for s in token_spans(a, kind)}
    sb = {s.key(): s for s in token_spans(b, kind)}
    keys = sorted(set(sa) & set(sb), key=lambda k: sa[k].start)
    if [sb[k].start for k in keys] != sorted(sb[k].start for k in keys):
        raise ValueError("aligned spans are not in the same order in both views")

    def pieces(t, spans):
        cuts = []
        for s in spans:
            cuts += [s.start, s.end]
        out = [[] for _ in range(2 * len(spans) + 1)]
        for i, (start, end) in enumerate(t.offsets):
            if end <= start:
                continue
            out[bisect.bisect_right(cuts, start)].append(i)
        return out

    mapping = [-1] * len(a.ids)
    for pa, pb in zip(pieces(a, [sa[k] for k in keys]), pieces(b, [sb[k] for k in keys])):
        if len(pa) == len(pb):
            for i, j in zip(pa, pb):
                mapping[i] = j
        elif pa and pb:
            mapping[pa[0]], mapping[pa[-1]] = pb[0], pb[-1]
    return mapping


# ---------------------------------------------------------------------------------------------
# Probes: one model decision each
# ---------------------------------------------------------------------------------------------
@dataclass
class Probe:
    """ids: the token sequence (only ids[:query + 1] matter to a causal model); query: where the
    model predicts; keys: where a copy head should look; answer: the correct next token;
    other_keys: the same kind of positions for ANOTHER name (control); group: the record, for
    A/B splits; meta: anything else (name, span...)."""
    ids: list
    query: int
    keys: list
    answer: int = None
    other_keys: list = field(default_factory=list)
    group: object = None
    meta: dict = field(default_factory=dict)


def _choose_other(span, earlier, at):
    """Aziz's force_heads.py other_targets: among the OTHER names seen before the query,
    prefer the same length, then the most occurrences, then the latest one."""
    candidates = {}
    for s in earlier:
        if s.id != span.id:
            candidates.setdefault(s.id, []).append(s)
    if not candidates:
        return []
    best = sorted(candidates.values(), key=lambda ss: (len(ss[0].name or "") != len(span.name or ""),
                                                       -len(ss), -max(at(x) for x in ss)))[0]
    return [at(s) for s in best]


def boundary_probes(t, kind="variable", in_target=True, next_tokens=None, other_delims=None,
                    group=None):
    """Name-boundary probes (TinyPy copy score): for every occurrence of a name that appeared
    before, query = its LAST token (the model must now end the name), keys = the token right
    after every earlier occurrence of the same name, answer = the next token.

    Reproduces Aziz's build_copy_probes.py `earlier_delims` / copy_score.py and
    tiny_scale/repro/interp.py `boundary_queries` + `earlier_delimiters`. Options:
    next_tokens  keep only probes whose answer is one of these ids (e.g. {id of '='}: the
                 re-printed assignment lines both originals use)
    other_delims the other-name control keeps only keys whose token is one of these ids (Aziz's
                 DELIMS = {'=', '?'}); other_keys are chosen as force_heads.py other_targets.

    Example:
        eq = tok.ids["="]
        probes = boundary_probes(tokenize(rec, tok, end="\\n\\n"), next_tokens={eq}, group=i)
    """
    spans = token_spans(t, kind)
    out = []
    for i, s in enumerate(spans):
        if in_target is not None and s.in_target != in_target or s.last + 1 >= len(t.ids):
            continue
        answer = t.ids[s.last + 1]
        if next_tokens is not None and answer not in next_tokens:
            continue
        earlier = [e for e in spans[:i] if e.last + 1 < s.first]
        keys = [e.last + 1 for e in earlier if e.id == s.id]
        if not keys:
            continue
        others = [e for e in earlier if e.id != s.id and e.last + 1 < s.first and
                  (other_delims is None or t.ids[e.last + 1] in other_delims)]
        out.append(Probe(t.ids, s.last, keys, answer, _choose_other(s, others, lambda e: e.last + 1),
                         group, {"name": s.name, "id": s.id, "index": s.index,
                                 "name_start": s.first}))
    return out


def name_start_probes(t, kind="variable", in_target=None, group=None):
    """Name-start probes (real code copy score): for every occurrence of a name that appeared
    before, query = the token BEFORE its first token, keys = the first token of every earlier
    occurrence of the same name, answer = the name's first token; other_keys = the first tokens
    of the earlier occurrences of every OTHER name (the 'other' control).

    Reproduces ablation_engine.py Data.targets(j=0) with q = cover[0] - 1 (ranking_means).

    Example:
        probes = name_start_probes(tokenize(python_record(code), hf_tok), group=i)
    """
    spans = token_spans(t, kind)
    out = []
    for i, s in enumerate(spans):
        if in_target is not None and s.in_target != in_target or s.first < 1:
            continue
        earlier = [e for e in spans[:i] if e.last < s.first]
        keys = [e.first for e in earlier if e.id == s.id]
        if not keys:
            continue
        out.append(Probe(t.ids, s.first - 1, keys, t.ids[s.first],
                         [e.first for e in earlier if e.id != s.id], group,
                         {"name": s.name, "id": s.id, "index": s.index, "tokens": s.tokens}))
    return out


def split_by_group(items, seed=0, group=lambda p: p.group, sort=True):
    """Split items into halves A and B by group (record), so a record never lands in both:
    choose heads on A, measure on B. Exactly the split of Aziz's copy_score.py and the StarCoder
    engine (ablation_engine.py): groups (sorted when sort=True) are permuted by numpy default_rng(seed) and the
    first len // 2 go to A.

    Example:
        part_a, part_b = split_by_group(probes, seed=0)
    """
    groups = list(dict.fromkeys(group(p) for p in items))
    if sort:
        groups = sorted(groups)
    perm = np.random.default_rng(seed).permutation(len(groups))
    in_a = {groups[i] for i in perm[: len(groups) // 2]}
    return [p for p in items if group(p) in in_a], [p for p in items if group(p) not in in_a]
