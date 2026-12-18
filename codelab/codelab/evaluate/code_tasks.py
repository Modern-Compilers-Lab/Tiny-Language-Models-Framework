"""Real-code tasks of the ICLR StarCoder experiments, on records with spans.

    s = idrep(model, tok, functions)                    # identifier reproduction
    s = misuse_localization(model, tok, buggy)          # CuBERT variable-misuse localization
    s = misuse_detection(model, tok, pairs)             # original vs corrupted, two-way
    s = cloze(model, tok, items, cloze_candidates(items))   # CodeXGLUE ClozeTest-all
    s = nonidentifier(model, tok, functions)            # control: tokens that are not names
    r = retention(s_original, s_renamed, on=["function", "occurrence_index"])

Each task reproduces one scoring function of our October library (the vendored renaming
library, codelab/core/codelab/_vendor/renaming/lib/decmech.py and varmisuse.py, called by
experiments/starcoder_paper_experiments and small_scale_diversity_starcoder). Item construction
(which functions, which renamings, which bugs) is NOT redone here: the `*_records` functions
turn the October item structures into CodeLab records, so both libraries score byte-identical
inputs. tests/test_evaluate.py checks the numbers are equal (gate G-E2).

Not reproduced: the continuation variant of idrep (B_continuation), the "sum" scoring and the
renamed/untouched split of misuse localization, the maxmin cloze variant, the generative part of
the non-identifier control, and the Wilson intervals / bootstrap CIs (compute them from
per_item).
"""
import ast
import re

import torch

from ..data.records import Dataset, Record, Span
from .kinds import (Candidate, encode, make_scores, pad_id, predict_at_positions,
                    rank_candidates, span_tokens, effective_starts, teacher_forced)


def _view(views, n):
    """views[n] whether the keys are ints or (after JSON) strings."""
    return views[n] if n in views else views[str(n)]


# ============================================================================ idrep
def idrep(model, tokenizer, dataset, max_len=320, batch_size=16, edits=(), device=None):
    """Identifier reproduction: teacher-forced, can the model write a name it has seen?

    Reproduces decmech.cmd_idcurve task A ("A_reproduction"). Every occurrence of a variable
    span whose variable already occurred earlier in the record (occurrence > 0) is scored when
    its tokens line up with the name (span_tokens aligned) and it does not start the text;
    correct = the argmax is right at EVERY token of the name. One row per scored occurrence:
    function, view, occurrence_index (position among the record's variable spans; the pairing
    key across renamed views), variable, pieces, correct.

        s0 = idrep(model, tok, records_from_curve_views(items, 0))
        s4 = idrep(model, tok, records_from_curve_views(items, 4))
        retention(s0, s4, on=["function", "occurrence_index"])["retention"]
    """
    def positions(record, ids, offsets):
        starts = effective_starts(record.code, offsets)
        groups = []
        for oi, span in enumerate(record.spans_of("variable")):
            if not span.occurrence:
                continue
            cover, aligned = span_tokens(record.code, offsets, span.start, span.end, starts)
            if aligned and cover[0] >= 1:
                groups.append({"occurrence_index": oi, "variable": span.id,
                               "pieces": len(cover), "positions": cover})
        return groups

    return predict_at_positions(model, tokenizer, dataset, positions, edits, batch_size,
                                device, max_len)


def records_from_curve_views(items, view):
    """Records for one view N of decmech.curve_views items ({'i', 'views', 'occ', 'names'}).

    code = the function with N variables renamed; one "variable" span per occurrence (id =
    index of the ORIGINAL name in item['names'], so it is stable across views);
    meta = {"function": item['i'], "view": N}.
    """
    out = []
    for item in items:
        code, occ = _view(item["views"], view), _view(item["occ"], view)
        seen, spans = {}, []
        for x, y, key in sorted(occ):
            vid = item["names"].index(key)
            spans.append(Span("variable", x, y, name=code[x:y], id=vid, occurrence=seen.get(vid, 0)))
            seen[vid] = seen.get(vid, 0) + 1
        out.append(Record(code, spans, meta={"function": item["i"], "view": view}))
    return Dataset(out)


# ============================================================================ variable misuse
def load_name_spans(code):
    """Character spans of the Load-context ast.Name nodes, in ast.walk order (the order
    varmisuse._load_names uses; it is stable under renaming). Columns are UTF-8 bytes; lines
    are split on '\\n' only, as poolfix._line_index / _pos."""
    lines = code.split("\n")
    starts, acc = [], 0
    for line in lines:
        starts.append(acc)
        acc += len(line) + 1

    def pos(lineno, col):
        return starts[lineno - 1] + len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8", "ignore"))
    return [(pos(n.lineno, n.col_offset), pos(n.end_lineno, n.end_col_offset), n.id)
            for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]


def substitute_load_name(code, k, new):
    """The code with its k-th Load name (load_name_spans order) replaced by `new`, or None when
    there is no such name or the result does not parse. decmech.substitute_var_at."""
    spans = load_name_spans(code)
    if k >= len(spans):
        return None
    a, b, name = spans[k]
    if code[a:b] != name:
        return None
    out = code[:a] + new + code[b:]
    try:
        ast.parse(out)
    except SyntaxError:
        return None
    return out


def misuse_localization(model, tokenizer, dataset, score="mean_logprob", max_len=320,
                        batch_size=16, edits=(), device=None):
    """Variable-misuse localization (CuBERT, Kanade et al. 2020), zero-shot by likelihood.

    Reproduces decmech.vmloc_score with the paper's "mean" scoring. Each record is a buggy
    function: record.code has one wrong variable use; record.meta["sites"] lists every
    candidate position (k = index among Load names, current = the name there, alternatives =
    the in-scope variables), meta["bug_k"] the bug position, meta["repair"] the right name.
    Every edit (position, other in-scope variable) is a candidate; the whole edited function
    is scored by its length-normalised log-likelihood; the best edit wins, ties count as
    wrong. correct = localization (best position = bug position); joint = also the right
    variable. One row per function.

        s = misuse_localization(model, tok, records_from_vmloc_items(items, 0))
    """
    def candidates(record):
        out = []
        for site in record.meta["sites"]:
            for name in site["alternatives"]:
                if name == site["current"]:
                    continue
                text = substitute_load_name(record.code, site["k"], name)
                if text is not None:
                    out.append(Candidate(text, label=(site["k"], name)))
        return out

    scores = rank_candidates(model, tokenizer, dataset, candidates, score, edits=edits,
                             batch_size=batch_size, device=device, max_len=max_len)
    table, records = scores.per_item, list(dataset)
    unique = table["ties"] == 1
    where = table["prediction_label"].map(lambda lab: lab[0] if lab else None)
    what = table["prediction_label"].map(lambda lab: lab[1] if lab else None)
    table["correct"] = unique & (where == [r.meta["bug_k"] for r in records])
    table["joint"] = table["correct"] & (what == [r.meta["repair"] for r in records])
    scores.metrics["joint_accuracy"] = float(table["joint"].mean()) if len(table) else None
    return scores


def records_from_vmloc_items(items, view):
    """Records for one view N of decmech.vmloc_items items: the buggy function of that view,
    with every name (sites, bug, repair) written as it appears in the view."""
    out = []
    for r in items:
        code_n, _, mapped, _ = _view(r["views"], view)
        mp = dict(zip(r["cands"], mapped))
        rn = lambda v: mp.get(v, v)
        bad = substitute_load_name(code_n, r["k_bug"], rn(r["wrong"]))
        sites = [{"k": s["k"], "current": rn(r["wrong"] if s["k"] == r["k_bug"] else s["id"]),
                  "alternatives": [rn(v) for v in s["ins"]]} for s in r["sites"]]
        out.append(Record(bad, meta={"function": r["src_index"], "view": view, "sites": sites,
                                     "bug_k": r["k_bug"], "repair": rn(r["true"])}))
    return Dataset(out)


def _decscorer_mean(lp):
    """varmisuse.DecScorer.score: Python float sum of the token log-probs / n."""
    return sum(lp.tolist()) / len(lp)


def misuse_detection(model, tokenizer, dataset, max_len=319, edits=(), device=None):
    """Variable-misuse detection: does the original function beat its corrupted copy?

    Reproduces varmisuse.run_model with DecScorer (Appendix D.5 "pilot_vm"): record.code is the
    function, record.meta["corrupted"] the copy with one variable use replaced by another
    variable. Each text is scored alone (no padding), with the tokenizer's special tokens,
    truncated to `max_len` (WHYSCALE_BLOCK = 319 in the paper's process), by its mean token
    log-likelihood. correct = original strictly higher (ties wrong). One row per pair.

        s = misuse_detection(model, tok, records_from_misuse_items(items, 0))
    """
    cands = lambda r: [Candidate(r.code, "original"), Candidate(r.meta["corrupted"], "corrupted")]
    return rank_candidates(model, tokenizer, dataset, cands, _decscorer_mean,
                           gold_fn=lambda r, c: 0, edits=edits, batch_size=1, device=device,
                           max_len=max_len, add_special_tokens=True, tolerance=0.0)


def records_from_misuse_items(items, view):
    """Records for one view N (0, 1, 4, 8) of varmisuse.build_items()['var'] items."""
    return Dataset([Record(_view(it["good"], view),
                           meta={"function": it["i"], "view": view,
                                 "corrupted": _view(it["bad"], view)}) for it in items])


# ============================================================================ cloze
def cloze_candidates(dataset):
    """The answer set of ClozeTest-all: every gold answer of the items, sorted."""
    return sorted({r.meta["gold"] for r in dataset})


def cloze(model, tokenizer, dataset, candidates, max_len=320, batch_size=16, edits=(),
          device=None):
    """CodeXGLUE ClozeTest-all for a left-to-right model: rank answers at the masked slot.

    Reproduces decmech.cmd_cloze (variant 'all'). Each record has one span of kind "cloze" at
    the masked token (its text is the gold answer, also in meta["gold"]). One forward pass of
    the whole text per item; the candidates that are a single token (' ' + answer) are ranked
    by their log-probability at the position before the first token that contains the span
    start; correct = the top answer is the gold one. Batches in dataset order. One row per item;
    meta["safe"] (renaming cannot change the answer) is kept as a column, and accuracy_safe is
    the paper's number.

        s = cloze(model, tok, items, cloze_candidates(items))
        s["accuracy_safe"]
    """
    single = {}
    for c in candidates:
        ids = tokenizer(" " + c, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            single[c] = ids[0]
    keys, key_ids = list(single), torch.tensor(list(single.values()))
    records = list(dataset)
    encoded = [encode(tokenizer, r.code, max_len) for r in records]
    rows = [None] * len(records)
    for i, logits in teacher_forced(model, [e[0] for e in encoded], batch_size, False, edits,
                                    device, pad_id(tokenizer), min_length=1):
        start = records[i].spans_of("cloze")[0].start
        offsets = encoded[i][1]
        pos = next((k for k, (a, b) in enumerate(offsets) if b > a and a <= start < b), None)
        guess = None
        if pos is not None and pos >= 1:
            guess = keys[int(logits.log_softmax(-1)[pos - 1, key_ids].argmax())]
        rows[i] = {"index": i, "id": records[i].meta.get("id"), "safe": records[i].meta["safe"],
                   "gold": records[i].meta["gold"], "prediction": guess,
                   "correct": guess == records[i].meta["gold"]}
    scores = make_scores(rows, n_single_token_candidates=len(single))
    safe = scores.per_item[scores.per_item["safe"]] if rows else []
    scores.metrics["accuracy_safe"] = float(safe["correct"].mean()) if len(safe) else None
    return scores


def py150_render(tokens):
    """CodeXGLUE token list -> (text, char span of each token or None). decmech.py150_render."""
    parts, spans, pos, line_start = [], [], 0, True
    for t in tokens:
        if t in ("<s>", "</s>"):
            spans.append(None)
            continue
        if t == "<EOL>":
            parts.append("\n")
            pos, line_start = pos + 1, True
            spans.append(None)
            continue
        if not line_start:
            parts.append(" ")
            pos += 1
        parts.append(t)
        spans.append((pos, pos + len(t)))
        pos, line_start = pos + len(t), False
    return "".join(parts), spans


def records_from_cloze_items(items, view):
    """Records for one view N of decmech.cloze_items items ({'id','mask','gold','safe','views'})."""
    out = []
    for it in items:
        text, spans = py150_render(_view(it["views"], view))
        a, b = spans[it["mask"]]
        out.append(Record(text, [Span("cloze", a, b, name=it["gold"])],
                          meta={"id": it["id"], "view": view, "gold": it["gold"],
                                "safe": bool(it["safe"])}))
    return Dataset(out)


# ============================================================================ non-identifier control
def identifier_spans(code):
    """Spans of every identifier occurrence: ast Name, function argument, `except ... as name`.
    decmech.all_ident_spans (renamed or not, variables or not)."""
    starts, pos = [], 0
    for line in code.splitlines(keepends=True):
        starts.append(pos)
        pos += len(line)
    starts.append(pos)

    def off(row, col):
        end = starts[row] if row < len(starts) else len(code)
        line = code[starts[row - 1]:end]
        return starts[row - 1] + len(line.encode("utf-8")[:col].decode("utf-8", errors="strict"))
    out = []
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.ExceptHandler) and n.name:
            m = re.compile(r"\bas\s+(" + re.escape(n.name) + r")\b").search(
                code, off(n.lineno, n.col_offset))
            if m is not None:
                out.append((m.start(1), m.end(1)))
        elif isinstance(n, (ast.Name, ast.arg)):
            name = n.id if isinstance(n, ast.Name) else n.arg
            x = off(n.lineno, n.col_offset)
            if code[x:x + len(name)] == name:
                out.append((x, x + len(name)))
    return sorted(set(out))


def nonidentifier(model, tokenizer, dataset, max_len=320, batch_size=16, edits=(), device=None):
    """Control task: teacher-forced next-token accuracy at tokens that are NOT identifiers.

    Reproduces decmech.cmd_comp ("pilot_comp", Appendix D.5), teacher-forced part. Every token
    k >= 1 that overlaps no identifier span (identifier_spans) is a row; correct = argmax at
    k - 1 is token k. position_key (variable segment, offset in it, token id, length) pairs
    the same position across renamed views: the segments between variable occurrences ("variable"
    spans) are identical in every view. accuracy = decmech's unpaired "nonident" rate.

        s0 = nonidentifier(model, tok, original); s1 = nonidentifier(model, tok, renamed)
        retention(s0, s1.per_item.dropna(subset=["position_key"]), ["function", "position_key"])
    """
    def positions(record, ids, offsets):
        idents = identifier_spans(record.code)
        occ = sorted((s.start, s.end) for s in record.spans_of("variable"))
        seg_start = [0] + [y for _, y in occ]
        seg_end = [x for x, _ in occ] + [len(record.code)]
        groups = []
        for k in range(1, len(ids)):
            a, b = offsets[k]
            if b > a:
                s = record.code[a:b]
                es = a + (len(s) - len(s.lstrip())) if s.strip() else b
                if any(not (b <= x or es >= y) for x, y in idents):
                    continue
            key = next((f"{j}:{a - seg_start[j]}:{ids[k]}:{b - a}" for j in range(len(seg_start))
                        if b > a and seg_start[j] <= a and b <= seg_end[j]), None)
            groups.append({"token": k, "position_key": key, "positions": [k]})
        return groups

    return predict_at_positions(model, tokenizer, dataset, positions, edits, batch_size,
                                device, max_len)


def records_from_views(texts, occurrences, view):
    """Records for the non-identifier control from decmech.real6_occs outputs: texts[view][f]
    and occurrences[f][view] = [(x, y, original name), ...] for every kept function f."""
    out = []
    for f in sorted(occurrences, key=int):
        code = _view(texts[view], int(f)) if isinstance(texts[view], dict) else texts[view][int(f)]
        spans = [Span("variable", x, y, name=key) for x, y, key in occurrences[f][view]]
        out.append(Record(code, spans, meta={"function": int(f), "view": view}))
    return Dataset(out)
