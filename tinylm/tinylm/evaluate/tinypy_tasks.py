"""TinyPy tasks: trace exact match, first divergence, name endings.

    test = tinypy.read_trace_file("data_p10/test.txt")[:1024]
    s = trace_exact_match(model, test)                         # simple_arch.py numbers
    s.accuracy, s["soft_accuracy"]
    rv = trace_exact_match(model, test_rv, reference_ids=ids_correct_before)
    rv["accuracy_all"], rv["retention"]                        # both denominators
    fd = first_divergence(model, test_rv)                      # where the first wrong token is
    ne = name_endings(model, test_rv)                          # does the model stop names?

The prompt of a record is its program + "\\n#STEP\\n"; the model must write the rest of the trace
(record.target after its first "#STEP\\n"), ending with the blank line "\\n\\n".

Not reproduced: simple_arch.py keeps only the first 1,024 examples of a file and drops the part
after the last "\\n\\n" (pass `dataset[:1024]`; a file that does not end with a blank line loses
its last program there but not here). The originals run bf16 autocast on CUDA; on CPU (and in
fp32) both sides are fp32.
"""
import numpy as np

from ..data.tokenizers import TinyPyTokenizer
from .kinds import (generate_and_check, greedy_generate, make_scores, split_when_out_of_memory,
                    teacher_forced)

STEP = "#STEP\n"
TOKENS = TinyPyTokenizer(1).vocab               # ids are the same in versions 1 and 2
IDS = {t: i for i, t in enumerate(TOKENS)}
STEP_ID, BLANK_ID = IDS["\n#STEP\n"], IDS["\n\n"]
LETTERS = {IDS[c] for c in "abcdefghijklmnopqrstuvwxyz"}
LETTER_START = {i for i, t in enumerate(TOKENS) if t[0].islower()}   # letters and 'if'
DIGITS = {IDS[c] for c in "0123456789-"}
DOLLAR, QMARK, SEMI, NEWLINE = (IDS[c] for c in ("$", "?", ";", "\n"))

# The two original evaluators. Their hard match is the same rule; they differ in tokenizer,
# batching, token budget, and whether a soft match is reported.
DEFINITIONS = {
    # originals/research_question_2/evaluation/simple_arch.py (Ibrahim, every RQ2 model)
    "rq2": dict(tokenizer_version=1, batch_size=64, extra_tokens=5, max_tokens=None,
                soft=True, select="softmax_max"),
    # originals/dry_framework_new/03_evaluation/eval_checkpoint.py `run` (Aziz, ICLR paper);
    # common/eval_harness.py run_hard_match is the same rule with batch 64 and sorting by the
    # length of the space-joined reference string instead of its token count. Both decode with
    # a sliding window: the KV cache keeps only the last block_size (512) keys and values
    # (eval_harness.py:70-73), so long traces attend to the last 512 positions only.
    "dry": dict(tokenizer_version=2, batch_size=128, extra_tokens=16, max_tokens=4096,
                soft=False, select="argmax", window=512),
}


def prompt_and_output(record):
    """(prompt, output) texts of a record: the regex split of simple_arch.py and
    eval_harness.PROMPT_RE, ((?:.|\\n)*?#STEP\\n)((?:.|\\n)*), applied to code + "\\n" + target."""
    if not record.target.startswith(STEP):
        raise ValueError("a TinyPy record's target starts with '#STEP\\n'")
    return record.code + "\n" + STEP, record.target[len(STEP):]


def rq2_outcome(generated_tokens, reference_tokens):
    """Hard / soft match of simple_arch.py (lines 397-406), on token strings.

    generated: the generated tokens after the prompt; reference: tokenize(output).
    The generated text is cut at the first blank-line token. hard = equal to the reference;
    soft = not hard but the last line (the final state) equal. Returns (hard, soft, text).
    """
    generated = " ".join(generated_tokens).split(" \n\n")[0]
    reference = " ".join(reference_tokens)
    hard = generated == reference
    soft = (not hard) and (generated.strip().split("\n")[-1] == reference.strip().split("\n")[-1])
    return hard, soft, generated


def dry_outcome(generated_tokens, reference_tokens):
    """Hard match of eval_checkpoint.py `run`: tokens up to the first "\\n\\n" equal the
    reference tokens. Returns (hard, text)."""
    toks = list(generated_tokens)
    if "\n\n" in toks:
        toks = toks[:toks.index("\n\n")]
    return toks == list(reference_tokens), " ".join(toks)


def trace_exact_match(model, dataset, tokenizer=None, definition="rq2", reference_ids=None,
                      edits=(), batch_size=None, device=None, window="default",
                      split_on_oom=False, max_length=None):
    """Greedy generation of each trace; correct = exact (hard) match.

    definition="rq2" reproduces simple_arch.py (hard, soft and failure counts; sorting by
    reference length, batches of 64, budget = longest reference in the batch + 5 tokens,
    token choice torch.max(softmax)); definition="dry" reproduces Aziz's eval_checkpoint.py
    (hard only, batches of 128, budget + 16). The tokenizer defaults to the one each evaluator
    used (version 1 / version 2, see tinylm.data.tokenizers). window: attend only to the last
    `window` positions while decoding; "default" = the definition's (dry: 512, rq2: none).
    split_on_oom: a batch that does not fit on the GPU is split in halves (kinds.
    split_when_out_of_memory) with the batch's token budget; the other batches are unchanged.
    max_length: programs whose reference trace has more tokens are not generated and count as
    failures (column over_length, metric n_over_length); the others get their own budget
    (their reference + the definition's extra tokens) instead of the batch's longest. Exact
    match is unchanged for them; soft match can change only for a trace that never ends.

    reference_ids: ids (record.meta["index"], else position) of the programs the model traced
    correctly BEFORE renaming. Then three numbers are reported, because the RQ2 pipeline's
    printed renamed-set accuracy is a retention (its test file holds only those programs):
        accuracy_all     correct / n                         (every program of `dataset`)
        retention        correct among reference / |reference|
        paired_accuracy  correct among reference / n         (shared denominator)

        s = trace_exact_match(model, test)
        rv = trace_exact_match(model, test_rv, reference_ids=set(s.per_item.query("correct").id))
    """
    d = DEFINITIONS[definition]
    window = d.get("window") if window == "default" else window
    tok = tokenizer or TinyPyTokenizer(d["tokenizer_version"])
    blank = list(tok.vocab).index("\n\n") if "\n\n" in tok.vocab else None
    records = list(dataset)
    refs = [tok.tokenize(prompt_and_output(r)[1]) for r in records]
    ref_of = {id(r): ref for r, ref in zip(records, refs)}

    def budget(batch):
        if max_length is not None:          # own budget per program
            own = [len(ref_of[id(r)]) + d["extra_tokens"] for r in batch]
            return [min(n, d["max_tokens"]) for n in own] if d["max_tokens"] else own
        n = max(len(ref_of[id(r)]) for r in batch) + d["extra_tokens"]
        return min(n, d["max_tokens"]) if d["max_tokens"] else n

    def check(record, completion):
        generated = [tok.vocab[i] for i in completion]
        if definition == "rq2":
            hard, soft, text = rq2_outcome(generated, ref_of[id(record)])
            return {"correct": hard, "soft": soft, "generated": text}
        hard, text = dry_outcome(generated, ref_of[id(record)])
        return {"correct": hard, "generated": text}

    def generator(model, _tok, prompts, n_new, edits, device):
        ids = [tok.encode(p) for p in prompts]
        return greedy_generate(model, ids, n_new, edits, device, select=d["select"], window=window,
                               stop=blank)     # both rules cut the output at its first blank line

    over = [] if max_length is None else [r for r in records if len(ref_of[id(r)]) > max_length]
    skipped = {id(r) for r in over}
    scored = [r for r in records if id(r) not in skipped]
    scores = generate_and_check(
        model, tok, scored, lambda r: prompt_and_output(r)[0], check, budget, edits=edits,
        batch_size=batch_size or d["batch_size"], device=device,
        sort_key=lambda r: len(ref_of[id(r)]),
        generator=split_when_out_of_memory(generator, "trace_exact_match") if split_on_oom else generator)
    if over:                                # back in dataset order, over-length rows as failures
        rows = iter(scores.per_item.to_dict("records"))
        filled = []
        for i, r in enumerate(records):
            row = ({k: None for k in scores.per_item.columns} | {"correct": False, "generated": ""}
                   | ({"soft": False} if definition == "rq2" else {})) if id(r) in skipped else next(rows)
            filled.append(row | {"index": i, "over_length": id(r) in skipped})
        scores = make_scores(filled)
    elif max_length is not None:
        scores.per_item["over_length"] = False
    table = scores.per_item
    table.insert(1, "id", [r.meta.get("index", i) for i, r in enumerate(records)])
    n = len(table)
    scores.metrics["accuracy_all"] = scores.accuracy
    if max_length is not None:
        scores.metrics.update(max_length=max_length, n_over_length=len(over))
    if definition == "rq2":
        soft = int(table["soft"].sum()) if n else 0
        scores.metrics.update(soft_correct=soft, soft_accuracy=soft / n if n else None,
                              failures=n - scores.correct - soft)
    if reference_ids is not None:
        scores.metrics.update(_against_reference(table, set(reference_ids)))
    return scores


def _against_reference(table, reference):
    ref = table[table["id"].isin(reference)]
    k = int(ref["correct"].sum())
    return {"retention": k / len(ref) if len(ref) else None,
            "paired_accuracy": k / len(table) if len(table) else None,
            "n_reference": len(ref), "correct_in_reference": k}


# ============================================================================ token classes
CLASSES = ["code_name_start", "code_name_cont", "code_name_end", "state_name_start",
           "state_name_cont", "state_name_end", "value", "value_end", "struct"]


def token_classes(ids, n_prompt):
    """Class (index into CLASSES) of every trace token (positions >= n_prompt; -1 before).

    A verbatim port of tiny_scale/repro/interp.py token_classes: *_name_start = first letter of
    an identifier, *_name_cont = a further letter, *_name_end = the first non-letter after an
    identifier (code part or state dump), value / value_end in a state dump, struct otherwise.
    """
    cls = np.full(len(ids), -1, dtype=np.int8)
    in_state = in_value = False
    for t in range(n_prompt, len(ids)):
        i, prev_letter = ids[t], ids[t - 1] in LETTERS
        if i == DOLLAR:
            in_state, in_value = True, False
            cls[t] = 2 if prev_letter else 8          # '$' right after '@name' ends a name
            continue
        if i in (NEWLINE, STEP_ID, BLANK_ID):
            cls[t] = 7 if in_value else (5 if (in_state and prev_letter) else
                                         (2 if prev_letter else 8))
            in_state = in_value = False
            continue
        if in_state:
            if i in LETTERS:
                cls[t] = 4 if prev_letter else 3
            elif i in DIGITS:
                cls[t], in_value = 6, True
            elif i == QMARK:
                cls[t] = 5
            elif i == SEMI:
                cls[t], in_value = 7, False
            else:
                cls[t] = 8
        else:
            cls[t] = (1 if prev_letter else 0) if i in LETTERS else (2 if prev_letter else 8)
    return cls


def trace_text(record):
    """Program + trace + blank line: the text the tracer was trained on (example + '\\n\\n')."""
    return record.code + "\n" + record.target + "\n\n"


def _encode_trace(tok, record):
    matches = list(tok.regex.finditer(trace_text(record)))
    ids = [tok.ids[m.group()] for m in matches]
    return ids, ids.index(STEP_ID) + 1, [m.start() for m in matches]


# ============================================================================ first divergence
def first_divergence(model, dataset, tokenizer=None, edits=(), batch_size=64, device=None):
    """Teacher-forced trace scoring: hard match and the first wrong token.

    Reproduces tiny_scale/repro/interp.py score_tf (used by `tfeval`): one forward pass over
    program + trace + "\\n\\n"; the prediction at t-1 is compared with every trace token t
    (the final "\\n\\n" included). correct = every trace token right, which equals the hard bit
    of greedy decoding. Per program: first_wrong (position in the trace, counted from the first
    trace token), first_wrong_class (CLASSES), nll (mean over trace tokens).
    Metrics: class_accuracy, first_wrong_histogram. Batches longest first, right padding.

        fd = first_divergence(model, test_rv)
        fd["first_wrong_histogram"]["code_name_end"]
    """
    tok = tokenizer or TinyPyTokenizer(1)
    records = list(dataset)
    enc = [_encode_trace(tok, r) for r in records]
    correct_by_class = np.zeros(len(CLASSES), dtype=np.int64)
    total_by_class = np.zeros(len(CLASSES), dtype=np.int64)
    rows = [None] * len(records)
    for i, logits in teacher_forced(model, [e[0] for e in enc], batch_size, True, edits,
                                    device, min_length=1):
        ids, n_prompt, _ = enc[i]
        targets = np.arange(n_prompt, len(ids))
        ok = logits.argmax(-1).numpy()[targets - 1] == np.array(ids)[targets]
        classes = token_classes(ids, n_prompt)[targets]
        for k in range(len(CLASSES)):
            total_by_class[k] += (classes == k).sum()
            correct_by_class[k] += (ok & (classes == k)).sum()
        lp = logits.log_softmax(-1).numpy()
        nll = float(-lp[targets - 1, np.array(ids)[targets]].mean())
        f = None if ok.all() else int(np.argmin(ok))
        rows[i] = {"index": i, "id": records[i].meta.get("index", i), "correct": bool(ok.all()),
                   "first_wrong": f, "first_wrong_class": None if f is None else CLASSES[classes[f]],
                   "nll": nll, "n_trace_tokens": len(targets)}
    wrong = [r["first_wrong_class"] for r in rows if r["first_wrong_class"]]
    return make_scores(rows, class_accuracy={c: correct_by_class[k] / max(1, total_by_class[k])
                                             for k, c in enumerate(CLASSES)},
                       first_wrong_histogram={c: wrong.count(c) for c in CLASSES})


# ============================================================================ name endings
def name_endings(model, dataset, tokenizer=None, edits=(), batch_size=32, max_len=400,
                 device=None):
    """Does the model know where an identifier ends? Teacher-forced, at every name end.

    Reproduces tiny_scale/repro/generality.py end_decisions + summarise (the "correct name
    endings" of the size table, size_table.py / fig_dose.py). At each trace token of class
    code_name_end / state_name_end, the model predicted from the previous position:
        ends  = the prediction does not start with a letter (it ended the name)
        exact = the prediction is the right token
    A decision whose answer starts with a letter (`if` inside a name) is dropped. The name is
    read from the source text (spaces skipped). Continuation decisions (code/state_name_cont):
    right when the prediction starts with a letter. Programs longer than `max_len` tokens are
    skipped; batches in dataset order.
    One row per end decision: index, name, length, ends (= correct), exact.
    Metrics: end, cont, bal = (end + cont) / 2, exact, end_by_len, n_cont, dropped_if_artefact.

        ne = name_endings(model, test_rvs)
        ne["end"], ne["end_by_len"]["5"]
    """
    tok = tokenizer or TinyPyTokenizer(1)
    ends_classes = (CLASSES.index("code_name_end"), CLASSES.index("state_name_end"))
    cont_classes = (CLASSES.index("code_name_cont"), CLASSES.index("state_name_cont"))
    texts = [trace_text(r) for r in dataset]
    enc = [(i, *_encode_trace(tok, r)) for i, r in enumerate(dataset)]
    enc = [e for e in enc if len(e[1]) <= max_len]
    rows, cont_ok, cont_n, dropped = [], 0, 0, 0
    for j, logits in teacher_forced(model, [e[1] for e in enc], batch_size, False, edits,
                                    device, min_length=1):
        i, ids, n_prompt, starts = enc[j]
        pred, cls = logits.argmax(-1).tolist(), token_classes(ids, n_prompt)
        for t in range(n_prompt, len(ids)):
            if cls[t] in cont_classes:
                cont_n += 1
                cont_ok += pred[t - 1] in LETTER_START
            elif cls[t] in ends_classes:
                if ids[t] in LETTER_START:              # 'if' inside a name: not an end
                    dropped += 1
                    continue
                name = _name_before(texts[i], starts[t])
                rows.append({"index": i, "name": name, "length": len(name),
                             "correct": pred[t - 1] not in LETTER_START,
                             "exact": pred[t - 1] == ids[t]})
    return make_scores(rows, **_endings_summary(rows, cont_ok, cont_n, dropped, len(enc)))


def _name_before(text, k):
    """The lowercase name that ends just before character k (spaces before k skipped)."""
    while k > 0 and text[k - 1] == " ":
        k -= 1
    b = k
    while b > 0 and text[b - 1].islower():
        b -= 1
    return text[b:k]


def _endings_summary(rows, cont_ok, cont_n, dropped, n_snippets):
    end = float(np.mean([r["correct"] for r in rows])) if rows else float("nan")
    cont = cont_ok / max(1, cont_n)
    by_len = {}
    for r in rows:
        by_len.setdefault(r["length"], []).append(r["correct"])
    return {"end": end, "cont": cont, "bal": (cont + end) / 2,
            "exact": float(np.mean([r["exact"] for r in rows])) if rows else float("nan"),
            "n_cont": cont_n, "n_end": len(rows), "n_snippets": n_snippets,
            "dropped_if_artefact": dropped,
            "end_by_len": {str(L): {"n": len(v), "end": float(np.mean(v))}
                           for L, v in sorted(by_len.items())}}
