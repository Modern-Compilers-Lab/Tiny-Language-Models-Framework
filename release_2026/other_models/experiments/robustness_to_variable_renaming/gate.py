"""Gate: decide, without knowing the training data, whether the names of the code are ones the
model expects, so that a wrapper knows when to send the code to the published model as it is and
when to read it through the reference tokens.

The failure is that the model cannot start a name it does not expect. So the published model
itself is asked how much it expects each name: at the place where a local variable first
appears (its declaration), the log-probability of the first token of the name, and the mean
log-probability of the tokens of the name, given the text before it. An item (a use of a
variable, as in crosslang.py) then gets the lowest of these over the variables that appeared
before it, that is, over the names the wrapper has already seen when it has to decide. Nothing
after the item is used.

The functions, namings and items are those of crosslang.py with the same options (it calls the
same functions), so that the results line up item by item with crosslang_items.json of the same
model; report_gate in make_solution_v2.py checks this and refuses otherwise.

Writes <out>/gate.json: per language, the function of each item, its number of candidates, and per
naming the four scores of the item (SCORES: lowest or average over the names seen, of the
first-token or of the mean log-probability).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crosslang as C  # noqa: E402

NAMINGS = ("original", "unseen", "prefixed", "swapped")


def declarations(spans):
    """Index of the first occurrence of each variable, in order of first appearance."""
    first, order = {}, []
    for oi, (_, _, name) in enumerate(spans):
        if name not in first:
            first[name] = oi
            order.append(name)
    return [first[n] for n in order]


def name_tokens(starts, ends, span):
    """Tokens that overlap the characters of a name."""
    s, e = span
    return [k for k, (a, b) in enumerate(zip(starts, ends)) if a < e and b > s]


def scores_of(logprobs, ids, tokens, shift):
    """(log p of the first token, mean log p of the tokens) of a name; None when the name starts
    the text (nothing predicts it)."""
    usable = [k for k in tokens if k + shift - 1 >= 0]
    if not usable or usable[0] != tokens[0]:
        return None
    values = [float(logprobs[k + shift - 1, ids[k]]) for k in usable]
    return values[0], sum(values) / len(values)


SCORES = ("lowest_first", "lowest_mean", "average_first", "average_mean")


def lowest(values, n):
    """The scores of SCORES over the first n declarations (None ignored): the lowest and the
    average, over the names, of the first-token and of the mean log-probability."""
    got = [v for v in values[:n] if v is not None]
    if not got:
        return None
    return [min(v[0] for v in got), min(v[1] for v in got),
            sum(v[0] for v in got) / len(got), sum(v[1] for v in got) / len(got)]


def evaluate(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(a.device).eval()
    pieces = C.Pieces(tok)
    shift = 1 if a.bos else 0
    start = [tok.bos_token_id] if a.bos else []
    report = dict(model=str(a.model), seed=a.seed, limit=a.limit, namings=NAMINGS, scores=SCORES, languages={})
    t0 = time.time()
    for language in [x for x in a.languages.split(",") if x]:
        function, candidates, per = [], [], {v: [] for v in NAMINGS}
        read = used = 0
        with open(Path(a.data_dir) / (language + ".jsonl"), encoding="utf-8") as f:
            for line in f:
                if used >= a.limit:
                    break
                code = json.loads(line)["code"]
                if not a.min_chars <= len(code) <= a.max_chars:
                    continue
                read += 1
                # The same views as crosslang.py for a model without reference tokens: they
                # decide which functions and items are used.
                texts = C.view_texts(code, language, list(C.AS_IS), a.seed)
                if texts is None:
                    continue
                ready = C.prepare(tok, pieces, texts, a.max_len, a.bos, keep_merged=True)
                if isinstance(ready, str):
                    continue
                encoded, every, _, _ = ready
                if not every:
                    continue
                used += 1
                items = [item for item in every if not item["merged"]]
                for naming in NAMINGS:
                    text, spans, mapping = texts[naming]
                    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                    ids = enc["input_ids"]
                    assert ids == encoded[naming], "tokenization differs from crosslang.prepare"
                    starts = [x for x, _ in enc["offset_mapping"]]
                    ends = [y for _, y in enc["offset_mapping"]]
                    with torch.no_grad():
                        logits = model(torch.tensor([start + ids], device=a.device)).logits[0].float()
                    logprobs = torch.log_softmax(logits, -1)
                    values = [scores_of(logprobs, ids, name_tokens(starts, ends, spans[oi][:2]), shift)
                              for oi in declarations(spans)]
                    del logits, logprobs
                    # The candidates of an item are the first n variables in order of appearance.
                    per[naming] += [lowest(values, item["n"]) for item in items]
                function += [read] * len(items)
                candidates += [item["n"] for item in items]
                if used % 100 == 0:
                    print("  %s: %d functions, %d items (%.1f min)" % (language, used, len(function),
                                                                    (time.time() - t0) / 60), flush=True)
        report["languages"][language] = dict(function=function, candidates=candidates, scores=per)
        print("%s: %d functions, %d items" % (language, used, len(function)), flush=True)
    report["minutes"] = (time.time() - t0) / 60
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
    return report


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--languages", default=",".join(C.L.LANGUAGES))
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--min-chars", type=int, default=150)
    p.add_argument("--max-chars", type=int, default=6000)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--bos", action="store_true")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", default="cuda")
    return p


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
