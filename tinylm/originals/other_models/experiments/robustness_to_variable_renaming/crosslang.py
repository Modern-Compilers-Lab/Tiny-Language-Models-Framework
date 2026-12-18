"""Uses of local variables in several programming languages, for any causal model.

The functions of each language are shown to the model under several namings (views):

  original     the names of the source;
  unseen       random letters of the same length;
  prefixed     the names of the source after an unseen prefix (xq_count): new as strings,
               with their meaning kept;
  swapped      the names of the source, exchanged between the variables: every name is
               familiar and every name misleads;
  letters      a, b, c, ... in order of first appearance;
  h_original   reference tokens (slots.py), each declared with the original name;
  h_unseen     reference tokens declared with the random letters of `unseen`;
  h_prefixed   reference tokens declared with the names of `prefixed`;
  h_swapped    reference tokens declared with the exchanged names;
  slots        reference tokens with no declared spelling: the same text whatever the names.

The last five need a model that has the reference tokens. An item is a use of a local
variable that appeared before, at a place where at least two variables have appeared. The
model reads the function up to the token before the name; it is right when its first choice
is the first token of the name. The same items are measured in every view.

A second measure completes the line through the wrapper: the model continues the text from
the same place until the end of the line, the reference tokens of its output are put back
into names (slots.restore), and the line must be the line of the source.

With --renamings K the functions are also read under K more random renamings, unseen1 ...
unseenK (random letters of the same length, drawn apart from the other namings, so that these
and the items are unchanged), and ensembles of readings are scored (ENSEMBLES): at the place of
an item, the probability of each variable (the probability of the first token of its name in
that reading) and of every other token are averaged over the readings, and the ensemble is
right when the right variable has the highest average. This is what a wrapper that reads the
code several ways and votes per variable would write first.
"""

import argparse
import bisect
import json
import random
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import languages as L  # noqa: E402
import slots as S  # noqa: E402

AS_IS = ("original", "unseen", "prefixed", "swapped", "letters")
DECLARED = dict(h_original="original", h_unseen="unseen", h_prefixed="prefixed", h_swapped="swapped")
VIEWS = AS_IS + tuple(DECLARED) + ("slots",)
# Ensembles of readings, scored when at least two of their readings are measured (see
# ensemble_marks). unseenK are the extra random renamings of --renamings.
ENSEMBLES = dict(
    ens_unseen4=("unseen", "unseen1", "unseen2", "unseen3"),
    ens_unseen8=("unseen",) + tuple("unseen%d" % k for k in range(1, 8)),
    ens_bare_unseen=("slots", "unseen"),
    ens_tokens_unseen=("slots", "h_unseen", "unseen"),
    ens_meaningless=("unseen",) + tuple("unseen%d" % k for k in range(1, 8)) + ("letters", "slots", "h_unseen"),
    # The same without the declared reading, for adapters not trained on declared spellings.
    ens_meaningless_bare=("unseen",) + tuple("unseen%d" % k for k in range(1, 8)) + ("letters", "slots"),
    ens_prefixed=("prefixed", "h_prefixed"),
    ens_original_bare=("original", "slots"),
)
SPACE = " \t\r\n"


def extra_index(view):
    """k for the extra renaming unseenk, else None."""
    if view.startswith("unseen") and view[6:].isdigit():
        return int(view[6:])
    return None
# What the first token of a name may carry before it in the texts with ordinary names, for
# the item to be measured (see prepare).
PLAIN_LEADS = ("", " ")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", required=True, help="folder with one <language>.jsonl per language")
    p.add_argument("--languages", default=",".join(L.LANGUAGES))
    p.add_argument("--out", required=True, help="folder of the results")
    p.add_argument("--views", default=None, help="default: every view that the model allows")
    p.add_argument("--limit", type=int, default=500, help="functions per language")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--lines", type=int, default=300, help="line completions per language (0: none)")
    p.add_argument("--max-new", type=int, default=24)
    p.add_argument("--min-chars", type=int, default=150)
    p.add_argument("--max-chars", type=int, default=6000)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--renamings", type=int, default=0,
                   help="extra random renamings, unseen1 ... unseenK, for the ensembles (7 for all of them)")
    p.add_argument("--bos", action="store_true", help="start every text with the BOS token")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", default="cuda")
    return p


def available_views(tok):
    views = list(AS_IS)
    if S.slot_ids(tok) is not None:
        if S.spelling_ids(tok) is not None:
            views += list(DECLARED)
        views.append("slots")
    return views


def view_texts(code, language, views, seed):
    """For each view the text, the occurrences and the name written for each variable; None
    when the function cannot be used. The names depend on the code and the seed only."""
    occurrences = L.local_occurrences(code, language) if S.clean(code) else None
    if not occurrences:
        return None
    order = L.first_appearance(occurrences)
    if len(order) < 2:
        return None
    taken = L.words(code)
    rng = random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass")) ^ (seed * 0x9E3779B1))
    names = dict(original={n: n for n in order})
    names["unseen"] = L.unseen_mapping(order, taken, rng)
    names["prefixed"] = L.prefix_mapping(order, taken | set(names["unseen"].values()), rng)
    # Every variable takes the name of the next one, in order of first appearance.
    names["swapped"] = dict(zip(order, order[1:] + order[:1]))
    names["letters"] = L.letter_mapping(order, taken)
    for view in views:
        k = extra_index(view)
        if k is not None:
            # A stream of its own, so that adding renamings changes nothing else.
            extra = random.Random(zlib.crc32(code.encode("utf-8", "surrogatepass")) ^ (seed * 0x9E3779B1) ^ (k * 0x85EBCA6B))
            names[view] = L.unseen_mapping(order, taken, extra)
    handles = S.slot_mapping(order)
    out = {}
    for view in views:
        mapping = names[view] if view in names else handles
        if mapping is None:
            return None
        text, spans = L.rename(code, occurrences, mapping, names[DECLARED[view]] if view in DECLARED else None)
        out[view] = (text, spans, mapping)
    return out


def items_of(spans):
    """(occurrence, variables seen before it) for the uses of a variable that appeared
    before, where at least two variables have appeared."""
    seen, out = [], []
    for oi, (_, _, name) in enumerate(spans):
        if name in seen and len(seen) >= 2:
            out.append((oi, list(seen)))
        if name not in seen:
            seen.append(name)
    return out


class Pieces:
    """What the tokenizer does with a name: the text of a token, and the first token of a
    name written after some white space."""

    def __init__(self, tok):
        self.tok, self.text, self.first = tok, {}, {}

    def of(self, token):
        if token not in self.text:
            self.text[token] = self.tok.decode([token])
        return self.text[token]

    def first_token(self, lead, name):
        key = (lead, name)
        if key not in self.first:
            ids = self.tok(lead + name, add_special_tokens=False)["input_ids"]
            self.first[key] = ids[0] if ids else None
        return self.first[key]


def locate(pieces, ids, starts, ends, span, written):
    """(first token, last token, white space carried by the first token) of the name at
    `span`; None when the name does not start a token, is cut, or is tokenized in a way that
    depends on what is around it. `starts` and `ends` are the character offsets of the tokens."""
    start, end = span
    k = bisect.bisect_right(ends, start)
    if k >= len(ids) or starts[k] > start:
        return None
    piece = pieces.of(ids[k])
    bare = piece.lstrip(SPACE)
    if not bare or not written.startswith(bare):
        return None
    lead = piece[: len(piece) - len(bare)]
    if pieces.first_token(lead, written) != ids[k]:
        return None
    last = bisect.bisect_left(starts, end) - 1
    if last < k or ends[last] > end:
        return None
    return k, last, lead


def prepare(tok, pieces, texts, max_len, bos, share=0.6, keep_merged=False):
    """Token ids of every view, the items that can be measured, the number of items lost
    because of a view with reference tokens and the number left out because the name is
    merged with the character before it; or the reason why the function is not used.

    Which functions and items are used must not depend on whether the model has the reference
    tokens, so that models with and without them are compared on the same items: a function
    is kept when its texts with ordinary names take at most `share` of the context (the
    declared spellings then fit too), and an item when its name starts a token in each of
    those texts. A reference token is always one token, so the other views lose nothing; what
    they do lose is counted.

    An item is also left out unless, in every text with ordinary names, the first token of the
    name carries the same white space, nothing or one space. Byte-level vocabularies make one
    token of a tab and the word after it ("\\tcount"); a reference token carries a space and
    nothing else, so after a tab it would follow a tab alone, which no ordinary word does, and
    the model would be told that a reference token comes before it has to choose one. In the
    same way a name that does not merge with the space before it (rare letters) follows a
    space alone in one naming and not in another. With `keep_merged` such items are kept,
    marked "merged", to replay results measured before this rule.

    The extra renamings (unseenK) decide nothing: a reading that does not fit in the context
    is left out of the function, and one that does not place the name of an item as the
    original names do (same white space) is left out of that item (its place is None)."""
    room = max_len - (1 if bos else 0)
    encoded = {}
    for view, (text, spans, mapping) in texts.items():
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if extra_index(view) is not None:
            if len(enc["input_ids"]) <= room:
                offsets = enc["offset_mapping"]
                encoded[view] = (enc["input_ids"], [x for x, _ in offsets], [y for _, y in offsets])
            continue
        if view in AS_IS and len(enc["input_ids"]) > share * room:
            return "too_long"
        if len(enc["input_ids"]) > room:
            return "too_long_with_reference_tokens"
        offsets = enc["offset_mapping"]
        encoded[view] = (enc["input_ids"], [x for x, _ in offsets], [y for _, y in offsets])
    items, lost, merged = [], 0, 0
    first = next(iter(texts))
    for oi, seen in items_of(texts[first][1]):
        here, missing = {}, set()
        for view, (text, spans, mapping) in texts.items():
            if extra_index(view) is not None:
                continue
            ids, starts, ends = encoded[view]
            name = spans[oi][2]
            found = locate(pieces, ids, starts, ends, spans[oi][:2], mapping[name])
            if found is None or (found[0] == 0 and not bos):
                missing.add(view)
                continue
            k, last, lead = found
            candidates = [pieces.first_token(lead, mapping[c]) for c in seen]
            here[view] = dict(k=k, last=last, lead=lead, candidates=candidates, gold=seen.index(name))
        if missing:
            if not missing & set(AS_IS):
                lost += 1
            continue
        leads = {here[view]["lead"] for view in here if view in AS_IS}
        joined = len(leads) > 1 or not leads <= set(PLAIN_LEADS)
        merged += joined
        if joined and not keep_merged:
            continue
        reference = here["original"]["lead"] if "original" in here else min(leads)
        for view, (text, spans, mapping) in texts.items():
            if extra_index(view) is None:
                continue
            here[view] = None
            if view not in encoded:
                continue
            ids, starts, ends = encoded[view]
            name = spans[oi][2]
            found = locate(pieces, ids, starts, ends, spans[oi][:2], mapping[name])
            if found is None or (found[0] == 0 and not bos) or found[2] != reference:
                continue
            k, last, lead = found
            candidates = [pieces.first_token(lead, mapping[c]) for c in seen]
            here[view] = dict(k=k, last=last, lead=lead, candidates=candidates, gold=seen.index(name))
        items.append(dict(oi=oi, n=len(seen), views=here, merged=joined))
    return {v: e[0] for v, e in encoded.items()}, items, lost, merged


def score(logits, ids, place, shift):
    """right: the first choice is the first token of the name; whole: every token of the name
    is the first choice, given the tokens before it; among: the variable whose first token
    has the highest score is the right one."""
    import torch

    k, last = place["k"], place["last"]
    q = k + shift - 1
    predicted = logits[q : last + shift].argmax(-1).tolist()
    target = ids[k : last + 1]
    gold = place["gold"]
    tokens = place["candidates"]
    usable = [c for c, t in enumerate(tokens) if t is not None and (c == gold or t != tokens[gold])]
    best = usable[int(torch.stack([logits[q, tokens[c]] for c in usable]).argmax())]
    return dict(right=predicted[0] == target[0], whole=predicted == target, among=best == gold)


class Votes:
    """An ensemble at the place of one item: the sums, over its readings, of the probability of
    each variable and of every other token. In a reading, a variable has the probability of the
    first token of its name, shared equally among the variables whose names start with the
    same token; the other tokens keep their probabilities."""

    def __init__(self):
        self.variables, self.others, self.count = None, None, 0

    def add(self, row, tokens):
        import torch

        p = torch.softmax(row.float(), -1)
        shared = {}
        for t in tokens:
            if t is not None:
                shared[t] = shared.get(t, 0) + 1
        values = p[torch.tensor([0 if t is None else t for t in tokens], device=p.device)].tolist()
        variables = torch.tensor([0.0 if t is None else v / shared[t] for t, v in zip(tokens, values)])
        others = p.clone()
        if shared:
            others[list(shared)] = 0.0
        if self.count == 0:
            self.variables, self.others = variables, others
        else:
            self.variables += variables
            self.others += others
        self.count += 1

    def marks(self, gold):
        """right: the right variable has the highest average, above every other token; among:
        it is the first among the variables."""
        best = int(self.variables.argmax())
        right = best == gold and float(self.variables[gold]) > float(self.others.max().cpu())
        return dict(right=right, whole=right, among=best == gold)


def rest_of_line(text, start):
    end = text.find("\n", start)
    return text[start : len(text) if end < 0 else end].strip()


def generated_text(tok, ids):
    """The text of the tokens that the model wrote, up to the end-of-text token: a model
    may end the last line of a function with it and not with a new line."""
    ids = list(ids)
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    return tok.decode(ids, skip_special_tokens=False)


def completed(generated, lead, table=None):
    """The line that the model wrote, with the names put back."""
    text = generated if table is None else S.restore(generated, table)
    if lead and text.startswith(lead):
        text = text[len(lead) :]
    return text.split("\n")[0].strip()


def summarize(rows, views):
    """Per view, over the items where it was measured (an extra renaming may miss some)."""
    out = {}
    for view in views:
        got = [r for r in rows if r.get(view) is not None]
        n = len(got)
        if not n:
            out[view] = dict(n=0, accuracy=None, whole=None, among=None, retention=None)
            continue
        right = [r[view]["right"] for r in got]
        kept = [x for x, r in zip(right, got) if r["original"]["right"]] if "original" in views else []
        out[view] = dict(
            n=n,
            accuracy=sum(right) / n,
            whole=sum(r[view]["whole"] for r in got) / n,
            among=sum(r[view]["among"] for r in got) / n,
            retention=sum(kept) / len(kept) if kept else None,
        )
    return out


def mark(result, key):
    """One character per item: 1 right, 0 wrong, - not measured."""
    return "-" if result is None else "01"[bool(result[key])]


def evaluate(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    tok = AutoTokenizer.from_pretrained(a.model)
    views = a.views.split(",") if a.views else available_views(tok)
    unknown = [v for v in views if v not in available_views(tok)]
    if unknown:
        raise ValueError("views not available for this model: %s" % ", ".join(unknown))
    if a.bos and tok.bos_token_id is None:
        raise ValueError("--bos needs a tokenizer with a BOS token")
    # Lines are written in the main readings only; the extra renamings serve the ensembles.
    main_views = list(views)
    views = main_views + ["unseen%d" % k for k in range(1, a.renamings + 1)]
    ensembles = {name: members for name, members in ENSEMBLES.items() if all(m in views for m in members)}
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(a.device).eval()
    pieces = Pieces(tok)
    shift = 1 if a.bos else 0
    start = [tok.bos_token_id] if a.bos else []

    class EndOfLine(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return "\n" in pieces.of(int(input_ids[0, -1]))

    report = dict(model=str(a.model), views=views, bos=bool(a.bos), max_len=a.max_len, seed=a.seed,
                  min_chars=a.min_chars, max_chars=a.max_chars, ensembles=ensembles, languages={})
    scored = views + list(ensembles)
    items_report = {}
    t0 = time.time()
    for language in [x for x in a.languages.split(",") if x]:
        rows, lines, owners, line_owners = [], [], [], []
        chosen_lines = 0
        counts = dict(read=0, no_variables=0, too_long=0, too_long_with_reference_tokens=0, no_items=0,
                      items_lost_to_reference_tokens=0, items_after_a_merged_prefix=0,
                      lines_after_a_merged_prefix=0, functions=0)
        candidates_per_item = []
        rng = random.Random(a.seed)
        with open(Path(a.data_dir) / (language + ".jsonl"), encoding="utf-8") as f:
            for line in f:
                if counts["functions"] >= a.limit:
                    break
                code = json.loads(line)["code"]
                if not a.min_chars <= len(code) <= a.max_chars:
                    continue
                counts["read"] += 1
                texts = view_texts(code, language, views, a.seed)
                if texts is None:
                    counts["no_variables"] += 1
                    continue
                ready = prepare(tok, pieces, texts, a.max_len, a.bos, keep_merged=True)
                if isinstance(ready, str):
                    counts[ready] += 1
                    continue
                encoded, every, lost, merged = ready
                counts["items_lost_to_reference_tokens"] += lost
                counts["items_after_a_merged_prefix"] += merged
                if not every:
                    counts["no_items"] += 1
                    continue
                # The rule on merged prefixes removes items, not functions, and the place of a
                # line is drawn among all items, as crossfilter.py does with older results.
                counts["functions"] += 1
                items = [item for item in every if not item["merged"]]
                results = [dict() for _ in items]
                votes = [{name: Votes() for name in ensembles} for _ in items]
                for view in views if items else ():
                    if view not in encoded:
                        for result in results:
                            result[view] = None
                        continue
                    ids = encoded[view]
                    with torch.no_grad():
                        logits = model(torch.tensor([start + ids], device=a.device)).logits[0].float()
                    for item, result, vote in zip(items, results, votes):
                        place = item["views"][view]
                        result[view] = None if place is None else score(logits, ids, place, shift)
                        if place is None:
                            continue
                        for name, members in ensembles.items():
                            if view in members:
                                vote[name].add(logits[place["k"] + shift - 1], place["candidates"])
                    del logits
                for item, result, vote in zip(items, results, votes):
                    gold = next(p for p in item["views"].values() if p is not None)["gold"]
                    for name in ensembles:
                        result[name] = vote[name].marks(gold)
                rows += results
                owners += [counts["read"]] * len(items)
                candidates_per_item += [item["n"] for item in items]
                # Line completion at one item of the function, while lines are wanted.
                item = None
                if chosen_lines < a.lines:
                    chosen_lines += 1
                    item = rng.choice(every)
                    if item["merged"]:
                        counts["lines_after_a_merged_prefix"] += 1
                        item = None
                if item is not None:
                    row = {}
                    for view in main_views:
                        text, spans, mapping = texts[view]
                        place = item["views"][view]
                        twin = DECLARED.get(view, "original" if view == "slots" else view)
                        prefix = torch.tensor([start + encoded[view][: place["k"]]], device=a.device)
                        with torch.no_grad():
                            out = model.generate(
                                prefix, max_new_tokens=a.max_new, do_sample=False,
                                stopping_criteria=StoppingCriteriaList([EndOfLine()]),
                                pad_token_id=tok.eos_token_id,
                            )
                        generated = generated_text(tok, out[0, prefix.shape[1] :].tolist())
                        table = None
                        if view in DECLARED or view == "slots":
                            names = texts[twin][2] if twin in texts else {n: n for n in mapping}
                            table = {handle: names[name] for name, handle in mapping.items()}
                        wanted_text, wanted_spans = (texts[twin][0], texts[twin][1]) if twin in texts else (None, None)
                        if wanted_text is None:
                            continue
                        wanted = rest_of_line(wanted_text, wanted_spans[item["oi"]][0])
                        row[view] = completed(generated, place["lead"], table) == wanted
                    lines.append(row)
                    line_owners.append(counts["read"])
                if counts["functions"] % 50 == 0:
                    print("  %s: %d functions, %d items (%.1f min)" % (language, counts["functions"], len(rows),
                                                                    (time.time() - t0) / 60), flush=True)
        if not rows:
            raise ValueError("No usable function for %s" % language)
        summary = summarize(rows, scored)
        for view in scored:
            got = [r[view] for r in lines if view in r]
            summary[view]["line"] = sum(got) / len(got) if got else None
            summary[view]["n_lines"] = len(got)
        report["languages"][language] = dict(
            counts=counts,
            n_items=len(rows),
            chance=sum(1 / n for n in candidates_per_item) / len(rows),
            mean_candidates=sum(candidates_per_item) / len(rows),
            summary=summary,
        )
        items_report[language] = dict(
            function=owners,
            candidates=candidates_per_item,
            views={view: {key: "".join(mark(r[view], key) for r in rows) for key in ("right", "whole", "among")}
                   for view in scored},
            line_function=line_owners,
            lines={view: "".join("01"[bool(r[view])] for r in lines) for view in main_views
                   if all(view in r for r in lines)},
        )
        for view in scored:
            s = summary[view]
            if not s["n"]:
                continue
            print("%-10s %-17s first token %.3f | whole name %.3f | among the variables %.3f | line %s | n %d"
                  % (language, view, s["accuracy"], s["whole"], s["among"],
                     "-" if s["line"] is None else "%.3f" % s["line"], s["n"]), flush=True)
    report["minutes"] = (time.time() - t0) / 60
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crosslang.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # One character per item: the functions (by their rank in the file) and what was right.
    (out / "crosslang_items.json").write_text(json.dumps(items_report) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    evaluate(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
