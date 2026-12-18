"""Short-name arms and the ending-rate measure of the code-only experiments (ICLR Table 10).

Follows the original definitions; the
producing scripts (tinycode_eval.py, tinycode_cross.py) were not available when this was written.
Library candidate: `ending_rates` (a teacher-forced "where does a renamed name go wrong" measure
for code-only models), and `Redraw` (a length-preserving name policy over weighted pools).
"""
import random
import string
from collections import Counter

from codelab.evaluate.kinds import teacher_forced

LETTERS = string.ascii_lowercase


def names_by_length(dataset):
    """{length: Counter(name -> number of programs that use it)} over the variable spans."""
    found = {}
    for record in dataset:
        for name in {s.name for s in record.spans_of("variable")}:
            found.setdefault(len(name), Counter())[name] += 1
    return found


def random_names(length, n, exclude, rng):
    """n distinct lowercase strings of `length` letters, none in `exclude`, none containing 'if'."""
    out = []
    while len(out) < n:
        s = "".join(rng.choice(LETTERS) for _ in range(length))
        if s not in exclude and "if" not in s and s not in out:
            out.append(s)
    return out


class Redraw:
    """Name policy: every variable whose name has a length in `pools` gets a name drawn from
    pools[length] = (names, weights), consistently within a program; other names are kept."""

    def __init__(self, pools, seed=0):
        self.pools, self.rng = pools, random.Random(seed)

    def choose_all(self, ids, context):
        old, out, taken = context["old_names"], {}, set(context["used"]) - set(context["old_names"].values())
        for v in ids:
            pool = self.pools.get(len(old[v]))
            if pool is None:
                out[v] = old[v]
                continue
            names, weights = pool
            for _ in range(1000):
                name = self.rng.choices(names, weights)[0]
                if name not in taken:
                    break
            out[v] = name
            taken.add(name)
        return out


def locate(pred, ids, start, end):
    """loc of one name occurrence spanning tokens [start, end): 0 correct, 1 first token wrong,
    2 a later token wrong, 3 every token right but the token after the name wrong (= ending)."""
    for t in range(start, end + 1):
        if pred[t - 1] != ids[t]:
            return 1 if t == start else (2 if t < end else 3)
    return 0


def occurrences(tok, text, record, offset):
    """(length, start token, end token) of every later use of a variable in `record`, whose code
    starts at character `offset` of `text`."""
    out = []
    for s in record.spans_of("variable"):
        if s.occurrence and s.occurrence > 0:
            a = len(tok.tokenize(text[:offset + s.start]))
            b = len(tok.tokenize(text[:offset + s.end]))
            out.append((s.end - s.start, a, b))
    return out


def ending_rates(model, tok, originals, renamed, fillers, batch_size=16):
    """Per name occurrence: loc on the original and on the renamed program (two unrelated
    programs before it). Returns a list of dicts (length, loc_original, loc_renamed).

    Text: filler + "\n\n" + filler + "\n\n" + program + "\n\n", as the printed scorer
    (tinycode_eval.py --context-progs 2) and as training ("\n\n" separates programs; Record.code
    has no trailing newline). With single "\n" separators the token after a program's last name
    is "\n" instead of "\n\n" and the last occurrence falls off the text (17 Dec: 796 of 8,326
    occurrences lost, outcomes changed on ~5,100 of the rest)."""
    texts, items = [], []
    for i, (orig, ren) in enumerate(zip(originals, renamed)):
        before = fillers[i % len(fillers)].code + "\n\n" + fillers[(i + 1) % len(fillers)].code + "\n\n"
        for which, rec in (("original", orig), ("renamed", ren)):
            text = before + rec.code + "\n\n"
            texts.append(tok.encode(text))
            items.append((i, which, occurrences(tok, text, rec, len(before))))
    locs = {}
    for k, logits in teacher_forced(model, texts, batch_size=batch_size):
        i, which, occ = items[k]
        pred = logits.argmax(-1).tolist()
        locs[(i, which)] = [(L, locate(pred, texts[k], a, b)) for L, a, b in occ if b < len(texts[k])]
    rows = []
    for i in range(len(originals)):
        for (L, lo), (_, lr) in zip(locs[(i, "original")], locs[(i, "renamed")]):
            rows.append(dict(program=i, length=L, loc_original=lo, loc_renamed=lr))
    return rows
