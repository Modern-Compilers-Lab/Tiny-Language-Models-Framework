"""Recency, moved: does the order of the last uses of two variables change the name-agnostic term?

A decision is the first token of a use of the local a that occurred earlier in the function; b is
another candidate. Take the line of the last earlier use of a and the line of the last earlier use
of b. The earlier of the two lines, a simple statement, is moved next to the later one: once just
before it ("keep": the original order of the two) and once just after it ("swap"). The two texts
have the same lines, the same uses of every variable, the same names and the same decision line;
they differ only in the order of two adjacent statements, so in one a was used last and in the
other b. Each text, and the original code, is scored with its names and with the names of a and b
exchanged, which gives the name-agnostic term A and the name-dependent term D of the pair, as in
routes.py:

  p = z(a) - z(b),   A = (p + p_exchanged) / 2,   D = (p - p_exchanged) / 2.

The two statements must be single-line siblings of one block, not control flow and not a
docstring; the earlier one must not hold the other variable, and no local variable of the earlier
one may occur on the later one or on any line between them. Moving it then crosses no other use of
its variables, and the three texts compute the same through the locals.

--placebo adds the control: the two adjacent statements nearest the decision that hold neither a
nor b (single-line siblings sharing no local variable) swapped, with and without the exchange. The
order and the distance of the uses of a and b stay as they are; only the written order of the code
changes. Only the pairs that have such statements are kept, with their six texts and the two of
the control. Writes <out>/recency_placebo_items.npz and <out>/recency_placebo.json.

--dry builds the pairs without a model and prints counts and examples. Otherwise writes
<out>/recency_items.npz and <out>/recency.json.
"""

import argparse
import ast
import bisect
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(os.environ.get("REPO", Path.cwd()))
EXPERIMENT = (
    REPO / "tinylm/originals/other_models/experiments/robustness_to_variable_renaming"
)
sys.path.insert(0, str(EXPERIMENT))

import env  # noqa: E402  (puts tinylm/originals/ on the path)

DM = env.lib_module("decmech")
W = env.lib_module("whyscale")

COMPOUND = tuple(
    getattr(ast, name)
    for name in (
        "FunctionDef",
        "AsyncFunctionDef",
        "ClassDef",
        "If",
        "For",
        "AsyncFor",
        "While",
        "With",
        "AsyncWith",
        "Try",
        "TryStar",
        "Match",
    )
    if hasattr(ast, name)
)
FLOW = (
    ast.Return,
    ast.Raise,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Global,
    ast.Nonlocal,
)
TEXTS = ("orig", "keep", "swap")


def simple_statements(tree):
    """Line -> (block, node) for the movable statements: single-line, simple, not control flow,
    not a docstring, alone on their line. `block` identifies the statement list that holds it."""
    out, starts = {}, Counter()
    for parent in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(parent, field, None)
            if not isinstance(block, list):
                continue
            for s in block:
                if not isinstance(s, ast.stmt):
                    continue
                starts[s.lineno] += 1
                if isinstance(s, COMPOUND + FLOW) or s.lineno != s.end_lineno:
                    continue
                if (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant)
                    and isinstance(s.value.value, str)
                ):
                    continue
                out[s.lineno] = ((id(parent), field), s)
    return {line: v for line, v in out.items() if starts[line] == 1}


def line_of(starts, x):
    return bisect.bisect_right(starts, x)


def normal(text):
    try:
        return ast.unparse(ast.parse(text)) == text
    except SyntaxError:
        return False


def view_of(src, text, names, a, b, exchange):
    """The text, or its version with the names of a and b exchanged, and the occurrence spans
    keyed by variable (the original names). None when a check fails."""
    if not exchange:
        spans = DM.occurrences(text, text, names)
        return (text, spans) if spans else None
    mapping = {a: b, b: a}
    out = W._real6_apply(text, mapping)
    if not W._alpha_ok(text, out, mapping):
        return None
    spans = DM.occurrences(text, out, names)
    base = DM.occurrences(text, text, names)
    if not spans or not base or [k for _, _, k in spans] != [k for _, _, k in base]:
        return None
    if DM.segments(out, spans) != DM.segments(text, base):
        return None
    return out, spans


def decision_index(spans, a, k):
    """Index of the (k+1)-th occurrence of a."""
    idx = [i for i, s in enumerate(spans) if s[2] == a]
    return idx[k] if k < len(idx) else None


def last_lines(text, spans, dec):
    """Line of the last occurrence of every variable before the occurrence `dec`, and the counts."""
    starts = DM._line_starts(text)
    last, count = {}, Counter()
    for x, _, key in spans[:dec]:
        last[key] = line_of(starts, x)
        count[key] += 1
    return last, count


def structural_pairs(rec, counts):
    """Every (decision, b) whose two last-use lines can be moved next to each other."""
    src, names = rec["src"], list(rec["names"])
    try:
        tree = ast.parse(src)
    except SyntaxError:
        counts["unparsable"] += 1
        return []
    if not normal(src):
        counts["source_not_normal"] += 1
        return []
    occ = DM.occurrences(src, src, names)
    if not occ:
        counts["no_occurrences"] += 1
        return []
    starts = DM._line_starts(src)
    lines = [line_of(starts, x) for x, _, _ in occ]
    simple = simple_statements(tree)
    keys_on = {}
    for j, (_, _, key) in enumerate(occ):
        keys_on.setdefault(lines[j], set()).add(key)
    out = []
    for oi, (_, _, a) in enumerate(occ):
        before = occ[:oi]
        if a not in {k for _, _, k in before}:
            continue
        last = {}
        for j in range(oi):
            last[occ[j][2]] = j
        la, ldec = lines[last[a]], lines[oi]
        k_dec = sum(1 for _, _, k in before if k == a)
        for b, jb in last.items():
            if b == a:
                continue
            counts["candidate_pairs"] += 1
            lb = lines[jb]
            if la >= ldec or lb >= ldec:
                counts["reject_last_use_on_decision_line"] += 1
                continue
            if la == lb:
                counts["reject_same_line"] += 1
                continue
            e, t = min(la, lb), max(la, lb)
            if e not in simple or t not in simple:
                counts["reject_not_simple_statement"] += 1
                continue
            if simple[e][0] != simple[t][0]:
                counts["reject_not_same_block"] += 1
                continue
            other = b if e == la else a
            if other in keys_on[e]:
                counts["reject_earlier_line_holds_both"] += 1
                continue
            if keys_on[e] & keys_on[t]:
                counts["reject_shared_variable"] += 1
                continue
            # Moving the earlier line down must not carry it past another use of its own
            # variables: the three texts then compute the same through the locals.
            if any(keys_on[e] & keys_on.get(line, set()) for line in range(e + 1, t)):
                counts["reject_crosses_a_use"] += 1
                continue
            counts["structural"] += 1
            out.append(
                dict(
                    oi=oi,
                    a=a,
                    b=b,
                    k_dec=k_dec,
                    e=e,
                    t=t,
                    ldec=ldec,
                    moved="a" if e == la else "b",
                )
            )
    return out


def realise(rec, pair, counts):
    """The six texts of a pair, checked; None when a check fails."""
    src, names = rec["src"], list(rec["names"])
    a, b, e, t = pair["a"], pair["b"], pair["e"], pair["t"]
    lines = src.split("\n")
    rest = lines[: e - 1] + lines[e:]
    j = t - 2  # index of the later line once the earlier one is removed
    keep = "\n".join(rest[:j] + [lines[e - 1]] + rest[j:])
    swap = "\n".join(rest[: j + 1] + [lines[e - 1]] + rest[j + 1 :])
    if not normal(keep) or not normal(swap):
        counts["reject_moved_not_normal"] += 1
        return None
    base = {"orig": src, "keep": keep, "swap": swap}
    texts = {}
    ref_last = ref_count = None
    dec_line = lines[pair["ldec"] - 1]
    starts0 = DM._line_starts(src)
    occ0 = DM.occurrences(src, src, names)
    dec_col = occ0[pair["oi"]][0] - starts0[pair["ldec"] - 1]
    for name, text in base.items():
        for exchange in (False, True):
            got = view_of(src, text, names, a, b, exchange)
            if got is None:
                counts["reject_exchange_check"] += 1
                return None
            out, spans = got
            dec = decision_index(spans, a, pair["k_dec"])
            if dec is None:
                counts["reject_decision_lost"] += 1
                return None
            # The decision is the same use of a, on the same line, at the same column.
            starts = DM._line_starts(out)
            x = spans[dec][0]
            row = line_of(starts, x)
            if not exchange and (
                out.split("\n")[row - 1] != dec_line or x - starts[row - 1] != dec_col
            ):
                counts["reject_decision_moved"] += 1
                return None
            if name == "orig" and not exchange and dec != pair["oi"]:
                counts["reject_decision_index"] += 1
                return None
            last, count = last_lines(out, spans, dec)
            if ref_count is None:
                ref_count, ref_last = count, last
            elif count != ref_count or set(last) != set(ref_last):
                counts["reject_counts_changed"] += 1
                return None
            texts[name + ("_x" if exchange else "")] = dict(
                text=out, spans=spans, dec=dec, last=last
            )
    # Who was used last, in each text.
    for name in TEXTS:
        last = texts[name]["last"]
        texts[name]["a_last"] = last[a] > last[b]
    want = {
        "orig": pair["moved"] == "b",
        "keep": pair["moved"] == "b",
        "swap": pair["moved"] == "a",
    }
    if any(texts[name]["a_last"] != want[name] for name in TEXTS):
        counts["reject_order_unexpected"] += 1
        return None
    counts["realised"] += 1
    return texts


def placebo(rec, pair, counts):
    """The control: the two adjacent statements nearest the decision that hold neither a nor b
    (single-line siblings, sharing no local variable) swapped, and the original code; each with the
    names of a and b exchanged. None when the function has no such statements."""
    src, names = rec["src"], list(rec["names"])
    a, b = pair["a"], pair["b"]
    tree = ast.parse(src)
    simple = simple_statements(tree)
    occ = DM.occurrences(src, src, names)
    starts = DM._line_starts(src)
    keys_on = {}
    for x, _, key in occ:
        keys_on.setdefault(line_of(starts, x), set()).add(key)
    lines = src.split("\n")
    for first in range(pair["ldec"] - 2, 0, -1):
        second = first + 1
        if (
            first not in simple
            or second not in simple
            or simple[first][0] != simple[second][0]
        ):
            continue
        if lines[first - 1].strip() == lines[second - 1].strip():
            continue
        k1, k2 = keys_on.get(first, set()), keys_on.get(second, set())
        if {a, b} & (k1 | k2) or k1 & k2:
            continue
        swapped = "\n".join(
            lines[: first - 1] + [lines[second - 1], lines[first - 1]] + lines[second:]
        )
        if not normal(swapped):
            continue
        texts, ref = {}, None
        for name, text in (("orig", src), ("plac", swapped)):
            for exchange in (False, True):
                got = view_of(src, text, names, a, b, exchange)
                if got is None:
                    break
                out, spans = got
                dec = decision_index(spans, a, pair["k_dec"])
                if dec is None:
                    break
                last, count = last_lines(out, spans, dec)
                key = (count, last[a], last[b])
                if ref is None:
                    ref = key
                elif key != ref:
                    break
                texts[name + ("_x" if exchange else "")] = dict(
                    text=out, spans=spans, dec=dec, last=last
                )
            else:
                continue
            break
        if len(texts) == 4:
            counts["placebo"] += 1
            return {k: v for k, v in texts.items() if k.startswith("plac")}, pair[
                "ldec"
            ] - second
        counts["placebo_check_failed"] += 1
    counts["placebo_none"] += 1
    return None


def build(recs, limit, per_function, seed, counts):
    pairs = []
    for f, rec in enumerate(recs[:limit]):
        rng = random.Random("recency|%d|%d" % (seed, f))
        cands = structural_pairs(rec, counts)
        rng.shuffle(cands)
        kept = 0
        for pair in cands:
            if kept >= per_function:
                break
            texts = realise(rec, pair, counts)
            if texts is None:
                continue
            o = texts["orig"]
            before = [s[2] for s in o["spans"][: o["dec"]]]
            pair.update(
                f=f,
                texts=texts,
                gap=pair["t"] - pair["e"] - 1,
                to_dec=pair["ldec"] - pair["t"],
                n_a=before.count(pair["a"]),
                n_b=before.count(pair["b"]),
                n_cand=len(o["last"]),
            )
            pairs.append(pair)
            kept += 1
        if kept:
            counts["functions_with_pairs"] += 1
    return pairs


def show(pair):
    print("=" * 100)
    print(
        "f=%d a=%s b=%s moved the line of %s (lines %d and %d, decision line %d)"
        % (
            pair["f"],
            pair["a"],
            pair["b"],
            pair["moved"],
            pair["e"],
            pair["t"],
            pair["ldec"],
        )
    )
    top = min(pair["e"], pair["t"])
    if "plac_dist" in pair:
        top = min(top, pair["ldec"] - pair["plac_dist"] - 1)
        print(
            "control: lines %d and %d swapped"
            % (pair["ldec"] - pair["plac_dist"] - 1, pair["ldec"] - pair["plac_dist"])
        )
    for name in [
        n
        for n in ("orig", "keep", "swap", "swap_x", "plac", "plac_x")
        if n in pair["texts"]
    ]:
        v = pair["texts"][name]
        x = v["spans"][v["dec"]][0]
        lines = v["text"][:x].split("\n")
        lo = max(0, top - 2)
        print("--- %s (a used last: %s)" % (name, v.get("a_last", "-")))
        print("\n".join(lines[lo:]) + "\u2038")


# --------------------------------------------------------------------------------------------
# Scoring


def encode(tok, text, spans, dec, bos, max_len):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    if bos:
        ids, offs = [tok.bos_token_id] + ids, [(0, 0)] + offs
    _, lay, _ = DM.token_layout(text, offs, spans)
    c = lay[dec]
    if (
        not c["name_ok"]
        or not c["cover"]
        or c["cover"][0] < 1
        or c["cover"][-1] + 1 >= min(len(ids), max_len)
    ):
        return None
    q = c["cover"][0] - 1
    return ids[: q + 1], ids[c["cover"][0]]


def sequences(tok, pairs, bos, max_len, counts):
    """One sequence per (pair, text): the tokens up to the decision, and the first token of
    every candidate there (the actual one for a). Pairs with any text that fails are dropped."""
    from pointer import tokens_here

    rows, kept = [], []
    for pair in pairs:
        mine = []
        for name, v in pair["texts"].items():
            got = encode(tok, v["text"], v["spans"], v["dec"], bos, max_len)
            if got is None:
                break
            ids, gold = got
            x = v["spans"][v["dec"]][0]
            keys = list(v["last"])
            strings = {}
            for sx, sy, key in v["spans"]:
                strings.setdefault(key, v["text"][sx:sy])
            toks = tokens_here(tok, v["text"], x, [strings[k] for k in keys])
            toks[keys.index(pair["a"])] = gold
            if toks[keys.index(pair["b"])] is None:
                break
            mine.append(
                dict(
                    pair=len(kept), text=name, ids=ids, gold=gold, keys=keys, toks=toks
                )
            )
        else:
            rows += mine
            kept.append(pair)
            continue
        counts["dropped_at_tokens"] += 1
    return rows, kept


def score(model, rows, batch, device):
    import torch

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    pad = 0
    for s in range(0, len(order), batch):
        chunk = [rows[i] for i in order[s : s + batch]]
        size = max(len(r["ids"]) for r in chunk)
        ids = torch.full((len(chunk), size), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), size), dtype=torch.long)
        for j, r in enumerate(chunk):
            ids[j, : len(r["ids"])] = torch.tensor(r["ids"])
            mask[j, : len(r["ids"])] = 1
        ids, mask = ids.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
        last = mask.sum(1) - 1
        out = logits[torch.arange(len(chunk), device=device), last].float()
        for j, r in enumerate(chunk):
            row = out[j]
            z = [float(row[t]) if t is not None else float("nan") for t in r["toks"]]
            r["z"] = z
            r["right"] = int(row.argmax()) == r["gold"]


def arrays(pairs, rows):
    import numpy as np

    n = len(pairs)
    names = list(pairs[0]["texts"]) if pairs else []
    out = dict(
        f=np.array([p["f"] for p in pairs], dtype=np.int32),
        oi=np.array([p["oi"] for p in pairs], dtype=np.int32),
        moved=np.array([p["moved"] for p in pairs]),
        gap=np.array([p["gap"] for p in pairs], dtype=np.int16),
        to_dec=np.array([p["to_dec"] for p in pairs], dtype=np.int16),
        n_a=np.array([p["n_a"] for p in pairs], dtype=np.int16),
        n_b=np.array([p["n_b"] for p in pairs], dtype=np.int16),
        n_cand=np.array([p["n_cand"] for p in pairs], dtype=np.int16),
        a=np.array([p["a"] for p in pairs]),
        b=np.array([p["b"] for p in pairs]),
        plac_dist=np.array([p.get("plac_dist", -1) for p in pairs], dtype=np.int16),
    )
    for name in names:
        for key in ("z_a", "z_b", "z_other"):
            out["%s.%s" % (name, key)] = np.full(n, np.nan, dtype=np.float32)
        out[name + ".right"] = np.zeros(n, dtype=bool)
        out[name + ".among"] = np.zeros(n, dtype=bool)
        out[name + ".len"] = np.zeros(n, dtype=np.int16)
    for r in rows:
        i, name, z = r["pair"], r["text"], r["z"]
        p = pairs[i]
        ia, ib = r["keys"].index(p["a"]), r["keys"].index(p["b"])
        others = [v for k, v in enumerate(z) if k != ia and not math.isnan(v)]
        out[name + ".z_a"][i] = z[ia]
        out[name + ".z_b"][i] = z[ib]
        out[name + ".z_other"][i] = max(others) if others else np.nan
        out[name + ".right"][i] = r["right"]
        out[name + ".among"][i] = all(
            z[ia] > v for k, v in enumerate(z) if k != ia and not math.isnan(v)
        )
        out[name + ".len"][i] = len(r["ids"])
    return out


def terms(z, name):
    p = z[name + ".z_a"] - z[name + ".z_b"]
    px = z[name + "_x.z_a"] - z[name + "_x.z_b"]
    return (p + px) / 2, (p - px) / 2


def summary(z, boot=400, seed=0):
    """A and D in the text where a was used last minus the text where b was; resampled by
    function."""
    import numpy as np

    A = {t: terms(z, t)[0] for t in TEXTS}
    D = {t: terms(z, t)[1] for t in TEXTS}
    moved_b = z["moved"] == "b"
    a_last = {
        "A": np.where(moved_b, A["keep"], A["swap"]),
        "D": np.where(moved_b, D["keep"], D["swap"]),
    }
    b_last = {
        "A": np.where(moved_b, A["swap"], A["keep"]),
        "D": np.where(moved_b, D["swap"], D["keep"]),
    }
    fns = np.unique(z["f"])
    index = {f: np.flatnonzero(z["f"] == f) for f in fns}
    rng = np.random.default_rng(seed)
    out = dict(pairs=int(len(z["f"])), functions=int(len(fns)))
    for term in ("A", "D"):
        diff = a_last[term] - b_last[term]
        draws = []
        for _ in range(boot):
            pick = np.concatenate([index[f] for f in rng.choice(fns, len(fns))])
            draws.append(float(np.mean(diff[pick])))
        out[term] = dict(
            effect=float(np.mean(diff)),
            lo=float(np.percentile(draws, 2.5)),
            hi=float(np.percentile(draws, 97.5)),
            a_last=float(np.mean(a_last[term])),
            b_last=float(np.mean(b_last[term])),
            orig=float(np.mean(A["orig"] if term == "A" else D["orig"])),
        )
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True, help="folder with real6_corpus.json")
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--per-function", type=int, default=4)
    p.add_argument("--max-len", type=int, default=320)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--bos", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--placebo",
        action="store_true",
        help="the control: two adjacent statements holding neither a nor b swapped",
    )
    p.add_argument("--dry", action="store_true", help="build the pairs only; no model")
    p.add_argument("--show", type=int, default=0, help="--dry: examples to print")
    a = p.parse_args(argv)
    with open(Path(a.corpus) / "real6_corpus.json") as fh:
        recs = json.load(fh)["recs"][: a.n]
    counts = Counter()
    t0 = time.time()
    pairs = build(recs, a.limit, a.per_function, a.seed, counts)
    print(
        "%d pairs from %d functions (%.1f s); %s"
        % (
            len(pairs),
            min(a.limit, len(recs)),
            time.time() - t0,
            dict(sorted(counts.items())),
        ),
        flush=True,
    )
    moved = Counter(pair["moved"] for pair in pairs)
    gaps = Counter(min(pair["gap"], 5) for pair in pairs)
    print(
        "moved line of: %s; lines between (5 = 5 or more): %s"
        % (dict(moved), dict(sorted(gaps.items()))),
        flush=True,
    )
    if a.placebo:
        kept = []
        for pair in pairs:
            got = placebo(recs[pair["f"]], pair, counts)
            if got is not None:
                extra, pair["plac_dist"] = got
                pair["texts"].update(extra)
                kept.append(pair)
        pairs = kept
        print(
            "%d pairs with a control swap; %s"
            % (len(pairs), {k: v for k, v in counts.items() if "placebo" in k}),
            flush=True,
        )
    if a.dry:
        for pair in pairs[: a.show]:
            show(pair)
        return 0
    import numpy as np
    import torch
    from adapter import load_model, source_label

    torch.manual_seed(0)
    device = a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu"
    tok, model, layout = load_model(a.model, device)
    max_len = min(a.max_len, layout.context)
    rows, pairs = sequences(tok, pairs, a.bos, max_len, counts)
    print(
        "%d pairs with clean tokens in all %d texts (%d sequences)"
        % (len(pairs), len(pairs[0]["texts"]) if pairs else 0, len(rows)),
        flush=True,
    )
    t1 = time.time()
    score(model, rows, a.batch, device)
    z = arrays(pairs, rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "recency_placebo" if a.placebo else "recency"
    np.savez_compressed(out / (stem + "_items.npz"), **z)
    s = summary(z)
    for term in ("A", "D"):
        c = s[term]
        print(
            "%s: a used last %.3f, b used last %.3f, effect %+.3f [%+.3f, %+.3f] (original code %.3f)"
            % (
                term,
                c["a_last"],
                c["b_last"],
                c["effect"],
                c["lo"],
                c["hi"],
                c["orig"],
            ),
            flush=True,
        )
    if a.placebo:
        for term, k in (("A", 0), ("D", 1)):
            diff = terms(z, "plac")[k] - terms(z, "orig")[k]
            s[term]["control"] = float(np.mean(diff))
            print(
                "%s: two other statements swapped, minus the original code %+.3f"
                % (term, s[term]["control"]),
                flush=True,
            )
    result = dict(
        model=source_label(a.model),
        corpus=str(a.corpus),
        n=a.n,
        limit=a.limit,
        per_function=a.per_function,
        max_len=max_len,
        bos=a.bos,
        seed=a.seed,
        placebo=a.placebo,
        counts=dict(counts),
        summary=s,
        minutes=(time.time() - t1) / 60,
    )
    with open(out / (stem + ".json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print("DONE %.1f min" % ((time.time() - t1) / 60), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
