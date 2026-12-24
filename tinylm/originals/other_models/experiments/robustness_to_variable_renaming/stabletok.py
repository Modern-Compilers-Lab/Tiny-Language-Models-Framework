"""A3 with unseen names whose tokens are the same wherever they are written in the function.

Compares, on the same items, the usual unseen names and these stable ones.
"""

import re
import sys
import time
from collections import Counter
from types import SimpleNamespace

import env
from adapter import TokenText, load_model, select_heads, source_label
from circuits import (
    Readout,
    Scene,
    add_view,
    forcing,
    load_recs,
    load_token_counts,
    random_controls,
    rank_copy_heads,
    reserved_names,
)
from qkov import find_write_table, frequency_table, group_summary, measure_chunk, same_token
from rolematch import gap_interval

VIEWS = ("identity", "samelen", "stable")
RENAMED = ("samelen", "stable")
LETTERS = "abcdefghijklmnopqrstuvwxyz"
TRIES = 256
MAX_LENGTH = 40
# The characters after which a variable can be written in Python ("." begins an attribute).
WRITTEN_AFTER = frozenset(" \t([{,:;=+-*/%<>&|^~!@")


class Stability:
    """True if a name splits into the same pieces after each of the given characters.

    The name is encoded after a letter and the character, not alone: a SentencePiece tokenizer
    (CodeLlama's) puts a space before any text it encodes, and a byte-level one may join the
    character before a word to its letters (Qwen's joins a bracket). After a space the first
    piece must carry the space, as it does for a word; a piece that joins the name to any other
    character makes the name unstable. The space aside, the pieces must be the same.
    """

    def __init__(self, tok):
        self.tok, self.cache, self.text = tok, {}, TokenText(tok)

    def pieces(self, before, name):
        """The pieces of the name written after before, without the space, or None if they do
        not split there as a word does."""
        text = "x" + before + name
        start = len(text) - len(name)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        out = []
        for i, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
            if b <= start:
                continue
            if a < start and text[a:start].strip():
                return None
            if not out and before == " " and not self.text(i).startswith(" "):
                return None
            out.append(text[max(a, start) : b])
        return tuple(out)

    def __call__(self, name, before=(" ", "(")):
        key = (name, before)
        if key not in self.cache:
            split = {self.pieces(c, name) for c in before}
            self.cache[key] = None not in split and len(split) == 1
        return self.cache[key]


def written_before(src, name):
    """A space, a bracket, and every other character written just before the name in src."""
    found = {
        src[m.start() - 1]
        for m in re.finditer(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(name), src)
        if m.start()
    }
    return tuple(sorted({" ", "("} | (found & WRITTEN_AFTER)))


def stable_mapping(rec, lexicon, stable, rng, stats):
    """Unseen names of the original length (longer when none is free), all stable where the
    original name is written."""
    taken = reserved_names(rec)
    mapping = {}
    for old in rec["names"]:
        before = written_before(rec["src"], old)
        size, new = max(1, len(old)), None
        while new is None and size <= MAX_LENGTH:
            for _ in range(TRIES):
                name = "".join(rng.choice(LETTERS) for _ in range(size))
                if name in taken or name in lexicon:
                    continue
                if not stable(name, before):
                    stats["unstable_draws"] += 1
                    continue
                new = name
                break
            else:
                size += 1
        if new is None:
            return None
        stats["lengthened"] += size != len(old)
        stats["names"] += 1
        mapping[old] = new
        taken.add(new)
    return mapping


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("This experiment needs --lexicon, to check that names are unseen")
    lexicon = env.GUARD.lexicon
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    counts = load_token_counts(a, tok)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    stable, stats, issued = Stability(tok), Counter(), set()

    def mapper(rec, rng):
        mapping = stable_mapping(rec, lexicon, stable, rng, stats)
        if mapping:
            issued.update(mapping.values())
        return mapping

    n_no_view = add_view("stable", mapper, texts, occs, orig, recs, W, DM, a.rename_seed)
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    readout = Readout(model, layout)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    ranked = select_heads(ranked, a, layout)
    top = [(l, h) for _, l, h in ranked]
    heads = top[: max(a.ks)]
    controls = {k: random_controls(top, k, layout, a.seed) for k in a.ks}
    print("copy heads (split A): %s" % heads[:3], flush=True)

    groups = {view: dict(failure=[], retained=[]) for view in RENAMED}
    rows = []
    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        original, *_ = measure_chunk(scene, model, layout, readout, "identity", chunk, heads)
        right_o = [original["pred"][j] == original["gold"][j] for j in range(len(chunk))]
        rights = {}
        for view in RENAMED:
            renamed, rec, out, q, bidx, ids, mask = measure_chunk(
                scene, model, layout, readout, view, chunk, heads
            )
            right = [renamed["pred"][j] == renamed["gold"][j] for j in range(len(chunk))]
            rights[view] = right
            fail = [right_o[j] and not right[j] for j in range(len(chunk))]
            repaired = {}
            if any(fail):
                target = scene.target_rows(view, chunk, ids.shape[1])
                for k in a.ks:
                    for kind, chosen in (("copy", top[:k]), ("random", controls[k])):
                        with forcing(layout, {h: target for h in chosen}, q), torch.no_grad():
                            forced = model(input_ids=ids, attention_mask=mask)
                        repaired[(k, kind)] = forced.logits[bidx, q].argmax(-1).tolist()
            for j, (f, oi) in enumerate(chunk):
                if not right_o[j]:
                    continue
                gold = renamed["gold"][j]
                record = dict(
                    function=f,
                    occurrence=oi,
                    name=scene.name(view, f, oi),
                    pieces=len(scene.cover(view, f, oi)),
                    gold_count=int(counts[gold]),
                    same_token=same_token(scene, view, f, oi),
                    **{
                        key: [round(float(x), 4) for x in renamed[key][j]]
                        for key in ("qk_mass", "qk_rank", "ov_rank", "ov_margin", "own_margin")
                    },
                )
                if right[j]:
                    groups[view]["retained"].append(record)
                else:
                    for k in a.ks:
                        record["repair_%d" % k] = repaired[(k, "copy")][j] == gold
                        record["random_repair_%d" % k] = repaired[(k, "random")][j] == gold
                    groups[view]["failure"].append(record)
        for j, (f, oi) in enumerate(chunk):
            rows.append(
                dict(
                    function=f,
                    identity=dict(right=right_o[j]),
                    **{view: dict(right=rights[view][j]) for view in RENAMED},
                )
            )
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )

    leaked = [x for x in issued if x in lexicon]
    if leaked:
        raise ValueError(f"Stable names found in the training lexicon: {leaked[:5]}")
    n = len(rows)
    per_view = {}
    for view in RENAMED:
        failures, retained = groups[view]["failure"], groups[view]["retained"]
        matching = [r for r in failures if r["same_token"]]
        per_view[view] = dict(
            accuracy=sum(r[view]["right"] for r in rows) / max(1, n),
            retention=dict(
                k=len(retained),
                n=len(retained) + len(failures),
                rate=len(retained) / max(1, len(retained) + len(failures)),
            ),
            mean_tokens_failures=(
                sum(r["pieces"] for r in failures) / len(failures) if failures else None
            ),
            same_token_share=dict(
                failure=len(matching) / len(failures) if failures else None,
                retained=(
                    sum(r["same_token"] for r in retained) / len(retained) if retained else None
                ),
            ),
            groups=dict(
                failure=group_summary(failures, a.ks, a.ov_rank),
                retained=group_summary(retained, a.ks, a.ov_rank),
            ),
            failure_table={str(k): find_write_table(failures, k, a.ov_rank) for k in a.ks},
            failure_table_same_token={
                str(k): find_write_table(matching, k, a.ov_rank) for k in a.ks
            },
            by_frequency=frequency_table(failures, retained, a),
            repair={
                str(k): dict(
                    copy=sum(r["repair_%d" % k] for r in failures) / max(1, len(failures)),
                    random=sum(r["random_repair_%d" % k] for r in failures)
                    / max(1, len(failures)),
                )
                for k in a.ks
            },
        )
    result = dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_stable_view=n_no_view,
        n_occurrences_splitB=n,
        accuracy_original=sum(r["identity"]["right"] for r in rows) / max(1, n),
        copy_heads=["L%d.H%d" % h for h in heads[:3]],
        ks=list(a.ks),
        views=per_view,
        retention_gap_stable_minus_unseen=gap_interval(rows, "samelen", "stable", a.seed),
        stable_names=dict(stats, issued=len(issued), in_lexicon=0),
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )
    print(
        "split B: %d items; accuracy original %.3f, unseen %.3f, stable %.3f"
        % (
            n,
            result["accuracy_original"],
            per_view["samelen"]["accuracy"],
            per_view["stable"]["accuracy"],
        ),
        flush=True,
    )
    return result


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="stabletok")


if __name__ == "__main__":
    sys.exit(main())
