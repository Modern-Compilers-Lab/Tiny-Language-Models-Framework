"""Role-matched renaming: each local gets a frequent training name used in the same role.

Compared on the same items with frequent names in any role (ID to ID) and unseen names.
"""

import builtins
import keyword
import sys
import time
from collections import Counter
from types import SimpleNamespace

import env
import roles as R
from adapter import load_model, select_heads, source_label
from circuits import (
    SKIP_NAMES,
    Scene,
    add_view,
    familiar_mapping,
    forcing,
    frequent_names,
    load_recs,
    rank_copy_heads,
    reserved_names,
)
from predcopy import hidden_rows, own_positions, rate, run_view

VIEWS = ("identity", "samelen", "id_to_id", "role")
RENAMED = ("samelen", "id_to_id", "role")
# Candidates per role: the most frequent names, of which at least MIN_CHOICES must be free.
TOP_NAMES = 20
MIN_CHOICES = 3


def usable_name(name):
    excluded = set(dir(builtins)) | set(keyword.kwlist) | SKIP_NAMES
    excluded |= set(getattr(sys, "stdlib_module_names", ()))
    return (
        name.isidentifier()
        and name not in excluded
        and not (name.startswith("__") and name.endswith("__"))
    )


def role_mapping(rec, table, rng, stats):
    """A frequent name of the same role for every local, or None if one has no candidate."""
    taken = reserved_names(rec)
    found = R.source_roles(rec["src"], rec["names"])
    mapping = {}
    for old in rec["names"]:
        choice = None
        for level, role in enumerate(R.fallbacks(found[old])):
            ranked = sorted(table.get(role, {}).items(), key=lambda x: (-x[1], x[0]))
            free = [
                (n, c) for n, c in ranked if n != old and n not in taken and usable_name(n)
            ][:TOP_NAMES]
            if len(free) >= MIN_CHOICES:
                names, weights = zip(*free)
                choice = rng.choices(names, weights=weights)[0]
                stats["level_" + ("role" if level == 0 else "kind")] += 1
                stats["kind_" + R.kind(found[old])] += 1
                break
        if choice is None:
            stats["no_candidate"] += 1
            return None
        mapping[old] = choice
        taken.add(choice)
    return mapping


def gap_interval(rows, first, second, seed, resamples=2000):
    """Retention of `second` minus `first` on items right with the original names,
    with functions resampled."""
    import numpy as np

    cells = {}
    for r in rows:
        if r["identity"]["right"]:
            cell = cells.setdefault(r["function"], [0, 0, 0])
            cell[0] += r[first]["right"]
            cell[1] += r[second]["right"]
            cell[2] += 1
    if not cells:
        return dict(n=0, gap=None, ci95=None)
    table = np.array(list(cells.values()), dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(table), size=(resamples, len(table)))
    total = table[draws].sum(1)
    gaps = (total[:, 1] - total[:, 0]) / np.maximum(total[:, 2], 1)
    whole = table.sum(0)
    return dict(
        n=int(whole[2]),
        functions=len(table),
        gap=float((whole[1] - whole[0]) / whole[2]),
        ci95=[float(x) for x in np.percentile(gaps, [2.5, 97.5])],
    )


def score_snapshot(model_dir, a, device):
    import numpy as np
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("This experiment needs --lexicon, to choose frequent names")
    if not getattr(a, "roles", None):
        raise ValueError("This experiment needs --roles (the folder built by roles.py)")
    lexicon = env.GUARD.lexicon
    table = R.load(a.roles)
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    pool = frequent_names(lexicon, a.id_pool)
    n_no_id = add_view(
        "id_to_id",
        lambda rec, rng: familiar_mapping(rec, pool, rng),
        texts,
        occs,
        orig,
        recs,
        W,
        DM,
        a.rename_seed,
    )
    stats, mappings = Counter(), {}

    def mapper(rec, rng):
        mapping = role_mapping(rec, table, rng, stats)
        mappings[rec["src"]] = mapping
        return mapping

    n_no_role = add_view("role", mapper, texts, occs, orig, recs, W, DM, a.rename_seed)
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    a.ks = [a.qk_heads]
    ranked = select_heads(ranked, a, layout)
    heads = [(l, h) for _, l, h in ranked[: a.qk_heads]]
    print("copy heads (split A): %s" % heads, flush=True)
    own = own_positions(scene)
    kinds = {
        f: R.source_roles(recs[orig[f]]["src"], recs[orig[f]]["names"]) for f in scene.order
    }

    rows = []
    occurrences = scene.occurrences("B")
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        result = {}
        for view in VIEWS:
            plain = run_view(scene, model, layout, view, chunk)
            size = plain.ids.shape[1]
            targets = scene.target_rows(view, chunk, size)
            pred = plain.out.logits[plain.bidx, plain.q].argmax(-1)
            gold = torch.tensor([scene.gold(view, f, oi) for f, oi in chunk], device=dev)
            cell = dict(right=(pred == gold).tolist())
            cell["copy"] = sum(
                (plain.out.attentions[l][plain.bidx, h, plain.q, :].float() * (targets > 0)).sum(
                    -1
                )
                for l, h in heads
            ).tolist()
            if view in ("identity", "role"):
                hide = hidden_rows(scene, view, chunk, size, dev, own)
                hidden = run_view(scene, model, layout, view, chunk, hide)
                cell["hidden_right"] = (
                    hidden.out.logits[hidden.bidx, hidden.q].argmax(-1) == gold
                ).tolist()
            if view != "identity":
                with forcing(layout, {head: targets for head in heads}, plain.q), torch.no_grad():
                    forced = model(input_ids=plain.ids, attention_mask=plain.mask).logits
                cell["forced_right"] = (forced[plain.bidx, plain.q].argmax(-1) == gold).tolist()
            result[view] = cell
        for j, (f, oi) in enumerate(chunk):
            key = scene.occs[f]["identity"][oi][2]
            row = dict(function=f, occurrence=oi, kind=R.kind(kinds[f].get(key, "other")))
            for view in VIEWS:
                row[view] = {k: v[j] for k, v in result[view].items()}
                row[view]["pieces"] = len(scene.cover(view, f, oi))
            row["role"]["name"] = scene.name("role", f, oi)
            rows.append(row)
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (min(s0 + a.batch, len(occurrences)), len(occurrences), (time.time() - t0) / 60),
                flush=True,
            )

    n = len(rows)
    right = [r for r in rows if r["identity"]["right"]]
    views = {
        view: dict(
            accuracy=sum(r[view]["right"] for r in rows) / max(1, n),
            copy_score_heads=float(np.mean([r[view]["copy"] for r in rows])) if rows else None,
            mean_tokens=float(np.mean([r[view]["pieces"] for r in rows])) if rows else None,
        )
        for view in VIEWS
    }
    for view in ("identity", "role"):
        views[view]["accuracy_hidden"] = sum(r[view]["hidden_right"] for r in rows) / max(1, n)
    retention = {view: rate(sum(r[view]["right"] for r in right), len(right)) for view in RENAMED}
    repair = {}
    for view in RENAMED:
        fails = [r for r in right if not r[view]["right"]]
        repair[view] = rate(sum(r[view]["forced_right"] for r in fails), len(fails))
    by_kind = {}
    for label in sorted({r["kind"] for r in right}):
        group = [r for r in right if r["kind"] == label]
        by_kind[label] = dict(
            n=len(group),
            **{view: rate(sum(r[view]["right"] for r in group), len(group)) for view in RENAMED},
        )
    role_retained = [r for r in right if r["role"]["right"]]

    def size(r, view):
        return "4+" if r[view]["pieces"] >= 4 else str(r[view]["pieces"])

    by_tokens = {
        view: {
            label: rate(
                sum(r[view]["right"] for r in right if size(r, view) == label),
                sum(size(r, view) == label for r in right),
            )
            for label in ("1", "2", "3", "4+")
        }
        for view in RENAMED
    }
    # Role names are short; compare with frequent names of the same token count.
    same_tokens = [r for r in rows if r["role"]["pieces"] == r["id_to_id"]["pieces"]]
    single = [
        r for r in same_tokens if r["role"]["pieces"] == 1 and r["identity"]["right"]
    ]
    used = [m for m in mappings.values() if m]
    role_names = {x for m in used for x in m.values()}
    examples = []
    for f in scene.order[:12]:
        mapping = mappings.get(orig[f])
        if mapping:
            found = kinds[f]
            examples.append(
                {old: dict(new=new, role=found.get(old)) for old, new in mapping.items()}
            )
    result = dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_id_view=n_no_id,
        n_functions_without_role_view=n_no_role,
        n_occurrences_splitB=n,
        copy_heads=["L%d.H%d" % h for h in heads],
        views=views,
        original_right=len(right),
        retention=retention,
        retention_gap=dict(
            role_minus_frequent=gap_interval(rows, "id_to_id", "role", a.seed),
            role_minus_unseen=gap_interval(rows, "samelen", "role", a.seed),
            frequent_minus_unseen=gap_interval(rows, "samelen", "id_to_id", a.seed),
        ),
        retention_by_tokens=by_tokens,
        same_tokens_role_minus_frequent=gap_interval(same_tokens, "id_to_id", "role", a.seed),
        single_token_both=dict(
            n=len(single),
            role=rate(sum(r["role"]["right"] for r in single), len(single)),
            id_to_id=rate(sum(r["id_to_id"]["right"] for r in single), len(single)),
        ),
        repair_forced_heads=repair,
        retention_by_kind=by_kind,
        role_retained_produced_without_copy=rate(
            sum(r["role"]["hidden_right"] for r in role_retained), len(role_retained)
        ),
        original_produced_without_copy=rate(
            sum(r["identity"]["hidden_right"] for r in right), len(right)
        ),
        mapping_stats=dict(stats),
        role_names_used=len(role_names),
        # variables.json keeps names used as a variable in at least 5 of the first files.
        role_names_in_variable_counts=sum(x in lexicon.variables for x in role_names),
        examples=examples,
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )
    print(
        "split B: %d items; accuracy original %.3f, unseen %.3f, frequent %.3f, role %.3f"
        % (
            n,
            views["identity"]["accuracy"],
            views["samelen"]["accuracy"],
            views["id_to_id"]["accuracy"],
            views["role"]["accuracy"],
        ),
        flush=True,
    )
    return result


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="rolematch")


if __name__ == "__main__":
    sys.exit(main())
