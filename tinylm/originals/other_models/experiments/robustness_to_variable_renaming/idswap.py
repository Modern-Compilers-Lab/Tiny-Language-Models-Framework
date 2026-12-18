"""Does replacing a name with another training name hurt as much as an OOD name?

Compares retention, copy score and repair of the two renamings on the same items.
"""

import sys
import time
from types import SimpleNamespace

import env
from adapter import load_model, select_heads, source_label
from circuits import (
    Scene,
    add_view,
    decade,
    decade_key,
    familiar_mapping,
    forcing,
    frequent_names,
    load_recs,
    rank_copy_heads,
)

MIN_SUPPORT = 30
VIEWS = ("identity", "id_to_id", "samelen")


def rate(k, n):
    return dict(k=int(k), n=int(n), rate=(k / n) if n >= MIN_SUPPORT else None)


def score_snapshot(model_dir, a, device):
    import numpy as np
    import torch

    DM = env.lib_module("decmech")
    W = env.lib_module("whyscale")
    if env.GUARD is None:
        raise ValueError("This experiment needs --lexicon, to choose ID and OOD names")
    lexicon = env.GUARD.lexicon
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    orig, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    recs = load_recs(a, W)
    pool = frequent_names(lexicon, a.id_pool)
    n_dropped = add_view(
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
    fn_ids = sorted(occs)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    ranked = select_heads(ranked, a, layout)
    top = [(l, h) for _, l, h in ranked]
    print(
        "copy heads (split A, %d queries): %s"
        % (n_selection, [(l, h, round(s, 3)) for s, l, h in ranked[:6]]),
        flush=True,
    )

    occurrences = scene.occurrences("B")
    records = {v: [] for v in VIEWS}
    copy_total = {v: np.zeros(len(top[:5])) for v in VIEWS}
    repairs = {v: {k: [0, 0] for k in a.ks} for v in VIEWS}
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        fb = [f for f, _ in chunk]
        bidx = torch.arange(len(chunk), device=dev)
        first_right = None
        for view in VIEWS:
            ids, mask = scene.inputs(view, fb)
            q = scene.queries(view, chunk)
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
            pred = out.logits.argmax(-1).cpu().numpy()
            targets = scene.target_rows(view, chunk, ids.shape[1])
            for i, (l, h) in enumerate(top[:5]):
                row = out.attentions[l][bidx, h, q, :].float()
                copy_total[view][i] += float((row * (targets > 0)).sum())
            right = []
            for j, (f, oi) in enumerate(chunk):
                cover = scene.cover(view, f, oi)
                tokens = scene.ids[view][f]
                first = int(pred[j, cover[0] - 1]) == tokens[cover[0]]
                whole = all(int(pred[j, t - 1]) == tokens[t] for t in cover)
                right.append(first)
                name = scene.name(view, f, oi)
                records[view].append(
                    dict(
                        function=f,
                        first=first,
                        whole=whole,
                        pieces=len(cover),
                        name=name,
                        length=len(name),
                        count=lexicon.variables.get(name, 0),
                    )
                )
            if view == "identity":
                first_right = right
                continue
            failing = [first_right[j] and not right[j] for j in range(len(chunk))]
            if any(failing):
                gold = [scene.gold(view, f, oi) for f, oi in chunk]
                for k in a.ks:
                    rows = {head: targets for head in top[:k]}
                    with forcing(layout, rows, q), torch.no_grad():
                        forced = model(input_ids=ids, attention_mask=mask)
                    after = forced.logits[bidx, q].argmax(-1).tolist()
                    for j in range(len(chunk)):
                        if failing[j]:
                            repairs[view][k][0] += after[j] == gold[j]
                            repairs[view][k][1] += 1
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%.1f min)"
                % (
                    min(s0 + a.batch, len(occurrences)),
                    len(occurrences),
                    (time.time() - t0) / 60,
                ),
                flush=True,
            )

    n = len(occurrences)
    base = records["identity"]
    views = {}
    for view in VIEWS:
        r = records[view]
        views[view] = dict(
            first_token_accuracy=sum(x["first"] for x in r) / max(1, n),
            whole_name_accuracy=sum(x["whole"] for x in r) / max(1, n),
            mean_tokens=float(np.mean([x["pieces"] for x in r])) if r else None,
            copy_score_top5=[float(x) / max(1, n) for x in copy_total[view]],
            highest_copy_score=float(copy_total[view].max()) / max(1, n),
        )

    def retention(view, measure, keep=lambda i: True):
        pool_ = [i for i in range(n) if base[i][measure] and keep(i)]
        return rate(sum(records[view][i][measure] for i in pool_), len(pool_))

    def gap_interval(measure, resamples=2000):
        """OOD minus ID-to-ID retention, with functions resampled."""
        cells = {}
        for i in range(n):
            if base[i][measure]:
                cell = cells.setdefault(base[i]["function"], [0, 0, 0])
                cell[0] += records["id_to_id"][i][measure]
                cell[1] += records["samelen"][i][measure]
                cell[2] += 1
        if not cells:
            return dict(n=0, gap=None, ci95=None)
        table = np.array(list(cells.values()), dtype=float)
        rng = np.random.default_rng(a.seed)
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

    def both(keep):
        return {
            measure: {
                view: retention(view, measure, keep) for view in ("id_to_id", "samelen")
            }
            for measure in ("first", "whole")
        }

    by_pieces = {}
    for view in ("id_to_id", "samelen"):
        by_pieces[view] = {}
        for size in ("1", "2", "3", "4+"):

            def keep(i, view=view, size=size):
                p = records[view][i]["pieces"]
                return ("4+" if p >= 4 else str(p)) == size

            by_pieces[view][size] = {
                measure: retention(view, measure, keep)
                for measure in ("first", "whole")
            }
    by_frequency = {}
    labels = {decade(x["count"]) for x in records["id_to_id"]}
    for label in sorted(labels, key=decade_key):

        def keep(i, label=label):
            return decade(records["id_to_id"][i]["count"]) == label

        by_frequency[label] = {
            measure: retention("id_to_id", measure, keep)
            for measure in ("first", "whole")
        }
    id_names = {x["name"] for x in records["id_to_id"]}
    ood_names = {x["name"] for x in records["samelen"]}
    result = dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_functions_without_id_view=n_dropped,
        n_occurrences_splitB=n,
        n_selection_queries=n_selection,
        id_pool=len(pool),
        ranked_top16=[dict(layer=l, head=h, score=s) for s, l, h in ranked[:16]],
        heads_top5=[dict(layer=l, head=h) for l, h in top[:5]],
        views=views,
        retention=both(lambda i: True),
        retention_gap={m: gap_interval(m) for m in ("first", "whole")},
        matched_tokens=both(
            lambda i: (
                records["id_to_id"][i]["pieces"] == records["samelen"][i]["pieces"]
            )
        ),
        matched_length=both(
            lambda i: records["samelen"][i]["length"] == base[i]["length"]
        ),
        by_pieces=by_pieces,
        id_to_id_by_frequency=by_frequency,
        repair={
            view: {str(k): rate(*repairs[view][k]) for k in a.ks}
            for view in ("id_to_id", "samelen")
        },
        names=dict(
            env.names_report(),
            id_names_used=len(id_names),
            id_names_outside_pool=len(id_names - set(pool)),
            ood_names_used=len(ood_names),
            ood_names_in_lexicon=sum(x in lexicon for x in ood_names),
        ),
        minutes=(time.time() - t0) / 60,
    )
    if result["names"]["ood_names_in_lexicon"]:
        raise ValueError("An OOD name of this run occurs in the training data")
    print(
        "split B: %d items | first-token accuracy original %.3f, ID-to-ID %.3f, OOD %.3f"
        % (
            n,
            views["identity"]["first_token_accuracy"],
            views["id_to_id"]["first_token_accuracy"],
            views["samelen"]["first_token_accuracy"],
        ),
        flush=True,
    )
    print("  retention gap (OOD minus ID-to-ID):", result["retention_gap"], flush=True)
    return result


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="idswap")


if __name__ == "__main__":
    sys.exit(main())
