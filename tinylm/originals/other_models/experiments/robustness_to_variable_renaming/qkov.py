"""A3: does a copy head fail to find the earlier name (QK) or fail to write it (OV)?

Measures both on failures, in context and from the weights, by token frequency.
"""

import re
import sys
import time
from collections import Counter
from types import SimpleNamespace

import env
from adapter import load_model, select_heads, source_label
from circuits import (
    Readout,
    Scene,
    check_decomposition,
    decade,
    decade_key,
    decomposition_error,
    forcing,
    load_token_counts,
    random_controls,
    rank_copy_heads,
    rank_of,
    recording,
    wilson_free_rate,
)


def measure_chunk(scene, model, layout, readout, view, chunk, heads):
    """Per-head QK and OV measures for one batch of items."""
    import torch

    functions = [f for f, _ in chunk]
    ids, mask = scene.inputs(view, functions)
    bidx = torch.arange(len(chunk), device=ids.device)
    q = scene.queries(view, chunk)
    gold = torch.tensor([scene.gold(view, f, oi) for f, oi in chunk], device=ids.device)
    with recording(layout) as rec, torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
    logits = out.logits[bidx, q]
    pred = logits.argmax(-1)
    rival = logits.scatter(1, gold[:, None], float("-inf")).argmax(-1)
    targets = scene.target_rows(view, chunk, ids.shape[1])
    scale = readout.scale(rec.final[bidx, q])
    columns = {
        k: [] for k in ("qk_mass", "qk_rank", "ov_rank", "ov_margin", "own_margin")
    }
    with torch.no_grad():
        for l, h in heads:
            row = out.attentions[l][bidx, h, q, :].float()
            values = rec.values[l][:, :, h, :]
            columns["qk_mass"].append((row * (targets > 0)).sum(-1))
            best = (row * (targets > 0)).max(-1).values
            columns["qk_rank"].append((row > best.unsqueeze(1)).sum(-1) + 1)
            forced = readout.logits(
                layout.head_output(
                    l, h, torch.einsum("bt,btd->bd", targets, values.float())
                ),
                scale,
            )
            columns["ov_rank"].append(rank_of(forced, gold))
            columns["ov_margin"].append(
                forced.gather(1, gold[:, None])[:, 0]
                - forced.gather(1, rival[:, None])[:, 0]
            )
            own = readout.logits(
                layout.head_output(
                    l, h, torch.einsum("bt,btd->bd", row, values.float())
                ),
                scale,
            )
            columns["own_margin"].append(
                own.gather(1, gold[:, None])[:, 0] - own.gather(1, rival[:, None])[:, 0]
            )
    result = {k: torch.stack(v, 1).cpu().numpy() for k, v in columns.items()}
    result["pred"] = pred.tolist()
    result["gold"] = gold.tolist()
    return result, rec, out, q, bidx, ids, mask


def group_summary(records, ks, ov_rank):
    import numpy as np

    out = dict(n=len(records))
    if not records:
        return out
    for k in ks:
        pick = lambda key: np.array([r[key][:k] for r in records])  # noqa: E731
        ranks, ovs = pick("qk_rank"), pick("ov_rank")
        out[str(k)] = dict(
            finds=float((ranks.min(1) == 1).mean()),
            writes=float((ovs.min(1) <= ov_rank).mean()),
            qk_mass_best_head=float(pick("qk_mass").max(1).mean()),
            ov_rank_median=float(np.median(ovs.min(1))),
            ov_margin_best_head=float(pick("ov_margin").max(1).mean()),
            own_margin_sum=float(pick("own_margin").sum(1).mean()),
        )
    return out


def same_token(scene, view, f, oi):
    """True if the correct token, spaces aside, is at an earlier occurrence of the name."""
    decode = scene.tok.decode
    gold = decode([scene.gold(view, f, oi)]).strip()
    tokens = scene.ids[view][f]
    return any(decode([tokens[p]]).strip() == gold for p in scene.answers(view, f, oi))


def find_write_table(failures, k, ov_rank):
    cells = {}
    for r in failures:
        finds = min(r["qk_rank"][:k]) == 1
        writes = min(r["ov_rank"][:k]) <= ov_rank
        key = ("finds" if finds else "misses") + "_"
        key += "writes" if writes else "cannot_write"
        cell = cells.setdefault(key, [0, 0])
        cell[0] += r["repair_%d" % k]
        cell[1] += 1
    return {
        key: dict(n=v[1], repair_rate=v[0] / v[1]) for key, v in sorted(cells.items())
    }


def frequency_table(failures, retained, a):
    """Failure and repair rates by training frequency of the correct token."""
    table = {}
    labels = {decade(r["gold_count"]) for r in failures + retained}
    for label in sorted(labels, key=decade_key):
        fail = [r for r in failures if decade(r["gold_count"]) == label]
        kept = [r for r in retained if decade(r["gold_count"]) == label]
        cell = dict(
            failures=len(fail),
            retained=len(kept),
            failure_rate=len(fail) / (len(fail) + len(kept)),
        )
        for k in a.ks:
            cell[str(k)] = dict(
                repair=wilson_free_rate(
                    sum(r["repair_%d" % k] for r in fail), len(fail)
                ),
                random_repair=wilson_free_rate(
                    sum(r["random_repair_%d" % k] for r in fail), len(fail)
                ),
                **group_summary(fail, [k], a.ov_rank).get(str(k), {}),
            )
        table[label] = cell
    return table


def weight_scores(model, layout, readout, scene, counts, tok, heads, a):
    """OV self-copying rank and QK match per head and token frequency bin."""
    import numpy as np
    import torch

    identifier = re.compile(r"^\s?[A-Za-z_][A-Za-z0-9_]*$")
    by_bin = {}
    for i in range(len(tok)):
        if identifier.match(tok.decode([i])):
            by_bin.setdefault(decade(int(counts[i])), []).append(i)
    rng = np.random.default_rng(a.seed)
    quota = max(1, a.weight_tokens // max(1, len(by_bin)))
    tokens, labels = [], []
    for label in sorted(by_bin, key=decade_key):
        members = by_bin[label]
        chosen = rng.permutation(members)[: min(quota, len(members))]
        tokens += [int(x) for x in chosen]
        labels += [label] * len(chosen)
    queries = Counter()
    for f, oi in scene.occurrences("B"):
        view = scene.views[-1]
        queries[scene.ids[view][f][scene.query(view, f, oi)]] += 1
    query_tokens = [t for t, _ in queries.most_common(a.weight_queries)]
    device = next(model.parameters()).device
    embedding = model.get_input_embeddings().weight.detach()

    def isolated(token_ids):
        """Normed residual stream of each layer when the token is the only input."""
        states = {}
        for s0 in range(0, len(token_ids), 256):
            ids = torch.tensor(token_ids[s0 : s0 + 256], device=device)[:, None]
            with recording(layout) as rec, torch.no_grad():
                model(input_ids=ids)
            for l in {l for l, _ in heads}:
                states.setdefault(l, []).append(
                    layout.input_norms[l](rec.resid[l])[:, 0]
                )
        return {l: torch.cat(v) for l, v in states.items()}

    token_index = torch.tensor(tokens, device=device)
    query_index = torch.tensor(query_tokens, device=device)
    with torch.no_grad():
        eff_t, eff_q = isolated(tokens), isolated(query_tokens)
        results = []
        for l, h in heads:
            cell = {"layer": l, "head": h}
            for kind in ("raw", "effective"):
                x_t = embedding[token_index] if kind == "raw" else eff_t[l]
                x_q = embedding[query_index] if kind == "raw" else eff_q[l]
                _, k_t, v_t = layout.project(l, x_t)
                q_q = layout.project(l, x_q)[0][:, h, :]
                ranks = []
                for s0 in range(0, len(tokens), 256):
                    written = readout.logits(
                        layout.head_output(l, h, v_t[s0 : s0 + 256, h, :])
                    )
                    ranks.append(rank_of(written, token_index[s0 : s0 + 256]).cpu())
                ranks = torch.cat(ranks).numpy()
                match = (k_t[:, h, :] @ q_q.T).mean(1).cpu().numpy()
                z = (match - match.mean()) / (match.std() + 1e-9)
                cell[kind] = {}
                for label in sorted(set(labels), key=decade_key):
                    m = np.array([x == label for x in labels])
                    cell[kind][label] = dict(
                        n=int(m.sum()),
                        ov_rank_median=float(np.median(ranks[m])),
                        ov_top1=float((ranks[m] == 1).mean()),
                        ov_top10=float((ranks[m] <= 10).mean()),
                        qk_z=float(z[m].mean()),
                    )
            results.append(cell)
    overall = {}
    for kind in ("raw", "effective"):
        overall[kind] = {}
        for label in sorted(set(labels), key=decade_key):
            cells = [c[kind][label] for c in results]
            overall[kind][label] = {
                key: float(np.mean([c[key] for c in cells]))
                for key in ("ov_rank_median", "ov_top1", "ov_top10", "qk_z")
            }
            overall[kind][label]["n"] = cells[0]["n"]
    return dict(
        n_tokens=len(tokens),
        n_query_tokens=len(query_tokens),
        heads=results,
        mean_over_heads=overall,
    )


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    views = ("identity", "samelen")
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    _, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    counts = load_token_counts(a, tok)
    max_len = min(a.max_len, layout.context)
    a.max_len = max_len
    scene = Scene(tok, DM, texts, occs, fn_ids, views, a, dev)
    readout = Readout(model, layout)
    t0 = time.time()

    ranked, n_selection = rank_copy_heads(scene, model, layout, "samelen", a.batch)
    ranked = select_heads(ranked, a, layout)
    top = [(l, h) for _, l, h in ranked]
    kmax = max(a.ks)
    heads = top[:kmax]
    controls = {k: random_controls(top, k, layout, a.seed) for k in a.ks}
    print(
        "copy heads (split A, %d queries): %s"
        % (n_selection, [(l, h, round(s, 3)) for s, l, h in ranked[:6]]),
        flush=True,
    )

    selfcheck = {}
    groups = {"failure": [], "retained": [], "id_correct": []}
    occurrences = scene.occurrences("B")
    n_ok = {"identity": 0, "samelen": 0}
    for s0 in range(0, len(occurrences), a.batch):
        chunk = occurrences[s0 : s0 + a.batch]
        original, *_ = measure_chunk(
            scene, model, layout, readout, "identity", chunk, heads
        )
        renamed, rec, out, q, bidx, ids, mask = measure_chunk(
            scene, model, layout, readout, "samelen", chunk, heads
        )
        if s0 == 0:
            selfcheck["decomposition"] = decomposition_error(
                layout, readout, rec, out.logits, bidx, q
            )
            check_decomposition(selfcheck["decomposition"])
            own = {
                (l, h): out.attentions[l][bidx, h, q, :].float()
                for l in range(layout.L)
                for h in range(layout.H)
            }
            with forcing(layout, own, q), torch.no_grad():
                again = model(input_ids=ids, attention_mask=mask).logits[bidx, q]
            unchanged = again.argmax(-1).tolist() == renamed["pred"]
            selfcheck["own_attention_keeps_predictions"] = unchanged
            if not unchanged:
                raise ValueError(
                    "Forcing each head's own attention changed a prediction"
                )
        repaired = {}
        fail = [
            original["pred"][j] == original["gold"][j]
            and renamed["pred"][j] != renamed["gold"][j]
            for j in range(len(chunk))
        ]
        if any(fail):
            target = scene.target_rows("samelen", chunk, ids.shape[1])
            for k in a.ks:
                for kind, chosen in (("copy", top[:k]), ("random", controls[k])):
                    rows = {head: target for head in chosen}
                    with forcing(layout, rows, q), torch.no_grad():
                        forced = model(input_ids=ids, attention_mask=mask)
                    repaired[(k, kind)] = forced.logits[bidx, q].argmax(-1).tolist()
        for j, (f, oi) in enumerate(chunk):
            n_ok["identity"] += original["pred"][j] == original["gold"][j]
            n_ok["samelen"] += renamed["pred"][j] == renamed["gold"][j]
            gold = renamed["gold"][j]
            record = dict(
                function=f,
                occurrence=oi,
                name=scene.name("samelen", f, oi),
                pieces=len(scene.cover("samelen", f, oi)),
                gold_count=int(counts[gold]),
                same_token=same_token(scene, "samelen", f, oi),
                **{
                    key: [round(float(x), 4) for x in renamed[key][j]]
                    for key in (
                        "qk_mass",
                        "qk_rank",
                        "ov_rank",
                        "ov_margin",
                        "own_margin",
                    )
                },
            )
            if original["pred"][j] == original["gold"][j]:
                groups["id_correct"].append(
                    dict(
                        gold_count=int(counts[original["gold"][j]]),
                        **{
                            key: [round(float(x), 4) for x in original[key][j]]
                            for key in (
                                "qk_mass",
                                "qk_rank",
                                "ov_rank",
                                "ov_margin",
                                "own_margin",
                            )
                        },
                    )
                )
                if renamed["pred"][j] == gold:
                    groups["retained"].append(record)
                else:
                    for k in a.ks:
                        record["repair_%d" % k] = repaired[(k, "copy")][j] == gold
                        record["random_repair_%d" % k] = (
                            repaired[(k, "random")][j] == gold
                        )
                    groups["failure"].append(record)
        if (s0 // a.batch) % 25 == 0:
            print(
                "  %d/%d occurrences (%d failures, %.1f min)"
                % (
                    min(s0 + a.batch, len(occurrences)),
                    len(occurrences),
                    len(groups["failure"]),
                    (time.time() - t0) / 60,
                ),
                flush=True,
            )

    failures = groups["failure"]
    table = {str(k): find_write_table(failures, k, a.ov_rank) for k in a.ks}
    matching = [r for r in failures if r["same_token"]]
    table_same = {str(k): find_write_table(matching, k, a.ov_rank) for k in a.ks}

    by_frequency = frequency_table(failures, groups["retained"], a)
    by_frequency_same = frequency_table(
        matching, [r for r in groups["retained"] if r["same_token"]], a
    )

    high = [r for r in failures if max(r["qk_mass"][:kmax]) >= a.qk_mass]
    result = dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=max_len,
        n_functions=len(scene.order),
        n_functions_dropped_by_checks=dict(dropped),
        n_occurrences_splitB=len(occurrences),
        acc_original_splitB=n_ok["identity"] / max(1, len(occurrences)),
        acc_renamed_splitB=n_ok["samelen"] / max(1, len(occurrences)),
        n_selection_queries=n_selection,
        ranked_top16=[dict(layer=l, head=h, score=s) for s, l, h in ranked[:16]],
        ks=list(a.ks),
        ov_rank=a.ov_rank,
        groups={
            name: group_summary(records, a.ks, a.ov_rank)
            for name, records in groups.items()
        },
        failure_table=table,
        failure_table_same_token=table_same,
        same_token_share=dict(
            failure=len(matching) / len(failures) if failures else None,
            retained=(
                sum(r["same_token"] for r in groups["retained"])
                / max(1, len(groups["retained"]))
            ),
        ),
        by_frequency=by_frequency,
        by_frequency_same_token=by_frequency_same,
        high_attention_failures=dict(
            threshold=a.qk_mass,
            n=len(high),
            share=len(high) / len(failures) if failures else None,
            **{
                "repair_%d" % k: wilson_free_rate(
                    sum(r["repair_%d" % k] for r in high), len(high)
                )
                for k in a.ks
            },
        ),
        weights=weight_scores(model, layout, readout, scene, counts, tok, heads, a),
        decisions=failures,
        selfcheck=selfcheck,
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )
    print(
        "split B: %d occurrences; first-token accuracy original %.3f, renamed %.3f; %d failures"
        % (
            len(occurrences),
            result["acc_original_splitB"],
            result["acc_renamed_splitB"],
            len(failures),
        ),
        flush=True,
    )
    for k in a.ks:
        print("  k=%d %s" % (k, table[str(k)]), flush=True)
    return result


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="qkov")


if __name__ == "__main__":
    sys.exit(main())
