"""Pointer probe: could a head of this model point at the right variable?

A copy head scores each earlier position with (query of the decision) . (key of the
position). This module trains such a scorer from scratch on the frozen stream that the heads
of a layer read: one low-rank query map and one key map, trained on half A to give the
variable that comes next the highest score among the variables of the function. Its accuracy
on half B is compared with that of every real head of the model, measured the same way
(which variable gets most of the head's attention).

A probe trained and tested on unseen names shows what a head could read after renaming. A
probe trained on the original names and tested on unseen names shows what the training data
of the model teaches a head.

Writes results/pointerprobe.json.
"""

import sys
import time
from types import SimpleNamespace

import env
import numpy as np
from adapter import load_model, source_label
from circuits import Scene, recording
from pointer import VIEWS, item_queries

TRAININGS = ("identity", "samelen", "both")
DEV_SHARE = 0.15


def candidate_scores(scores, cand, n_cand):
    """Pool position scores [batch, position] into candidate scores [batch, candidate] as
    attention does: a candidate collects the weight of all its positions (log-sum-exp).
    cand holds the candidate of each position, -1 for padding."""
    import torch

    onehot = cand[:, :, None] == torch.arange(n_cand, device=cand.device)[None, None, :]
    spread = scores[:, :, None].masked_fill(~onehot, float("-inf"))
    return torch.logsumexp(spread, 1)


class Probe:
    """score(q, p) = (A x_q + a) . (B x_p + b) / sqrt(rank), as one attention head computes."""

    def __init__(self, width, rank, seed, device):
        import torch

        generator = torch.Generator().manual_seed(seed)
        self.rank = rank
        self.params = []
        for _ in range(2):
            w = (torch.randn(width, rank, generator=generator) / width**0.5).to(device)
            b = torch.zeros(rank, device=device)
            self.params += [w.requires_grad_(), b.requires_grad_()]

    def scores(self, xq, xp):
        A, a, B, b = self.params
        return ((xq @ A + a)[:, None, :] * (xp @ B + b)).sum(-1) / self.rank**0.5


class Table:
    """The items of some functions in one view, as padded index tensors."""

    def __init__(self, scene, view, functions, row_of, device):
        import torch

        rows = []
        for f in functions:
            chunk = [(f, oi) for oi in scene.items[f]]
            for x in item_queries(scene, view, chunk):
                pos, cand = [], []
                for c, candidate in enumerate(x["cands"]):
                    pos += candidate["first"]
                    cand += [c] * len(candidate["first"])
                rows.append((row_of[f], x["q"], pos, cand, x["gold_c"], len(x["cands"]), f, x["oi"]))
        width = max(len(r[2]) for r in rows)
        self.n = len(rows)
        self.fn = torch.tensor([r[0] for r in rows], device=device)
        self.q = torch.tensor([r[1] for r in rows], device=device)
        self.pos = torch.zeros(self.n, width, dtype=torch.long, device=device)
        self.cand = torch.full((self.n, width), -1, dtype=torch.long, device=device)
        for i, r in enumerate(rows):
            self.pos[i, : len(r[2])] = torch.tensor(r[2])
            self.cand[i, : len(r[3])] = torch.tensor(r[3])
        self.gold = torch.tensor([r[4] for r in rows], device=device)
        self.n_cand = torch.tensor([r[5] for r in rows], device=device)
        self.width_cand = int(self.n_cand.max())
        self.keys = [(r[6], r[7]) for r in rows]

    def batch(self, stream, index):
        """Query vectors, position vectors, candidate of each position, and the answers."""
        fn = self.fn[index]
        xq = stream[fn, self.q[index]].float()
        xp = stream[fn[:, None], self.pos[index]].float()
        return xq, xp, self.cand[index], self.gold[index]


def evaluate(probe, table, stream, batch=2048):
    import torch

    right = []
    with torch.no_grad():
        for s0 in range(0, table.n, batch):
            index = torch.arange(s0, min(s0 + batch, table.n), device=table.fn.device)
            xq, xp, cand, gold = table.batch(stream, index)
            scores = candidate_scores(probe.scores(xq, xp), cand, table.width_cand)
            right.append(scores.argmax(-1) == gold)
    return torch.cat(right)


def fit(width, rank, tables, streams, a, seed, device):
    """Train on (table, stream) pairs; keep the epoch that is best on the held-out part."""
    import torch

    torch.manual_seed(seed)
    probe = Probe(width, rank, seed, device)
    optimizer = torch.optim.AdamW(probe.params, lr=a.probe_lr, weight_decay=a.probe_decay)
    train = [(t["train"], streams[v]) for v, t in tables]
    dev = [(t["dev"], streams[v]) for v, t in tables]
    generator = torch.Generator().manual_seed(seed)
    best, best_params, curve = -1.0, None, []
    for epoch in range(a.probe_epochs):
        for table, stream in train:
            order = torch.randperm(table.n, generator=generator).to(device)
            for s0 in range(0, table.n, a.probe_batch):
                xq, xp, cand, gold = table.batch(stream, order[s0 : s0 + a.probe_batch])
                scores = candidate_scores(probe.scores(xq, xp), cand, table.width_cand)
                loss = torch.nn.functional.cross_entropy(scores, gold)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        hits = torch.cat([evaluate(probe, table, stream) for table, stream in dev])
        accuracy = float(hits.float().mean())
        curve.append(accuracy)
        if accuracy > best:
            best, best_params = accuracy, [p.detach().clone() for p in probe.params]
    probe.params = best_params
    return probe, dict(dev_accuracy=best, best_epoch=int(np.argmax(curve)) + 1, epochs=len(curve))


def collect(scene, model, layout, view, functions, layers, row_of, a, device):
    """Normalized stream at the input of each layer [function, token, width], and for every
    head how often most of its attention on variables goes to the right one (half B)."""
    import torch

    size = max(len(scene.ids[view][f]) for f in functions)
    streams = {
        l: torch.zeros(len(functions), size, layout.E, dtype=torch.float16, device=device)
        for l in layers
    }
    in_b = set(scene.part("B"))
    hits = np.zeros((layout.L, layout.H))
    records = {}
    for s0 in range(0, len(functions), a.batch):
        chunk = functions[s0 : s0 + a.batch]
        ids, mask = scene.inputs(view, chunk)
        with recording(layout) as rec, torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
            for l in layers:
                x = layout.input_norms[l](rec.resid[l])
                for j, f in enumerate(chunk):
                    n = len(scene.ids[view][f])
                    streams[l][row_of[f], :n] = x[j, :n].half()
        attention = torch.stack(out.attentions, 1).float()
        for j, f in enumerate(chunk):
            if f not in in_b:
                continue
            for x in item_queries(scene, view, [(f, oi) for oi in scene.items[f]]):
                row = attention[j, :, :, x["q"], :]
                mass = torch.stack([row[:, :, c["first"]].sum(-1) for c in x["cands"]])
                right = (mass.argmax(0) == x["gold_c"]).cpu().numpy()
                hits += right
                records[f, x["oi"]] = right
    return streams, hits, records


def score_snapshot(model_dir, a, device):
    import torch

    DM = env.lib_module("decmech")
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    dev = DM.device_of(None if device == "auto" else device)
    ns = SimpleNamespace(n=a.n, seed=a.rename_seed, limit=a.limit)
    _, texts, occs, fn_ids, dropped, _ = DM.real6_occs(ns)
    tok, model, layout = load_model(model_dir, dev)
    a.max_len = min(a.max_len, layout.context)
    scene = Scene(tok, DM, texts, occs, fn_ids, VIEWS, a, dev)
    t0 = time.time()
    if a.probe_layers:
        layers = sorted({int(x) for x in str(a.probe_layers).split(",")})
    else:
        step = max(1, layout.L // 5)
        layers = sorted(set(range(step, layout.L, step)) | {layout.L - 1})
    if not set(layers) <= set(range(layout.L)):
        raise ValueError("Probe layer out of range")

    functions = list(scene.order)
    row_of = {f: i for i, f in enumerate(functions)}
    part_a, part_b = scene.part("A"), scene.part("B")
    order = np.random.default_rng(a.seed).permutation(len(part_a))
    n_dev = max(1, int(round(DEV_SHARE * len(part_a))))
    dev_functions = [part_a[i] for i in sorted(order[:n_dev])]
    train_functions = [part_a[i] for i in sorted(order[n_dev:])]
    if not train_functions:
        raise ValueError("Too few functions on half A to train a probe")

    streams, head_hits, head_records, tables = {}, {}, {}, {}
    for view in VIEWS:
        streams[view], head_hits[view], head_records[view] = collect(
            scene, model, layout, view, functions, layers, row_of, a, dev
        )
        tables[view] = dict(
            train=Table(scene, view, train_functions, row_of, dev),
            dev=Table(scene, view, dev_functions, row_of, dev),
            test=Table(scene, view, part_b, row_of, dev),
        )
        print("  %s: streams of %d functions (%.1f min)" % (view, len(functions), (time.time() - t0) / 60), flush=True)
    n_test = tables[VIEWS[0]]["test"].n
    chance = float((1.0 / tables[VIEWS[0]]["test"].n_cand.float()).mean())

    heads = {}
    for view in VIEWS:
        accuracy = head_hits[view] / n_test
        best = np.unravel_index(accuracy.argmax(), accuracy.shape)
        heads[view] = dict(
            best_head="L%d.H%d" % (int(best[0]), int(best[1])),
            best_accuracy=float(accuracy.max()),
            best_in_layer={"L%d" % l: float(accuracy[l].max()) for l in range(layout.L)},
            all=[[round(float(v), 4) for v in row] for row in accuracy],
        )
    probes = {}
    for l in layers:
        layer_streams = {view: streams[view][l] for view in VIEWS}
        cell = {}
        for training in TRAININGS:
            used = VIEWS if training == "both" else (training,)
            probe, info = fit(
                layout.E, a.probe_rank, [(v, tables[v]) for v in used], layer_streams, a, a.seed, dev
            )
            for view in VIEWS:
                hits = evaluate(probe, tables[view]["test"], layer_streams[view])
                info["test_" + view] = float(hits.float().mean())
                # Items where the probe is right and the best real head of the model is not.
                best = heads[view]["best_head"]
                bl, bh = (int(x) for x in best[1:].split(".H"))
                table = tables[view]["test"]
                real = np.array([head_records[view][key][bl, bh] for key in table.keys])
                mine = hits.cpu().numpy()
                info["agreement_" + view] = dict(
                    both=float((mine & real).mean()),
                    probe_only=float((mine & ~real).mean()),
                    head_only=float((~mine & real).mean()),
                    neither=float((~mine & ~real).mean()),
                )
            cell[training] = info
        probes["L%d" % l] = cell
        print(
            "  layer %d: unseen->unseen %.3f, original->unseen %.3f, original->original %.3f "
            "(best head: unseen %.3f, original %.3f; chance %.3f; %.1f min)"
            % (
                l,
                cell["samelen"]["test_samelen"],
                cell["identity"]["test_samelen"],
                cell["identity"]["test_identity"],
                heads["samelen"]["best_accuracy"],
                heads["identity"]["best_accuracy"],
                chance,
                (time.time() - t0) / 60,
            ),
            flush=True,
        )
    return dict(
        model=source_label(model_dir),
        n_layer=layout.L,
        n_head=layout.H,
        max_len=a.max_len,
        n_functions=len(functions),
        n_functions_dropped_by_checks=dict(dropped),
        n_train_functions=len(train_functions),
        n_dev_functions=len(dev_functions),
        n_train_items=tables[VIEWS[0]]["train"].n,
        n_dev_items=tables[VIEWS[0]]["dev"].n,
        n_test_items=n_test,
        chance=chance,
        layers=layers,
        rank=a.probe_rank,
        epochs=a.probe_epochs,
        heads=heads,
        probes=probes,
        names=env.names_report(),
        minutes=(time.time() - t0) / 60,
    )


def main(argv=None):
    from run import main as run_main

    return run_main(argv, experiment="pointerprobe")


if __name__ == "__main__":
    sys.exit(main())
