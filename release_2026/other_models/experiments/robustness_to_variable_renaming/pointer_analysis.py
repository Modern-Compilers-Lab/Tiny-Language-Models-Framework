"""Summaries of the pointer records (pointer_items.npz); needs no model.

Run as a script to recompute the summary of a finished run:
    python pointer_analysis.py RUN/results/pointer_items.npz [--out summary.json]
"""

import argparse
import json
import sys

import numpy as np

INTERVENTIONS = (
    "sharp2",
    "sharp4",
    "varsonly",
    "selfforce",
    "oracle",
    "mix25",
    "mix50",
    "mix75",
)
PRED_KINDS = ("gold", "other_candidate", "other_identifier", "not_identifier")
CAND_BINS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 10**6))
BINS = 10


def mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None


def rate(mask, within=None):
    mask = np.asarray(mask, dtype=bool)
    if within is not None:
        mask = mask[np.asarray(within, dtype=bool)]
    return float(mask.mean()) if len(mask) else None


class Items:
    """One view of the records: item arrays, candidate arrays and the link between them."""

    def __init__(self, z, view):
        self.z, self.view = z, view
        self.n_cand = self["n_cand"].astype(int)
        self.n = len(self.n_cand)
        self.start = np.concatenate([[0], np.cumsum(self.n_cand)[:-1]]).astype(int)
        self.item_of = np.repeat(np.arange(self.n), self.n_cand)
        self.column = np.arange(len(self.item_of)) - self.start[self.item_of]
        self.gold_c = self["gold_c"].astype(int)
        self.gold_row = self.start + self.gold_c
        self.width = int(self.n_cand.max()) if self.n else 0

    def __getitem__(self, key):
        return self.z[self.view + "." + key]

    def has(self, key):
        return self.view + "." + key in self.z

    def padded(self, values, fill):
        out = np.full((self.n, self.width), fill, dtype=float)
        out[self.item_of, self.column] = values
        return out

    def total(self, values):
        return np.bincount(self.item_of, weights=values, minlength=self.n)

    def head_sum(self, key, heads):
        values = self[key]
        return sum(values[:, l, h].astype(np.float64) for l, h in heads)


def calibration(confidence, correct):
    """Reliability of a top choice: per bin of confidence, how often it is right."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    edges = np.linspace(0, 1, BINS + 1)
    which = np.clip(np.digitize(confidence, edges) - 1, 0, BINS - 1)
    rows, error = [], 0.0
    for b in range(BINS):
        m = which == b
        if not m.any():
            continue
        rows.append(
            dict(
                low=float(edges[b]),
                n=int(m.sum()),
                confidence=float(confidence[m].mean()),
                accuracy=float(correct[m].mean()),
            )
        )
        error += m.mean() * abs(confidence[m].mean() - correct[m].mean())
    return dict(ece=float(error), bins=rows)


def softmax_rows(matrix):
    """Softmax over the finite entries of each row; the other entries become 0."""
    finite = np.isfinite(matrix)
    shifted = np.where(finite, matrix, -np.inf)
    top = shifted.max(1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    e = np.where(finite, np.exp(shifted - top), 0.0)
    total = e.sum(1, keepdims=True)
    return np.divide(e, total, out=np.zeros_like(e), where=total > 0)


def line_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return dict(n=int(len(x)), slope=float(slope), intercept=float(intercept), r=float(np.corrcoef(x, y)[0, 1]))


def pointer_choice(it, heads):
    """Per item: the variable the heads attend to most, the share of the correct one among
    the variables, and the heads' mean attention on variables."""
    score = it.head_sum("c_att", heads)
    choice = it.padded(score, -np.inf).argmax(1)
    total = it.total(score)
    share = np.divide(score[it.gold_row], total, out=np.zeros(it.n), where=total > 0)
    top = it.padded(score, -np.inf).max(1)
    confidence = np.divide(top, total, out=np.zeros(it.n), where=total > 0)
    return SimpleChoice(choice, share, total / len(heads), confidence, score)


class SimpleChoice:
    def __init__(self, choice, share, mass, confidence, score):
        self.choice, self.share, self.mass = choice, share, mass
        self.confidence, self.score = confidence, score


def candidate_calibration(it, score):
    """Reliability of the share of attention of every candidate (items with two or more)."""
    total = it.total(score)[it.item_of]
    share = np.divide(score, total, out=np.zeros_like(score), where=total > 0)
    several = (it.n_cand > 1)[it.item_of]
    return calibration(share[several], it["c_is_gold"].astype(bool)[several])


def name_heads(z, k=3):
    """The k heads whose own first choice is best with the original names, and how often their
    joint first choice is right with the original and with unseen names."""
    a, b = Items(z, "identity"), Items(z, "samelen")
    L, H = (int(v) for v in z["shape"])
    att = a["c_att"]
    solo = np.array(
        [[float((a.padded(att[:, l, h].astype(float), -np.inf).argmax(1) == a.gold_c).mean()) for h in range(H)]
         for l in range(L)]
    )
    heads = [(int(i) // H, int(i) % H) for i in np.argsort(-solo.ravel())[:k]]
    out = dict(heads=["L%d.H%d" % h for h in heads], best_original=float(solo.max()))
    for name, it in (("original", a), ("unseen", b)):
        score = it.head_sum("c_att", heads)
        out[name] = float((it.padded(score, -np.inf).argmax(1) == it.gold_c).mean())
    l, h = heads[0]
    out["best_unseen"] = float((b.padded(b["c_att"][:, l, h].astype(float), -np.inf).argmax(1) == b.gold_c).mean())
    return out


def restricted(it, key):
    """Is the correct token the best among the candidates' tokens? And the candidates'
    probabilities when the vocabulary is cut down to them."""
    logit = it[key].astype(float)
    tok = it["c_tok"].astype(int)
    gold_tok = it["gold_tok"].astype(int)[it.item_of]
    is_gold = it["c_is_gold"].astype(bool)
    # A candidate that would be written with the same first token is not a rival.
    rival = np.where((tok == gold_tok) & ~is_gold, np.nan, logit)
    matrix = it.padded(np.where(np.isfinite(rival), rival, -np.inf), -np.inf)
    best = matrix.argmax(1)
    probs = softmax_rows(matrix)
    return best == it.gold_c, probs[np.arange(it.n), best], probs[np.arange(it.n), it.gold_c]


def view_summary(z, view, ks, heads, names):
    it = Items(z, view)
    right = it["right"].astype(bool)
    pred_kind = it["pred_kind"].astype(int)
    out = dict(
        n=it.n,
        accuracy=rate(right),
        mean_candidates=mean(it.n_cand),
        chance=mean(1 / it.n_cand),
        logp=mean(it["logp"]),
        margin_median=float(np.median(it["margin"])),
        p_candidates=mean(it["p_cands"]),
        same_token=rate(it["same_token"]),
        predicted=dict(
            all={k: rate(pred_kind == i) for i, k in enumerate(PRED_KINDS)},
            wrong={k: rate(pred_kind == i, ~right) for i, k in enumerate(PRED_KINDS)},
        ),
    )
    dist = it.padded(it["c_dist_last"].astype(float), np.inf)
    n_occ = it.padded(it["c_n_occ"].astype(float), -np.inf)
    out["heuristics"] = dict(
        most_recent=rate(dist.argmin(1) == it.gold_c),
        most_frequent=rate(n_occ.argmax(1) == it.gold_c),
    )
    model_right, model_conf, _ = restricted(it, "c_logit")
    prior_right, _, _ = restricted(it, "c_hid_logit")
    out["restricted"] = dict(
        accuracy=rate(model_right),
        calibration=calibration(model_conf, model_right),
    )
    out["hidden_all"] = dict(
        accuracy=rate(it["hid_right"]),
        restricted_accuracy=rate(prior_right),
        logp=mean(it["hid_logp"]),
        margin_median=float(np.median(it["hid_margin"])),
        p_candidates=mean(it["hid_p_cands"]),
        gold_logit_minus_best_non_candidate=float(
            np.median(it["hid_gold_logit"] - it["hid_best_out"])
        ),
        predicted={k: rate(it["hid_pred_kind"] == i) for i, k in enumerate(PRED_KINDS)},
    )
    out["hidden_own"] = dict(
        accuracy=rate(it["own_right"]),
        margin_median=float(np.median(it["own_margin"])),
        lift_median=float(np.median(it["margin"] - it["own_margin"])),
    )

    L, H = (int(v) for v in z["shape"])
    every = [(l, h) for l in range(L) for h in range(H)]
    dla_all = it.head_sum("c_dla", every)
    lift = it["c_logit"].astype(float) - it["c_hid_logit"].astype(float)
    is_gold = it["c_is_gold"].astype(bool)
    out["copy_logit"] = dict(
        gold_direct=mean(dla_all[is_gold]),
        other_direct=mean(dla_all[~is_gold]),
        gold_lift=mean(lift[is_gold]),
        other_lift=mean(lift[~is_gold]),
        lift_on_direct_all=line_fit(dla_all, lift),
        lift_on_direct_gold=line_fit(dla_all[is_gold], lift[is_gold]),
    )
    direct_choice = it.padded(np.where(np.isfinite(dla_all), dla_all, -np.inf), -np.inf).argmax(1)
    out["copy_logit"]["direct_top1"] = rate(direct_choice == it.gold_c)

    out["pointer"], out["interventions"] = {}, {}
    base_margin = it["margin"].astype(float)
    for ki, k in enumerate(ks):
        ch = pointer_choice(it, heads[:k])
        top1 = ch.choice == it.gold_c
        cell = dict(
            heads=["L%d.H%d" % h for h in heads[:k]],
            top1=rate(top1),
            top1_given_right=rate(top1, right),
            top1_given_wrong=rate(top1, ~right),
            gold_share=mean(ch.share),
            attention_on_variables=mean(ch.mass),
            attention_on_gold=mean(ch.score[it.gold_row] / k),
            calibration=calibration(ch.confidence, top1),
            calibration_candidates=candidate_calibration(it, ch.score),
            by_candidates=[],
            choice_by_prediction={
                ("pointer_right" if flag else "pointer_wrong"): {
                    kind: int(((top1 == flag) & (pred_kind == i)).sum())
                    for i, kind in enumerate(PRED_KINDS)
                }
                for flag in (True, False)
            },
        )
        for low, high in CAND_BINS:
            m = (it.n_cand >= low) & (it.n_cand <= high)
            if m.sum() < 20:
                continue
            cell["by_candidates"].append(
                dict(
                    candidates="%d" % low if low == high else "%d+" % low if high > 10**5 else "%d-%d" % (low, high),
                    n=int(m.sum()),
                    accuracy=rate(right, m),
                    top1=rate(top1, m),
                    chance=mean(1 / it.n_cand[m]),
                    gold_share=mean(ch.share[m]),
                    attention_on_gold=mean((ch.score[it.gold_row] / k)[m]),
                    p_candidates=mean(it["p_cands"][m]),
                    restricted_accuracy=rate(model_right, m),
                )
            )
        out["pointer"]["k%d" % k] = cell

        int_right = it["int_right"][:, ki].astype(bool)
        int_logp = it["int_logp"][:, ki].astype(float)
        int_margin = it["int_margin"][:, ki].astype(float)
        self_choice = it["self_choice"][:, ki].astype(int)
        cell = dict(
            self_choice_is_gold=rate(self_choice == it.gold_c),
            none=dict(accuracy=rate(right), logp=mean(it["logp"]), margin_mean=mean(base_margin)),
        )
        for ni, name in enumerate(names):
            r = int_right[:, ni]
            cell[name] = dict(
                accuracy=rate(r),
                logp=mean(int_logp[:, ni]),
                margin_mean=mean(int_margin[:, ni]),
                repair=rate(r, ~right),
                damage=rate(~r, right),
            )
        out["interventions"]["k%d" % k] = cell

    if it.has("x_right"):
        x_right = it["x_right"].astype(bool)
        controls = dict(
            n=int(len(x_right)),
            accuracy=rate(x_right),
            logp=mean(it["x_logp"]),
        )
        var_att = it["x_var_att"].astype(float)
        for ki, k in enumerate(ks):
            cell = dict(
                attention_on_variables=mean(
                    sum(var_att[:, l, h] for l, h in heads[:k]) / k
                )
            )
            for ni, name in enumerate(names):
                r = it["x_int_right"][:, ki, ni].astype(bool)
                lp = it["x_int_logp"][:, ki, ni].astype(float)
                if not np.isfinite(lp).any():
                    continue
                cell[name] = dict(
                    accuracy=rate(r), logp=mean(lp), damage=rate(~r, x_right), repair=rate(r, ~x_right)
                )
            controls["k%d" % k] = cell
        out["controls"] = controls
    return out


def paired_summary(z, ks, heads):
    a, b = Items(z, "identity"), Items(z, "samelen")
    if a.n != b.n or not np.array_equal(a["fn"], b["fn"]) or not np.array_equal(a["occ"], b["occ"]):
        raise ValueError("The two views do not hold the same items")
    right_a, right_b = a["right"].astype(bool), b["right"].astype(bool)
    failure, retained = right_a & ~right_b, right_a & right_b
    out = dict(
        n=a.n,
        original_right=int(right_a.sum()),
        retention=rate(right_b, right_a),
        failures=int(failure.sum()),
        retained=int(retained.sum()),
    )
    kind_b = b["pred_kind"].astype(int)
    same_token = b["same_token"].astype(bool)
    for ki, k in enumerate(ks):
        ca, cb = pointer_choice(a, heads[:k]), pointer_choice(b, heads[:k])
        top_a, top_b = ca.choice == a.gold_c, cb.choice == b.gold_c
        cell = dict(
            same_choice=rate(ca.choice == cb.choice),
            gold_share_r=float(np.corrcoef(ca.share, cb.share)[0, 1]),
            top1_original=rate(top_a),
            top1_renamed=rate(top_b),
            top1_renamed_on_retained=rate(top_b, retained),
            top1_renamed_on_failures=rate(top_b, failure),
            top1_original_on_retained=rate(top_a, retained),
            top1_original_on_failures=rate(top_a, failure),
            gold_share_renamed_on_retained=mean(cb.share[retained]),
            gold_share_renamed_on_failures=mean(cb.share[failure]),
        )
        groups = dict(
            token_not_copyable=failure & ~same_token,
            pointer_on_another_variable=failure & same_token & ~top_b,
            pointer_right_writes_another_variable=failure & same_token & top_b & (kind_b == 1),
            pointer_right_outvoted_by_non_variable=failure & same_token & top_b & (kind_b >= 2),
        )
        cell["failures"] = {
            name: dict(n=int(m.sum()), share=float(m.sum() / max(1, failure.sum())))
            for name, m in groups.items()
        }
        cell["failures_predicted"] = {
            kind: rate(kind_b == i, failure) for i, kind in enumerate(PRED_KINDS)
        }
        out["k%d" % k] = cell
    return out


def analyze(z):
    views = [str(v) for v in z["views"]]
    ks = [int(k) for k in z["ks"]]
    heads = [tuple(int(v) for v in h) for h in z["heads"]]
    names = [str(n) for n in z["interventions"]]
    out = {view: view_summary(z, view, ks, heads, names) for view in views}
    if {"identity", "samelen"} <= set(views):
        out["paired"] = paired_summary(z, ks, heads)
        out["paired"]["name_heads"] = name_heads(z)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("items", help="pointer_items.npz")
    p.add_argument("--out", help="write the summary here instead of printing it")
    a = p.parse_args(argv)
    summary = analyze(dict(np.load(a.items)))
    text = json.dumps(summary, indent=2)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
