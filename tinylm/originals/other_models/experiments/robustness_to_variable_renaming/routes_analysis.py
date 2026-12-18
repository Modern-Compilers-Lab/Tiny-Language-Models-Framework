"""Analysis of routes_items.npz: the structure term and the name term of the choice of a variable.

A unit is an item of an exchanged view whose variable a is in the exchanged pair and whose
partner b was written before the item, with clean and distinct first tokens for a and b in the
original and in the exchanged view. For a unit, with D = z(a) - z(b) (logits of the first
tokens):

  S = (D_orig + D_exch) / 2     the structure term: what the model prefers a for, whatever a
                                and b are called;
  N = (D_orig - D_exch) / 2     the name term: what the model prefers the name of a for,
                                whatever variable carries it.

Measurements made without the natural exchange check the definition:

  S_rand    the structure term measured again, with a and b renamed to random strings and those
            exchanged (views randK and randxK): if s follows the variable, S_rand = S, and the
            name terms of the random strings cancel;
  D_unseen  the preference with every variable renamed: S plus the random strings' name terms;
  D_context the preference between the two strings of the code with every variable hidden, and
  D_pair_hidden  the same with only a and b hidden: what the code, with the names of the other
            variables, expects of each string; N should follow it.
  E_absent  the logit difference of the two original names in the code where a and b carry
            random strings, so that neither string is a variable there: a string without a
            variable has no structure term, so z = s + m predicts E_absent = N. E_rand_absent is
            the same for the random strings, in the original code, against N_rand.

Every quantity is computed in logits and in raw units: (logit - the token's constant offset) x the
scale by which the final normalisation divides the stream at the decision. The normalisation
divides all the logits of a pass by one number that depends on the whole stream (a strong copy
inflates it), so differences from two passes are in the same units only in raw units, where the
contributions of the components add exactly.
"""

import numpy as np

EPS = 1e-6
CHOICES = ("a", "b", "other")


def offsets(z, view):
    n = z[view + ".n_cand"].astype(int)
    return n, np.concatenate([[0], np.cumsum(n)[:-1]]).astype(int)


def choices(z, view):
    """Per item, the candidate ranked first among the usable ones (clean first token, and not
    the right token unless it is the right variable), or -1."""
    n, start = offsets(z, view)
    tok, logit = z[view + ".c_tok"], z[view + ".c_logit"].astype(float)
    gold_c, gold_tok = z[view + ".gold_c"].astype(int), z[view + ".gold_tok"]
    out = np.full(len(n), -1)
    for i in range(len(n)):
        s, k = start[i], n[i]
        t, v = tok[s : s + k], logit[s : s + k].copy()
        usable = (t >= 0) & ((np.arange(k) == gold_c[i]) | (t != gold_tok[i])) & np.isfinite(v)
        if usable.any():
            v[~usable] = -np.inf
            out[i] = int(np.argmax(v))
    return out


def corr(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.std(x[keep]) == 0 or np.std(y[keep]) == 0:
        return None
    return float(np.corrcoef(x[keep], y[keep])[0, 1])


def mean_of(*arrays):
    """Elementwise mean of the finite values, NaN where there are none."""
    stack = np.stack([np.asarray(a, float) for a in arrays])
    ok = np.isfinite(stack)
    count = ok.sum(0)
    return np.where(count > 0, np.where(ok, stack, 0.0).sum(0) / np.maximum(count, 1), np.nan)


def slope(x, y):
    """Least-squares slope of y on x."""
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.var(x[keep]) == 0:
        return None
    return float(np.polyfit(x[keep], y[keep], 1)[0])


def cluster_mean(values, groups, boot=500, seed=0):
    """Mean and a 95% interval from resampling whole functions."""
    keep = np.isfinite(values)
    values, groups = values[keep], groups[keep]
    if not len(values):
        return dict(mean=None, lo=None, hi=None, n=0)
    ids, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(boot, len(ids)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(mean=float(values.mean()), lo=float(np.quantile(means, 0.025)),
                hi=float(np.quantile(means, 0.975)), n=int(len(values)))


def units(z):
    """Arrays over all units of all exchanged views."""
    views = [str(v) for v in z["views"]]
    pairs = [v for v in views if v.startswith("pair")]
    ks = [int(k) for k in z["ks"]]
    n, start = offsets(z, "identity")
    for view in views:
        if not (z[view + ".n_cand"] == n).all() or not (z[view + ".fn"] == z["identity.fn"]).all():
            raise ValueError("The views do not hold the same items and candidates")
    pick = {view: choices(z, view) for view in ("identity", "samelen") + tuple(pairs)}
    flat = len(z["identity.c_tok"])
    nan = np.full(flat, np.nan)

    def get(view, key):
        return z.get(view + "." + key, nan if key.startswith("c_") else np.full(len(n), np.nan))

    def raw(view, key, scale_key, tokens_of=None):
        """(logit - the token's offset) x the scale of the final normalisation: the sum of the
        components' contributions, the same units in every pass."""
        offset = get(tokens_of or view, "c_off")
        return (get(view, key).astype(float) - offset) * np.repeat(get(view, scale_key).astype(float), n)

    parts = []
    for p in pairs:
        k_pair = p[len("pair"):]
        rand, randx = "rand" + k_pair, "randx" + k_pair
        partner = z[p + ".partner"].astype(int)
        items = np.nonzero(partner >= 0)[0]
        gold = z["identity.gold_c"].astype(int)[items]
        other = partner[items]
        ia, ib = start[items] + gold, start[items] + other
        g = lambda view, key: z[view + "." + key]  # noqa: E731
        ok = np.ones(len(items), bool)
        for view in ("identity", p):
            ta, tb = g(view, "c_tok")[ia], g(view, "c_tok")[ib]
            ok &= (ta >= 0) & (tb >= 0) & (ta != tb)

        def clean(view):
            """Both first tokens clean and distinct in this view."""
            if view + ".c_tok" not in z:
                return np.zeros(len(items), bool)
            ta, tb = g(view, "c_tok")[ia], g(view, "c_tok")[ib]
            return (ta >= 0) & (tb >= 0) & (ta != tb)

        unseen_ok = clean("samelen")

        def random_ok(first, second):
            """The random pair of this exchange, with clean tokens and the same partner."""
            ok_ = clean(first) & clean(second)
            for view in (first, second):
                ok_ &= (z[view + ".partner"].astype(int)[items] == other) if view + ".partner" in z else False
            return ok_

        rand_ok = random_ok(rand, randx)
        rerand, rerandx = "rerand" + k_pair, "rerandx" + k_pair
        rerand_ok = random_ok(rerand, rerandx)

        def diff(values, log=False):
            x, y = values[ia].astype(float), values[ib].astype(float)
            return np.log(x + EPS) - np.log(y + EPS) if log else x - y

        def kind(view):
            c = pick[view][items]
            return np.where(c == gold, 0, np.where(c == other, 1, 2))

        cell = dict(
            fn=g("identity", "fn")[items],
            view=np.full(len(items), pairs.index(p)),
            n_cand=n[items],
            same_len=g("identity", "c_len")[ia] == g("identity", "c_len")[ib],
            d_orig=diff(get("identity", "c_logit")),
            d_exch=diff(get(p, "c_logit")),
            d_unseen=np.where(unseen_ok, diff(get("samelen", "c_logit")), np.nan),
            d_context=diff(get("identity", "c_hid")),
            d_context_exch=diff(get(p, "c_hid")),
            d_pair_hidden=diff(get(p, "c_hidab")),
            d_rand=np.where(rand_ok, diff(get(rand, "c_logit")), np.nan),
            d_randx=np.where(rand_ok, diff(get(randx, "c_logit")), np.nan),
            d_rand_hidden=np.where(rand_ok, diff(get(rand, "c_hidab")), np.nan),
            d_rerand=np.where(rerand_ok, diff(get(rerand, "c_logit")), np.nan),
            d_rerandx=np.where(rerand_ok, diff(get(rerandx, "c_logit")), np.nan),
            r_orig=diff(raw("identity", "c_logit", "scale")),
            r_exch=diff(raw(p, "c_logit", "scale")),
            r_unseen=np.where(unseen_ok, diff(raw("samelen", "c_logit", "scale")), np.nan),
            r_context=diff(raw("identity", "c_hid", "scale_hid")),
            r_pair_hidden=diff(raw(p, "c_hidab", "scale_hidab", tokens_of="identity")),
            r_rand=np.where(rand_ok, diff(raw(rand, "c_logit", "scale")), np.nan),
            r_randx=np.where(rand_ok, diff(raw(randx, "c_logit", "scale")), np.nan),
            r_rand_hidden=np.where(rand_ok, diff(raw(rand, "c_hidab", "scale_hidab")), np.nan),
            r_rerand=np.where(rerand_ok, diff(raw(rerand, "c_logit", "scale")), np.nan),
            r_rerandx=np.where(rerand_ok, diff(raw(rerandx, "c_logit", "scale")), np.nan),
            # The two strings of the pair where no variable carries them: the original names in the
            # code where a and b carry random strings (two random sets, both arrangements), and the
            # random strings in the original code.
            e_absent=np.where(rand_ok, diff(get(rand, "c_alt")), np.nan),
            e_absent_x=np.where(rand_ok, diff(get(randx, "c_alt")), np.nan),
            e_absent_re=np.where(rerand_ok, diff(get(rerand, "c_alt")), np.nan),
            e_absent_rex=np.where(rerand_ok, diff(get(rerandx, "c_alt")), np.nan),
            e_rand_absent=np.where(rand_ok, diff(get(rand, "c_alt_id")), np.nan),
            e_rerand_absent=np.where(rerand_ok, diff(get(rerand, "c_alt_id")), np.nan),
            # The tokens' constant offsets: what the readout prefers with no context at all.
            base=diff(get("identity", "c_off")),
            # How much the copy heads attend to the pair in the original code.
            w_pair=get("identity", "c_att")[ia].astype(float) + get("identity", "c_att")[ib].astype(float),
            a_orig=diff(get("identity", "c_att"), log=True),
            a_exch=diff(get(p, "c_att"), log=True),
            a_unseen=diff(get("samelen", "c_att"), log=True),
            a_rand=np.where(rand_ok, diff(get(rand, "c_att"), log=True), np.nan),
            a_randx=np.where(rand_ok, diff(get(randx, "c_att"), log=True), np.nan),
            a_rerand=np.where(rerand_ok, diff(get(rerand, "c_att"), log=True), np.nan),
            a_rerandx=np.where(rerand_ok, diff(get(rerandx, "c_att"), log=True), np.nan),
            choice_orig=kind("identity"),
            choice_exch=kind(p),
            choice_unseen=kind("samelen"),
        )
        for k in ks:
            cell["u%d_orig" % k] = diff(get("identity", "c_u%d" % k))
            cell["u%d_exch" % k] = diff(get(p, "c_u%d" % k))
        parts.append({key: value[ok] for key, value in cell.items()})
    if not parts:
        return None
    u = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    for units, prefix in (("", "d_"), ("_raw", "r_")):
        u["S" + units] = (u[prefix + "orig"] + u[prefix + "exch"]) / 2
        u["N" + units] = (u[prefix + "orig"] - u[prefix + "exch"]) / 2
        # The structure and name terms measured again with random strings on the same pair, and
        # with a second, independent set of random strings.
        u["S_rand" + units] = (u[prefix + "rand"] + u[prefix + "randx"]) / 2
        u["N_rand" + units] = (u[prefix + "rand"] - u[prefix + "randx"]) / 2
        u["S_rerand" + units] = (u[prefix + "rerand"] + u[prefix + "rerandx"]) / 2
        u["N_rerand" + units] = (u[prefix + "rerand"] - u[prefix + "rerandx"]) / 2
    u["S_att"], u["N_att"] = (u["a_orig"] + u["a_exch"]) / 2, (u["a_orig"] - u["a_exch"]) / 2
    for tag in ("rand", "rerand"):
        u["S_att_" + tag] = (u["a_" + tag] + u["a_%sx" % tag]) / 2
        u["N_att_" + tag] = (u["a_" + tag] - u["a_%sx" % tag]) / 2
    u["e_absent_mean"] = mean_of(u["e_absent"], u["e_absent_x"], u["e_absent_re"], u["e_absent_rex"])
    for k in ks:
        u["S_u%d" % k] = (u["u%d_orig" % k] + u["u%d_exch" % k]) / 2
        u["N_u%d" % k] = (u["u%d_orig" % k] - u["u%d_exch" % k]) / 2
    return u


def tests(u):
    """The tests of the definition, in logits and in raw units (logits x the final-norm scale)."""
    out = {}
    for units, suffix, pre in (("logits", "", "d_"), ("raw", "_raw", "r_")):
        S, N = u["S" + suffix], u["N" + suffix]
        S_rand, N_rand = u["S_rand" + suffix], u["N_rand" + suffix]
        cell = dict(
            S=float(np.nanmean(S)), N=float(np.nanmean(N)),
            # P1: the structure term follows the variable: the same with random strings ...
            invariance_corr=corr(S, S_rand), invariance_slope=slope(S, S_rand),
            invariance_n=int(np.isfinite(S_rand).sum()),
            S_rand=float(np.nanmean(S_rand)) if np.isfinite(S_rand).any() else None,
            N_rand=float(np.nanmean(N_rand)) if np.isfinite(N_rand).any() else None,
            N_rand_sd=float(np.nanstd(N_rand)) if np.isfinite(N_rand).any() else None,
            N_sd=float(np.nanstd(N)),
            # ... and with every variable renamed (the first test).
            unseen_corr=corr(S, u[pre + "unseen"]), unseen_slope=slope(S, u[pre + "unseen"]),
            # The ceiling: two measurements with random strings, two different sets.
            retest_corr=corr(S_rand, u["S_rerand" + suffix]),
            retest_n=int((np.isfinite(S_rand) & np.isfinite(u["S_rerand" + suffix])).sum()),
            invariance2_corr=corr(S, u["S_rerand" + suffix]),
            # Against the mean of the two random sets, a more reliable measurement.
            invariance_mean_corr=corr(S, (S_rand + u["S_rerand" + suffix]) / 2),
            # P2: the name term follows what the code expects of the two strings.
            context_all_corr=corr(N, u[pre + "context"]), context_all_slope=slope(u[pre + "context"], N),
            context_pair_corr=corr(N, u[pre + "pair_hidden"]),
            context_pair_slope=slope(u[pre + "pair_hidden"], N),
            # ... and so does the name term of random strings.
            context_rand_corr=corr(N_rand, u[pre + "rand_hidden"]),
            context_rand_slope=slope(u[pre + "rand_hidden"], N_rand),
            N_retest_corr=corr(N_rand, u["N_rerand" + suffix]),
        )
        if units == "logits":
            # P2 from the definition: a string that no variable carries has no structure term, so
            # its logit is its name term alone; the difference of the two strings where they are
            # absent is the name term (slope 1), for the original names and for random strings.
            cell.update(
                absent_corr=corr(N, u["e_absent"]), absent_slope=slope(u["e_absent"], N),
                absent_n=int((np.isfinite(N) & np.isfinite(u["e_absent"])).sum()),
                absent_mean_corr=corr(N, u["e_absent_mean"]), absent_mean_slope=slope(u["e_absent_mean"], N),
                absent_rand_corr=corr(N_rand, u["e_rand_absent"]),
                absent_rand_slope=slope(u["e_rand_absent"], N_rand),
                absent_rerand_corr=corr(u["N_rerand"], u["e_rerand_absent"]),
                # The two measurements where the strings are absent, against each other.
                absent_retest_corr=corr(u["e_absent"], u["e_absent_re"]),
                # The tokens' constant offsets alone: how much of it needs no context.
                base_corr=corr(N, u["base"]),
            )
            # Renaming predicted from the original code alone: the preference once a and b carry
            # random strings is their structure term plus the random strings' fit where they are
            # absent, counted at the gain that the natural names show.
            gain = cell["absent_slope"]
            cell.update(
                renaming_gain=gain,
                renaming_corr=corr(u["d_rand"], S + gain * u["e_rand_absent"]) if gain is not None else None,
                renaming_S_corr=corr(u["d_rand"], S),
                renaming_n=int((np.isfinite(u["d_rand"]) & np.isfinite(S) & np.isfinite(u["e_rand_absent"])).sum()),
            )
        # The expectation counts less when the copy heads attend strongly to the pair.
        for label, lo, hi in (("low", 0.0, 0.3), ("mid", 0.3, 0.8), ("high", 0.8, np.inf)):
            m = (u["w_pair"] >= lo) & (u["w_pair"] < hi)
            cell["context_pair_%s_corr" % label] = corr(N[m], u[pre + "pair_hidden"][m])
            cell["context_pair_%s_slope" % label] = slope(u[pre + "pair_hidden"][m], N[m])
            cell["context_pair_%s_n" % label] = int(m.sum())
            if units == "logits":
                cell["absent_%s_corr" % label] = corr(N[m], u["e_absent"][m])
                cell["absent_%s_slope" % label] = slope(u["e_absent"][m], N[m])
        out[units] = cell
    return out


def shares(kinds):
    return {name: float((kinds == i).mean()) if len(kinds) else None for i, name in enumerate(CHOICES)}


def by_bins(u, key, edges=None, count=5):
    """Units grouped by quantiles of u[key]: the choices and the two terms in each group."""
    x = u[key]
    if edges is None:
        edges = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, count + 1))
    out = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & ((x <= hi) if i == len(edges) - 2 else (x < hi))
        out.append(dict(
            lo=float(lo), hi=float(hi), n=int(m.sum()), mean=float(np.mean(x[m])) if m.any() else None,
            S=float(np.mean(u["S"][m])) if m.any() else None,
            N=float(np.mean(u["N"][m])) if m.any() else None,
            orig=shares(u["choice_orig"][m]), exchanged=shares(u["choice_exch"][m]),
            unseen=shares(u["choice_unseen"][m]),
        ))
    return out


def summarize(z):
    views = [str(v) for v in z["views"]]
    ks = [int(k) for k in z["ks"]]
    out = dict(views={})
    for view in views:
        pick = choices(z, view)
        n = z[view + ".n_cand"].astype(int)
        out["views"][view] = dict(
            n=int(len(n)),
            accuracy=float(z[view + ".right"].mean()),
            among=float((pick == z[view + ".gold_c"]).mean()),
            chance=float((1 / n).mean()),
        )
    u = units(z)
    if u is None or not len(u["S"]):
        out["decomposition"] = dict(n=0)
        return out
    fn = u["fn"]
    d = dict(
        n=int(len(u["S"])),
        functions=int(len(np.unique(fn))),
        S=cluster_mean(u["S"], fn),
        N=cluster_mean(u["N"], fn),
        S_positive=float((u["S"] > 0).mean()),
        N_positive=float((u["N"] > 0).mean()),
        d_orig=cluster_mean(u["d_orig"], fn),
        d_exch=cluster_mean(u["d_exch"], fn),
        S_vs_unseen=dict(corr=corr(u["S"], u["d_unseen"]), slope=slope(u["S"], u["d_unseen"]),
                         unseen=cluster_mean(u["d_unseen"], fn)),
        N_vs_context=dict(corr=corr(u["N"], u["d_context"]), slope=slope(u["d_context"], u["N"]),
                          context=cluster_mean(u["d_context"], fn)),
        # With every variable hidden the two views differ only by the positions that names of
        # different lengths move: zero for names of the same length, small otherwise.
        context_shift=dict(
            same_len=float(np.nanmax(np.abs(u["d_context"] + u["d_context_exch"])[u["same_len"]]))
            if u["same_len"].any() else None,
            mean_abs=float(np.nanmean(np.abs(u["d_context"] + u["d_context_exch"]))),
            share_same_len=float(u["same_len"].mean()),
        ),
        same_len=dict(S=cluster_mean(u["S"][u["same_len"]], fn[u["same_len"]]),
                      N=cluster_mean(u["N"][u["same_len"]], fn[u["same_len"]]),
                      S_vs_unseen=corr(u["S"][u["same_len"]], u["d_unseen"][u["same_len"]]),
                      N_vs_context=corr(u["N"][u["same_len"]], u["d_context"][u["same_len"]])),
        heads=dict(S=cluster_mean(u["S_att"], fn), N=cluster_mean(u["N_att"], fn),
                   unseen=cluster_mean(u["a_unseen"], fn),
                   S_vs_unseen=corr(u["S_att"], u["a_unseen"]), S_vs_output=corr(u["S_att"], u["S"])),
        spread={str(k): dict(S=cluster_mean(u["S_u%d" % k], fn), N=cluster_mean(u["N_u%d" % k], fn))
                for k in ks},
        choice=dict(identity=shares(u["choice_orig"]), exchanged=shares(u["choice_exch"]),
                    unseen=shares(u["choice_unseen"])),
        by_context=by_bins(u, "d_context"),
        by_structure=by_bins(u, "S"),
        tests=tests(u),
    )
    out["decomposition"] = d
    return out
