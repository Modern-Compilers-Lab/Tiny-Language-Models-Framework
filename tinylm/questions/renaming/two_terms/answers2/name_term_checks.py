"""Is the name-dependent term a property of the strings? (read-only, stored routes records)

For every unit (an item whose variable a is in an exchanged pair (a, b)):
  N       the name-dependent term of the original names (exchange of a and b);
  N_rand  that of two random strings put on a and b, measured by exchanging them;
  E       what the code expects of the two original strings, with a and b hidden (P2);
  E_rand  the same for the random strings, in their own code;
  F       log training frequency of the first token of a's string minus that of b's string
          (CodeParrot counts of the model's tokenizer), for the original and the random strings;
  O       the same with the readout's constant offset of the two first tokens (StarCoder family).
The frequency and the offset are properties of the strings alone, fixed before any code is read.
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import answers2_analysis as A  # noqa: E402

RA = A.RA
EXP = Path(f"/scratch/{os.environ['USER']}/om_runs/experiments")
COUNTS = {
    "qwen": EXP / "lexicons/qwen/token_counts.npy",
    "deepseek": EXP / "lexicons/deepseek/token_counts.npy",
    "codellama": EXP / "lexicons/codellama/token_counts.npy",
}
DEFAULT = EXP / "starcoder-codeparrot-lr3e-4/lexicon/token_counts.npy"


def counts_for(name):
    for key, path in COUNTS.items():
        if key in name:
            return np.load(path).astype(float)
    return np.load(DEFAULT).astype(float)


def unit_tokens(z):
    """Per unit (RA.units order): first tokens and offsets of a's and b's strings, original and random."""
    _, start = RA.offsets(z, "identity")
    cols = {k: [] for k in ("ta", "tb", "ra", "rb", "oa", "ob", "roa", "rob")}
    for p in [str(v) for v in z["views"] if str(v).startswith("pair")]:
        k = p[len("pair") :]
        partner = z[p + ".partner"].astype(int)
        items = np.nonzero(partner >= 0)[0]
        ia = start[items] + z["identity.gold_c"][items]
        ib = start[items] + partner[items]
        ok = np.ones(len(items), bool)
        for view in ("identity", p):
            ta, tb = z[view + ".c_tok"][ia], z[view + ".c_tok"][ib]
            ok &= (ta >= 0) & (tb >= 0) & (ta != tb)
        rv = "rand" + k
        cols["ta"].append(z["identity.c_tok"][ia][ok])
        cols["tb"].append(z["identity.c_tok"][ib][ok])
        cols["ra"].append(z[rv + ".c_tok"][ia][ok])
        cols["rb"].append(z[rv + ".c_tok"][ib][ok])
        cols["oa"].append(z["identity.c_off"][ia][ok])
        cols["ob"].append(z["identity.c_off"][ib][ok])
        cols["roa"].append(z[rv + ".c_off"][ia][ok])
        cols["rob"].append(z[rv + ".c_off"][ib][ok])
    return {k: np.concatenate(v) for k, v in cols.items()}


def multi_r(y, xs):
    keep = np.isfinite(y)
    for x in xs:
        keep &= np.isfinite(x)
    X = np.stack([np.ones(keep.sum())] + [x[keep] for x in xs], 1)
    w, *_ = np.linalg.lstsq(X, y[keep], rcond=None)
    return float(np.corrcoef(X @ w, y[keep])[0, 1])


def logf(counts, tok):
    tok = tok.astype(int)
    out = np.full(len(tok), np.nan)
    good = (tok >= 0) & (tok < len(counts))
    out[good] = np.log10(counts[tok[good]] + 1)
    return out


for label, names, kind in A.GROUPS:
    if A.ONLY and label not in A.ONLY and kind not in A.ONLY:
        continue
    us, ts = [], []
    for k, name in enumerate(names):
        z = A.routes_items(name)
        if z is None:
            continue
        u = RA.units(z)
        t = unit_tokens(z)
        if len(t["ta"]) != len(u["S"]):
            raise ValueError("unit order mismatch in %s" % name)
        c = counts_for(name)
        t["F"] = logf(c, t["ta"]) - logf(c, t["tb"])
        t["F_rand"] = logf(c, t["ra"]) - logf(c, t["rb"])
        t["O"] = t["oa"].astype(float) - t["ob"].astype(float)
        t["O_rand"] = t["roa"].astype(float) - t["rob"].astype(float)
        us.append(u)
        ts.append(t)
    u = {key: np.concatenate([p[key] for p in us]) for key in us[0]}
    t = {key: np.concatenate([p[key] for p in ts]) for key in ts[0]}
    N, Nr, E, Er = u["N"], u["N_rand"], u["d_pair_hidden"], u["d_rand_hidden"]
    has_off = np.nanstd(t["O_rand"]) > 0
    line = (
        "%-24s N_rand~F %.2f (slope %.2f) | N_rand~E_rand %.2f | N_rand~F+E_rand %.2f"
        % (
            label,
            RA.corr(Nr, t["F_rand"]),
            RA.slope(t["F_rand"], Nr),
            RA.corr(Nr, Er),
            multi_r(Nr, [t["F_rand"], Er]),
        )
    )
    if has_off:
        line += " | N_rand~O %.2f" % RA.corr(Nr, t["O_rand"])
    line += " || N~F %.2f | N~E %.2f | N~F+E %.2f | N_rand sd %.2f, N sd %.2f" % (
        RA.corr(N, t["F"]),
        RA.corr(N, E),
        multi_r(N, [t["F"], E]),
        np.nanstd(Nr),
        np.nanstd(N),
    )
    print(line, flush=True)
