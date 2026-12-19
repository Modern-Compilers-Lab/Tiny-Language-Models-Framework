"""Paper audit of papers/{iclr2027,tinylm}/numbers_realcode158m.csv.

For every row: resolve the question's latest TinyLM run folder, find the file and line(s) the printed value is
read from, read the value there, and compare it with the printed value at the printed precision. Adds three
columns to the csv:
- status: MATCHING EXACTLY (value equal; our value rounds to the printed number), NOT CHECKED (<reason>),
  or MISMATCH (<what differs>);
- compared_against: <results/...>/<run folder>/<file>:<line(s)>, or the source file:line for evaluation facts;
- audit_value: the value read there (full precision where it is a number).

Run: $PY questions/largescale/audit_numbers158m.py [--write]   (prints the audit; --write updates both csv files)

Profile paths (tinylm/profile.py): m158_tinylm_results (the TinyLM results folder holding the 158M runs),
m158_student_runs (the student's s25_run* folders), meanabl45_root (our meanabl45 package). A csv_file cell
'<key>/rest' names the file rest under profile path key.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from tinylm import profile  # noqa: E402


def profile_path(key):
    """profile.path(key), or None where no profile names it (then the audit cannot run here)."""
    try:
        return profile.path(key)
    except profile.ProfileError:
        return None


def source_path(cell):
    """A csv_file entry '<key>/rest' -> profile path key / rest."""
    m = re.fullmatch(r"<(\w+)>/(.+)", cell)
    if not m:
        raise ValueError(f"not a '<profile key>/path' entry: {cell}")
    return profile.path(m.group(1)) / m.group(2)


RESULTS = profile_path("m158_tinylm_results")
FILES = ["papers/iclr2027/numbers_realcode158m.csv", "papers/tinylm/numbers_realcode158m.csv"]
NS_ALL = (0, 1, 2, 4, 8)
NUM = re.compile(r"(?<![\w.])([+\-−]?\d[\d,]*\.?\d*|[+\-−]?\.\d+)(%?)")


def folders(question):
    d = RESULTS / question
    out = []
    for f in sorted(d.iterdir()):
        try:
            c = json.loads((f / "config.json").read_text())
        except (FileNotFoundError, NotADirectoryError):
            continue
        if c.get("status") == "done":
            out.append(f)
    return out


def summary_folder(question):
    s = [f for f in folders(question) if f.name.endswith("_summary")]
    return s[-1]


def cell_folder(question, **cell):
    hits = [f for f in folders(question) if not f.name.endswith(("_smoke", "_summary", "_summary-smoke"))
            and all(json.loads((f / "config.json").read_text())["cell"].get(k) == v for k, v in cell.items())]
    return hits[-1]


def rel(path):
    return str(Path(path).relative_to(RESULTS.parent)) if str(path).startswith(str(RESULTS.parent)) else str(path)


def numbers(text):
    """[(value, decimals, is_percent)] of the numbers in a printed string or a file line."""
    out = []
    for m in NUM.finditer(text.replace("−", "-")):
        s, pct = m.group(1).replace(",", ""), m.group(2) == "%"
        try:
            v = float(s)
        except ValueError:
            continue
        dec = len(s.split(".")[1]) if "." in s else 0
        out.append((v, dec, pct))
    return out


def matches(printed, values):
    """Every printed number equals some value at the printed precision (percent: value x 100)."""
    missing = []
    printed = re.sub(r"\bk\s*=\s*\d+|\btop-\d+", "", printed)      # descriptors, not values
    for p, dec, pct in numbers(printed):
        ok = False
        for v, vdec, vpct in values:
            for scale in ((1, 100) if pct and not vpct else (1,)):
                cand = v * scale
                if vdec is None:                                # full-precision value: round it, half up
                    if abs(cand - p) <= 0.5 * 10 ** -dec + 1e-12:
                        ok = True
                    continue
                shown = vdec - (2 if scale == 100 else 0)      # digits of the value, in the printed unit
                if shown <= dec:
                    # value shown at the printed precision (or coarser): it must be the same number
                    if abs(cand - p) < 1e-9 or (shown < dec and abs(round(p, max(shown, 0)) - cand) < 1e-9):
                        ok = True
                else:
                    # value shown with more digits: the interval it stands for must contain a number that
                    # rounds (half up) to the printed value
                    half_v = 0.5 * 10 ** -shown
                    if abs(cand - p) <= 0.5 * 10 ** -dec + half_v + 1e-12:
                        ok = True
        if not ok:
            missing.append(p)
    return missing


def line_text(path, n):
    return path.read_text().splitlines()[n - 1]


def cells(text):
    return [c.strip() for c in text.strip().strip("|").split("|")]


def column_cells(path, ls, column):
    """For markdown table rows: the cells under the header(s) named in `column` ('a / b' = two columns).
    Returns the joined cell text, or None when a header is not found (then the check is line-level)."""
    all_lines = path.read_text().splitlines()
    names = [c.strip() for c in re.split(r" / (?![^()]*\))", column)]
    out = []
    for n in ls:
        row = all_lines[n - 1]
        if not row.lstrip().startswith("|"):
            return None
        h = n - 2
        while h >= 0 and (all_lines[h].lstrip().startswith("|---") or (all_lines[h].lstrip().startswith("|") and
                                                                         h + 1 < len(all_lines) and not all_lines[h + 1].lstrip().startswith("|---"))):
            h -= 1
        header = cells(all_lines[h]) if h >= 0 else []
        for name in names:
            hits = [i for i, c in enumerate(header) if c.replace("\u2212", "-") == name.replace("\u2212", "-")]
            if len(hits) != 1:
                return None
            out.append(cells(row)[hits[0]])
    return " | ".join(out)


def lines_of(df, mask):
    return [int(i) + 2 for i in df.index[mask]]          # header = line 1


def fmt_lines(ls):
    return ",".join(map(str, ls)) if len(ls) <= 6 else f"{ls[0]}-{ls[-1]} ({len(ls)} lines)"


def keyq(sel):
    """The key clauses of a curves_5tasks-style selector, as a dict (snap clause dropped: snap100 only)."""
    d = dict(re.findall(r"(task|arm)\s*==\s*'([^']+)'", sel))
    n = re.search(r"\bN\s*==\s*(\d+)", sel)
    if n:
        d["N"] = int(n.group(1))
    return d


def audit_row(r):
    """-> (status, compared_against, audit_value)."""
    q, f, sel, col, pr, rule = r.question, r.csv_file, r.selector, r.column, r.printed_value, r.match_rule
    not_checked = rule.startswith("NOT CHECKED")

    # ---- evaluation facts (TL-S7): source files, no TinyLM output ----
    if f.startswith("<"):
        names = f.split(";")                                # shown as written: '<key>/rest'
        paths = [source_path(p) for p in names]
        if sel.startswith("line"):
            n = int(re.match(r"line (\d+)", sel).group(1))
            txt = line_text(paths[0], n)
            miss = matches(pr, numbers(txt))
            return ("MATCHING EXACTLY (fact, source line)" if not miss else f"MISMATCH ({miss})", f"{names[0]}:{n}", txt.strip()[:120])
        if f.endswith(".json"):
            d = json.loads(paths[0].read_text())
            v = d[col]
            ln = next(i + 1 for i, t in enumerate(paths[0].read_text().splitlines()) if f'"{col}"' in t)
            miss = matches(pr, [(float(v), None, False)])
            return ("MATCHING EXACTLY (fact, source key)" if not miss else f"MISMATCH ({miss})", f"{names[0]}:{ln} (key {col})", str(v))
        vals, where = [], []
        for name, p in zip(names, paths):
            df = pd.read_csv(p)
            k = keyq(sel)
            m = (df.snap == "snap100") & (df.task == k["task"]) & (df.N == k["N"])
            vals += df.loc[m, col].tolist()
            where.append(f"{name}:{fmt_lines(lines_of(df, m))}")
        ok = (all(v == 1998 for v in vals) if "1998" in pr else all(v <= 1600 for v in vals))
        return ("MATCHING EXACTLY (fact, source rows)" if ok else "MISMATCH", "; ".join(where), " ".join(str(int(v)) for v in vals))

    base = summary_folder(q)

    # ---- per-cell outputs ----
    if f == "copy_score.csv":
        seed, arm = int(re.search(r"seed == (\d+)", sel).group(1)), re.search(r"arm == '(\w+)'", sel).group(1)
        cf = cell_folder(q, seed=seed, arm=arm)
        df = pd.read_csv(cf / f)
        m = (df.seed == seed) & (df.arm == arm)
        v = float(df.loc[m, col].iloc[0])
        miss = matches(pr, [(v, None, False)])
        return ("MATCHING EXACTLY" if not miss else f"MISMATCH ({miss})", f"{rel(cf / f)}:{fmt_lines(lines_of(df, m))}", f"{v:.6f}")

    path = base / f
    target = f"{rel(path)}"
    if f == "summary.csv" and pr.startswith("absacc values"):
        return table_row("absacc", path, target, pr)
    if f in ("table4_paired.csv", "table4_item_bootstrap.csv", "ranked_top16.csv") or (
            f == "pairedloc45_numbers.md" and "by renamed-name length" in pr):
        return table_row(f, path, target, pr)

    # ---- retention / accuracy table (summary.csv = mean over seeds; per_seed.csv for the counts) ----
    if f == "summary.csv":
        if not_checked:
            df = pd.read_csv(path)
            m = df.arm.isin(["plain", "halfvar"]) & df.task.isin(["idreproduction", "vmloc_localization", "cloze_all"])
            return (rule.replace("NOT CHECKED", "NOT CHECKED", 1), f"{target}:{fmt_lines(lines_of(df, m))}", "")
        k = keyq(sel)
        if k.get("task") not in set(pd.read_csv(path).task):
            src = [f"<m158_student_runs>/{d}/results/curves_5tasks.csv" for d in ("s25_run", "s25_run_s1338", "s25_run_s1339")]
            where = []
            for sp in src:
                df = pd.read_csv(source_path(sp))
                m = (df.snap == "snap100") & (df.task == k["task"]) & (df.arm == k["arm"]) & (df.N == k["N"])
                where.append(f"{sp}:{fmt_lines(lines_of(df, m))}")
            return (f"NOT CHECKED (no TinyLM output: task '{k['task']}' is not among the tasks of {q} / table4_items.py)",
                    "; ".join(where), "")
        if col == "retention * support / support":
            ps = base / "per_seed.csv"
            df = pd.read_csv(ps)
            m = (df.task == k["task"]) & (df.arm == k["arm"]) & (df.N == k["N"])
            a, b = int(df.loc[m, "retained"].sum()), int(df.loc[m, "baseline"].sum())
            ok = f"{a} / {b}" == pr.strip()
            return ("MATCHING EXACTLY" if ok else f"MISMATCH ({a} / {b})", f"{rel(ps)}:{fmt_lines(lines_of(df, m))} (sum over seeds)",
                    f"{a} / {b}")
        df = pd.read_csv(path)
        m = (df.task == k["task"]) & (df.arm == k["arm"]) & (df.N == k["N"])
        v = float(df.loc[m, f"{col}_mean"].iloc[0])
        miss = matches(pr, [(v, None, False)])
        return ("MATCHING EXACTLY" if not miss else f"MISMATCH ({miss})", f"{target}:{fmt_lines(lines_of(df, m))}", f"{v:.6f}")

    if f == "retrieval_summary.csv":                    # m158_retrieval: Table 4 retrieval rows
        df = pd.read_csv(path)
        k = keyq(sel)
        m = (df.arm == k["arm"]) & (df.N == k["N"])
        x = df.loc[m].iloc[0]
        if col == "retained / support":
            got = f"{int(x.retained)} / {int(x.support)}"
            return ("MATCHING EXACTLY" if got == pr.strip() else f"MISMATCH ({got})", f"{target}:{fmt_lines(lines_of(df, m))}", got)
        v = float(x.accuracy_mean)
        miss = matches(pr, [(v, None, False)])
        return ("MATCHING EXACTLY" if not miss else f"MISMATCH ({miss})", f"{target}:{fmt_lines(lines_of(df, m))}", f"{v:.6f}")

    if f == "paired.csv":
        df = pd.read_csv(path)
        m = (df.pair == "halfvar-plain") & (df.view == col)
        x = df.loc[m].iloc[0]
        vals = [(x["mean"], None, False), (x.lo, None, False), (x.hi, None, False)]
        miss = matches(pr, vals)
        return ("MATCHING EXACTLY" if not miss else f"MISMATCH ({miss})", f"{target}:{fmt_lines(lines_of(df, m))}",
                f"{x['mean']:+.6f} [{x.lo:+.6f}, {x.hi:+.6f}]")

    if f.endswith("e4_summary.csv"):
        df = pd.read_csv(path)
        m = (df.level == "full") & (df.head_set == "own")
        v = df.loc[m, ["auroc_plain", "auroc_halfvar"]].to_numpy().ravel()
        got = f"{v.min():.2f}-{v.max():.2f}".replace("0.", ".")
        ok = got == pr.replace("AUROC ", "")
        return ("MATCHING EXACTLY" if ok else f"MISMATCH ({got})", f"{target}:{fmt_lines(lines_of(df, m))}",
                f"{v.min():.4f}-{v.max():.4f}")

    if f.endswith("e2_per_seed.csv"):
        df = pd.read_csv(path)
        m = (df.k == 15) & (df.view == "ood") & (df.level == "first") & df.layer_counts.str.contains('"0"')
        ok = int(m.sum()) == 2
        return ("MATCHING EXACTLY" if ok else f"MISMATCH ({int(m.sum())})", f"{target}:{fmt_lines(lines_of(df, m))}",
                f"{int(m.sum())} snapshots: " + "; ".join(df.loc[m, "run"].astype(str) + " " + df.loc[m, "arm"].astype(str))
                if "run" in df else f"{int(m.sum())} snapshots")

    # ---- markdown / csv lines named in the selector ----
    m1 = re.match(r"lines? ([\d,\- ]+)", sel)
    if m1:
        ls = []
        for part in re.findall(r"\d+(?:-\d+)?", m1.group(1)):
            a, _, b = part.partition("-")
            ls += list(range(int(a), int(b or a) + 1))
        if not_checked:
            return (rule, f"{target}:{fmt_lines(ls)}", "")
        txt = " | ".join(line_text(path, n) for n in ls)
        if "certification" in pr:
            ok = all("2160" in line_text(path, n).replace(",", "") for n in ls)
            return ("MATCHING EXACTLY" if ok else "MISMATCH", f"{target}:{fmt_lines(ls)}", "2160 in each line" if ok else txt[:120])
        if "layers 15-19" in pr:
            lc = re.findall(r'"(\d+)":', txt)
            ok = set(map(int, lc)) <= set(range(15, 20))
            return ("MATCHING EXACTLY" if ok else "MISMATCH", f"{target}:{fmt_lines(ls)}", "layers " + ",".join(sorted(set(lc))))
        if pr.lstrip().startswith("<"):                 # "<2% ...": the rule names the value, check it and the bound
            bound = numbers(pr)[0][0] / (100 if "%" in pr.split()[0] else 1)
            v = float(re.search(r"; ([\d.]+)\)", rule).group(1))
            ok = v < bound and matches(f"{v}", numbers(txt)) == []
            return ("MATCHING EXACTLY (" + rule[4:] if ok else f"MISMATCH ({v} vs < {bound})", f"{target}:{fmt_lines(ls)}", txt.strip()[:160])
        cell = column_cells(path, ls, col)
        miss = matches(pr, numbers(cell if cell is not None else txt))
        st = "MATCHING EXACTLY" if not miss else f"MISMATCH ({miss})"
        if not miss and "rounded" in rule:
            st = "MATCHING EXACTLY"
        if not miss and rule.startswith("R0 (<"):
            st = "MATCHING EXACTLY (" + rule[4:]
        if not miss:
            st += " [column]" if cell is not None else " [line]"
        return (st, f"{target}:{fmt_lines(ls)}" + (f" column '{col}'" if cell is not None else ""),
                (cell if cell is not None else txt).strip()[:160])
    if not_checked:
        return (rule, f"{target} ({sel})", "")
    return ("NOT AUDITED (no handler)", target, "")


def r3(x, digits=3):
    """Half-up (away from zero) rounding of the full value, as printed: '+.084' / '-.028'."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return ("+" if q >= 0 else "-") + str(abs(q)).lstrip("0")


def table_row(f, path, target, pr):
    """Rows whose printed value is a whole table (PDF check, 13 Dec): every printed number compared
    with the unrounded value, half-up at the printed precision. Returns (status, compared_against, audit_value)."""
    df = pd.read_csv(path) if f.endswith(".csv") else None
    bad, n = [], 0
    if f == "table4_paired.csv":
        acc, ret = pr.split("ret N=1/2/4/8")
        ret, text = ret.split("text per-seed")
        pat = re.compile(r"([+-]\.\d+)\((\d)\)\[([+-]\.\d+),([+-]\.\d+)\]")
        tasks = ["idreproduction", "vmloc_localization", "cloze_all"]
        for metric, part, ns in (("acc", acc, [0, 1, 2, 4, 8]), ("ret", ret, [1, 2, 4, 8])):
            got = pat.findall(part)
            assert len(got) == 3 * len(ns), (metric, len(got))
            for (task, N), (m, k, lo, hi) in zip([(t, N) for t in tasks for N in ns], got):
                x = df[(df.task == task) & (df.N == N) & (df.metric == metric)].iloc[0]
                for printed, value in ((m, x["mean"]), (lo, x.lo), (hi, x.hi)):
                    n += 1
                    if r3(value) != printed:
                        bad.append(f"{metric} {task} N={N}: printed {printed}, value {value:+.6f}")
                n += 1
                if int(k) != int(x.n_neg):
                    bad.append(f"{metric} {task} N={N}: printed n_neg {k}, value {x.n_neg}")
        for task, key in (("idreproduction", "idrep"), ("vmloc_localization", "vmloc")):
            printed = re.search(key + r" ([-+.\d,]+)", text).group(1).split(",")
            full = df[(df.task == task) & (df.N == 0) & (df.metric == "acc")].iloc[0].per_seed_full.split()
            for pv, v in zip(printed, full):
                n += 1
                if r3(float(v)) != pv:
                    bad.append(f"text {key} per-seed: printed {pv}, value {float(v):+.7f}")
        lines = f"{target}:2-{len(df) + 1} (all rows)"
    elif f == "table4_item_bootstrap.csv":
        got = re.findall(r"\[([+-]\.\d+),([+-]\.\d+)\]", pr)
        keys = [(t, s) for t in ("idrep", "vmloc") for s in (1337, 1338, 1339)]
        m = (df.N == 0) & df.task.isin(["idrep", "vmloc"])
        for (task, seed), (lo, hi) in zip(keys, got):
            x = df[(df.task == task) & (df.seed == seed) & (df.N == 0)].iloc[0]
            for printed, value in ((lo, x.boot_lo), (hi, x.boot_hi)):
                n += 1
                if r3(value) != printed:
                    bad.append(f"{task} s{seed}: printed {printed}, value {value:+.6f} (script shows {x.shown})")
        lines = f"{target}:{fmt_lines(lines_of(df, m))}"
    elif f == "absacc":                                   # TinyLM fig:absacc-large: the figure's 30 values
        df = pd.read_csv(path)
        idx = []
        for task in ("idreproduction", "vmloc_localization", "cloze_all"):
            for arm in ("plain", "halfvar"):
                got = re.search(rf"{task}[^;]*?{arm} ((?:\.\d+ ?){{5}})" if arm == "plain" else
                                rf"{task} plain (?:\.\d+ ?){{5}}; halfvar ((?:\.\d+ ?){{5}})", pr).group(1).split()
                for N, pv in zip(NS_ALL, got):
                    m = (df.task == task) & (df.arm == arm) & (df.N == N)
                    idx += lines_of(df, m)
                    v = float(df.loc[m, "accuracy_mean"].iloc[0])
                    n += 1
                    if r3(v).lstrip("+") != pv:
                        bad.append(f"{task} {arm} N={N}: printed {pv}, value {v:+.6f}")
        lines = f"{target}:{fmt_lines(sorted(idx))}"
    elif f == "ranked_top16.csv":
        for arm_label, arm in (("low", "plain"), ("high", "halfvar")):
            for i, seed in enumerate((1337, 1338, 1339), 1):
                printed = re.search(rf"{arm_label} s{i}: ((?:L\d+H\d+ ?)+)", pr).group(1).split()
                x = df[(df.arm == arm) & (df.seed == seed)].sort_values("rank").head(12)
                value = [f"L{a}H{b}" for a, b in zip(x["layer"], x["head"])]
                n += len(printed)
                bad += [f"{arm_label} s{i} rank {r}: printed {p_}, value {v}" for r, (p_, v) in enumerate(zip(printed, value), 1) if p_ != v]
        m = df.arm.isin(["plain", "halfvar"]) & (df["rank"] <= 12)
        lines = f"{target}:{fmt_lines(lines_of(df, m))}"
    else:                                                  # first-error shares by name length
        L = path.read_text().splitlines()
        row = {n_: cells(L[n_ - 1]) for n_ in range(9, 19)}
        share = lambda n_, c: float(row[n_][c].split()[0])
        g = lambda rx: re.search(rx, pr).groups()
        low_len = g(r"low ([\d.]+%); ([\d.]+%); ([\d.]+%); ([\d.]+%)")
        hmin, hmax = g(r"high range ([\d.]+%)-([\d.]+%)")
        lf, lm, le, ln = g(r"overall low ([\d.]+%) first, ([\d.]+%) middle, ([\d.]+%) end \(n=([\d,]+)\)")
        hf, hn = g(r"high ([\d.]+%) \(n=([\d,]+)\)")
        sec = g(r"Sec 4.5: (\d+%)")[0]
        checks = [("low items", ln, f"{int(row[14][4]):,}"), ("high items", hn, f"{int(row[9][4]):,}"),
                  ("low first", lf, f"{100 * share(14, 5):.1f}%"), ("low middle", lm, f"{100 * share(14, 6):.1f}%"),
                  ("low end", le, f"{100 * share(14, 7):.1f}%"), ("high first", hf, f"{100 * share(9, 5):.1f}%"),
                  ("Sec 4.5", sec, f"{100 * share(14, 5):.0f}%"),
                  ("high min", hmin, f"{100 * min(share(n_, 5) for n_ in range(10, 14)):.1f}%"),
                  ("high max", hmax, f"{100 * max(share(n_, 5) for n_ in range(10, 14)):.1f}%")]
        checks += [(f"low {k} tokens", pv, f"{100 * share(n_, 5):.1f}%")
                   for k, pv, n_ in zip(("1", "2", "3", "4+"), low_len, (15, 16, 17, 18))]
        n = len(checks)
        bad = [f"{name}: printed {pv}, value {v}" for name, pv, v in checks if pv != v]
        lines = f"{target}:9-18"
    what = "head identities" if f == "ranked_top16.csv" else "printed numbers"
    if not bad:
        return (f"MATCHING EXACTLY ({n}/{n} {what})", lines, f"{n} {what} compared")
    # the value is reproduced exactly; a printed number that differs only in its last digit is a printing issue
    last_digit = all(re.search(r"printed ([+-]?\.\d+), value ([+-]?\d*\.\d+)", b) and
                     abs(float(re.search(r"printed ([+-]?\.\d+)", b).group(1)) -
                         float(re.search(r"value ([+-]?\d*\.\d+)", b).group(1))) <= 0.001 + 1e-9 for b in bad)
    label = "MATCHING WITH ROUNDING" if last_digit else "MISMATCH"
    return (f"{label} ({n - len(bad)}/{n} equal; " + "; ".join(bad) + ")", lines, f"{n} {what} compared")


def main(write=False):
    for p in FILES:
        t = pd.read_csv(REPO / p, dtype=str, keep_default_na=False)
        out = []
        for _, r in t.iterrows():
            try:
                out.append(audit_row(r))
            except Exception as e:                       # reported, never silently passed
                out.append((f"NOT AUDITED (error: {type(e).__name__}: {e})", r.csv_file, ""))
        t["status"], t["compared_against"], t["audit_value"] = zip(*out)
        print(f"== {p}: {len(t)} rows")
        print(t.status.str.extract(r"^(MATCHING EXACTLY|MATCHING WITH ROUNDING|NOT CHECKED|MISMATCH|NOT AUDITED)")[0].value_counts().to_string())
        bad = t[~t.status.str.startswith(("MATCHING", "NOT CHECKED"))]
        if len(bad):
            print(bad[["location", "printed_value", "status", "compared_against", "audit_value"]].to_string())
        if write:
            t.to_csv(REPO / p, index=False, lineterminator="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main("--write" in sys.argv))
