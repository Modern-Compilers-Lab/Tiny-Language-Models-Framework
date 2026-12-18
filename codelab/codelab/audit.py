"""Paper audit: compare every printed number in papers/<paper>/numbers*.csv with CodeLab's outputs.

    python -m codelab audit [papers/iclr2027/numbers_tinypy.csv ...] [--write] [--recheck]

Each row of a numbers file names a question, a csv file of that question's runs, a pandas query
(selector), a column ("a / b" for several), an aggregation and a match rule (R0 exact, R1 retrain,
R2 approximate). The audit reads the newest finished run of the question that has the file and sets:

- status:
    MATCHING EXACTLY        every printed number equals our value at the printed precision;
    MATCHING WITH ROUNDING  off by at most one unit of the last printed digit: accepted;
    WITHIN TOLERANCE R1/R2  a retrained or re-scored model within 0.02 / 0.03 (only if the rule allows it);
    MISMATCH                a printed number is not found (the nearest value is given);
    NOT RUN, NOT CHECKED    with the reason;
- compared_against: <run folder>/<file> (rows), and audit_value: the values read there.

Rows that already match (e.g. the 158M audit, which needed hand-written handlers) are
kept unless --recheck is given. The matcher is the tightened matches() of the 158M audit.
"""
import json
import re
from pathlib import Path

import pandas as pd

from codelab import profile

NUM = re.compile(r"(?<![\w.%])([+\-−]?\d[\d,]*\.?\d*|[+\-−]?\.\d+)(%?)")   # "2%-100%": a range, not -100
TOLERANCE = {"R1": 0.02, "R2": 0.03}
COLUMNS = {"printed_value": "printed", "csv_file": "csv", "match_rule": "rule"}


def numbers(text):
    """[(value, decimals, is_percent)] of the numbers in a printed string or a file line."""
    out = []
    for m in NUM.finditer(str(text).replace("−", "-")):
        s, pct = m.group(1).replace(",", ""), m.group(2) == "%"
        try:
            v = float(s)
        except ValueError:
            continue
        out.append((v, len(s.split(".")[1]) if "." in s else 0, pct))
    return out


def matches(printed, values):
    """Printed numbers not equal to any value at the printed precision (percent: value x 100)."""
    missing = []
    printed = re.sub(r"\bk\s*=\s*\d+|\btop-\d+|\bL\s*=\s*\d+|\bN\s*=\s*\d+", "", str(printed))
    for p, dec, pct in numbers(printed):
        ok = False
        for v, vdec, vpct in values:
            for scale in ((1, 100) if pct and not vpct else (1,)):
                cand = v * scale
                if vdec is None:
                    ok |= abs(cand - p) <= 0.5 * 10 ** -dec + 1e-12
                    continue
                shown = vdec - (2 if scale == 100 else 0)
                if shown <= dec:
                    ok |= abs(cand - p) < 1e-9 or (shown < dec and abs(round(p, max(shown, 0)) - cand) < 1e-9)
                else:
                    ok |= abs(cand - p) <= 0.5 * 10 ** -dec + 0.5 * 10 ** -shown + 1e-12
        if not ok:
            missing.append((p, dec, pct))
    return missing


HEAD = re.compile(r"L(\d+)H(\d+(?:/\d+)*)")


def head_groups(text):
    """"L9H12,L9H13,L9H14/15" -> [{(9,12)}, {(9,13)}, {(9,14),(9,15)}]: a printed "/" lists the
    head found by the different probe sets at that place."""
    return [{(int(l), int(h)) for h in hs.split("/")} for l, hs in HEAD.findall(str(text))]


def heads_match(printed, cells):
    """Set of heads over probe sets: every printed place has one of its heads among the found
    heads, and every found head is printed."""
    found = {pair for c in cells for g in head_groups(c) for pair in g}
    groups = head_groups(printed)
    return bool(found) and all(g & found for g in groups) and found <= set().union(*groups)


def inequality(printed):
    """(">", 0.8) for ">0.80", ">80%" (as 0.8 when the values are fractions: tried both); else None."""
    m = re.fullmatch(r"\s*(>=|<=|≥|≤|>|<)\s*(.+)", str(printed))
    if not m or not numbers(m.group(2)):
        return None
    v, _, pct = numbers(m.group(2))[0]
    return m.group(1).replace("≥", ">=").replace("≤", "<="), v, pct


def inequality_holds(op, bound, pct, values):
    for scale in ((1, 100) if pct else (1,)):
        vs = [v * scale for v, _, _ in values]
        if op.startswith(">") and (min(vs) > bound or (op == ">=" and min(vs) >= bound)):
            return True
        if op.startswith("<") and (max(vs) < bound or (op == "<=" and max(vs) <= bound)):
            return True
    return False


def nearest(p, pct, values):
    """Smallest |value - printed| over the values, in the printed unit."""
    best = None
    for v, _, vpct in values:
        for scale in ((1, 100) if pct and not vpct else (1,)):
            d = abs(v * scale - p)
            best = d if best is None or d < best else best
    return best


def newest_run_with(question, filename):
    root = Path(profile.load()["results"]) / question
    if not root.is_dir():
        return None
    found = []
    for f in root.iterdir():
        try:
            c = json.loads((f / "config.json").read_text())
        except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
            continue
        if c.get("status") == "done" and (f / filename).exists() and not f.name.endswith(("_smoke", "-smoke")):
            found.append(f)
    return sorted(found)[-1] if found else None


def values_of(frame, column, aggregation):
    cols = [c.strip() for c in re.split(r" / (?![^()]*\))", str(column))]
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise KeyError(f"columns {missing} not in file")
    raw = []
    for c in cols:
        for x in frame[c].tolist():
            raw += [v for v, _, _ in numbers(x)] if isinstance(x, str) else ([float(x)] if pd.notna(x) else [])
    agg = str(aggregation).lower()
    if "count > 0" in agg or "count < 0" in agg:      # "3 / 3": how many are positive / negative
        return [(float(sum(v > 0 for v in raw)), None, False), (float(sum(v < 0 for v in raw)), None, False)]
    if "1 - x" in agg:
        raw = [1 - v for v in raw]
    if "x100" in agg:
        raw = [100 * v for v in raw]
    extra = []
    if raw and ("mean" in agg and "paired" not in agg):
        extra.append(sum(raw) / len(raw))
    if raw and "median" in agg:
        extra.append(float(pd.Series(raw).median()))
    if raw and ("min" in agg or "max" in agg):
        extra += [min(raw), max(raw)]
    return [(v, None, False) for v in raw + extra]


def audit_row(r):
    """-> (status, compared_against, audit_value)."""
    rule = str(r.rule)
    if rule.startswith(("UNMAPPED", "NOT CHECKED")):
        return (f"NOT CHECKED ({rule})", "", "")
    is_heads = str(r.aggregation).lower().startswith("set of heads")
    if not is_heads and not numbers(r.printed):
        return ("NOT CHECKED (printed value has no number)", "", "")
    run = newest_run_with(r.question, r.csv)
    if run is None:
        return (f"NOT RUN (no finished run of {r.question} with {r.csv})", "", "")
    where = f"{run.parent.name}/{run.name}/{r.csv}"
    try:
        frame = pd.read_csv(run / r.csv)
        sel = str(r.selector)
        if sel and sel.lower() not in ("nan", "all", "none", "-"):
            frame = frame.query(sel)
        if is_heads:
            cells = frame[str(r.column).strip()].astype(str).tolist()
            ok = heads_match(r.printed, cells)
            return ("MATCHING EXACTLY" if ok else "MISMATCH (head set differs)", where, " | ".join(cells)[:200])
        values = values_of(frame, r.column, r.aggregation)
    except Exception as e:                                    # noqa: BLE001 (any failure is reported)
        return (f"NOT CHECKED (cannot read: {type(e).__name__}: {str(e)[:80]})", where, "")
    shown = " ".join(f"{v:.6g}" for v, _, _ in values[:8]) + (" ..." if len(values) > 8 else "")
    if not values:
        return ("NOT RUN (no result row matches the selector)", where, "")
    ineq = inequality(r.printed)
    if ineq is not None:
        return ("MATCHING EXACTLY" if inequality_holds(*ineq, values) else "MISMATCH (inequality fails)",
                where, shown)
    missing = matches(r.printed, values)
    if not missing:
        return ("MATCHING EXACTLY", where, shown)
    gaps = [(p, dec, nearest(p, pct, values)) for p, dec, pct in missing]
    if all(d <= 10 ** -dec + 1e-9 for p, dec, d in gaps):
        return ("MATCHING WITH ROUNDING", where, shown)
    tol = next((t for k, t in TOLERANCE.items() if rule.startswith(k)), None)
    if tol is not None and "per 1000" in rule:         # counts per 1,000 items, not shares
        tol *= 1000
    if tol is not None and all(d <= tol + 1e-9 for _, _, d in gaps):
        return (f"WITHIN TOLERANCE {rule[:2]} (max |diff| {max(d for *_, d in gaps):.3f})", where, shown)
    worst = max(gaps, key=lambda g: g[2])
    return (f"MISMATCH (printed {worst[0]}, nearest differs by {worst[2]:.4g})", where, shown)


def audit_file(path, write=False, recheck=False):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    view = frame.rename(columns=COLUMNS)
    for c in ("status", "compared_against", "audit_value"):
        if c not in frame.columns:
            frame[c] = ""
    for i, r in view.iterrows():
        if not recheck and str(frame.at[i, "status"]).startswith(("MATCHING", "WITHIN TOLERANCE", "NOT CHECKED")):
            continue
        frame.loc[i, ["status", "compared_against", "audit_value"]] = audit_row(r)
    if write:
        frame.to_csv(path, index=False)
    return frame


def tally(frame):
    kind = frame.status.str.extract(r"^(MATCHING EXACTLY|MATCHING WITH ROUNDING|WITHIN TOLERANCE|MISMATCH|NOT RUN|NOT CHECKED)")[0]
    return kind.fillna("other").value_counts().to_dict()


def main(paths=None, write=False, recheck=False):
    repo = Path(__file__).resolve().parents[1]
    paths = [Path(p) for p in paths] if paths else sorted(repo.glob("papers/*/numbers*.csv"))
    for p in paths:
        frame = audit_file(p, write=write, recheck=recheck)
        print(f"{p.relative_to(repo) if p.is_absolute() else p}: {len(frame)} rows {tally(frame)}")
        for _, r in frame[frame.status.str.startswith("MISMATCH")].iterrows():
            print(f"   MISMATCH {r.get('location', '')}: printed {r.get('printed', r.get('printed_value'))} | {r.status}")
