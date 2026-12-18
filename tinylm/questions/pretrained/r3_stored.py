"""Shared by pretrained/{renamed_accuracy_seeds, benchmarks_05b, forgetting}: rebuild the analyses
of the continued-pretraining runs FROM STORED RAW OUTPUTS, by running the original analysis scripts (profile path
pretrained_code = runs/work/code), unchanged, in this process. No model is loaded, nothing is re-scored, no GPU.

Raw inputs read by those scripts (all stored, read only):
  per-occurrence identifier results  results/R3/eval/*.npz, results/R3/cpt_v2/idrep6/*.npz, results/R4/idrep6/*.npz,
                                     results/R3/forgetting/idrep6{,_all}/*.npz, <ablation runs>/qwen/*_t4.npz
  per-task benchmark results         results/R3/bench/scored/<tag>_{humaneval,mbpp,py150}.jsonl, results/R3/bench/sets
  per-token losses                   results/R3/forgetting/loss/*.json, results/R3/forgetting/D5/canon_*.json

Safety: while a script runs, every file opened for writing outside the current TinyLM run folder is redirected into
<run>/stored_script_outputs/<basename>, and os.makedirs outside the run folder does nothing; the stored analysis files
are never touched. The scripts that append to results.csv (r3f_csv, r3m_csv3, r3q_csv_perseed, r3_lr_rule) are never
imported.

Each cell writes
  check_against_stored.csv  every leaf of the rebuilt analysis json compared with the stored json of the same name (R0:
                            the same code on the same raw outputs must give the same numbers bit for bit)
  values.csv                every numeric leaf of the rebuilt json: analysis, path ("/"-joined keys), value
"""
import builtins
import importlib
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd

from tinylm import profile, results


def _stored_root():
    """runs/work under profile path meanabl45_root; the original scripts hard-code this folder of the original
    machine. Where no profile names it: a placeholder, so that importing works and any read under it fails."""
    try:
        return str(profile.path("meanabl45_root") / "runs/work")
    except profile.ProfileError:
        return "<profile path meanabl45_root>/runs/work"


STORED = _stored_root()
NEVER_IMPORT = {"r3f_csv", "r3m_csv3", "r3q_csv_perseed", "r3_lr_rule", "r3v2_collect"}


def out_dir():
    d = results.folder() / "stored_script_outputs"
    d.mkdir(exist_ok=True)
    return d


class guarded:
    """Redirect writes outside the run folder into stored_script_outputs/ (see module docstring)."""

    def __enter__(self):
        self.run = results.folder().resolve()
        self.out = out_dir()
        self.real_open, self.real_makedirs = builtins.open, os.makedirs
        self.redirected = []
        real_open, run, out, red = self.real_open, str(self.run), self.out, self.redirected

        def g_open(file, mode="r", *a, **k):
            if isinstance(file, (str, os.PathLike)) and any(c in mode for c in "wax+"):
                p = Path(file).resolve()
                if not str(p).startswith(run):
                    red.append(str(p))
                    file = out / p.name
            return real_open(file, mode, *a, **k)

        real_makedirs = self.real_makedirs

        def g_makedirs(name, *a, **k):
            if str(Path(name).resolve()).startswith(run):
                return real_makedirs(name, *a, **k)

        builtins.open, os.makedirs = g_open, g_makedirs
        return self

    def __exit__(self, *exc):
        builtins.open, os.makedirs = self.real_open, self.real_makedirs
        (self.out / "redirected_writes.txt").write_text("\n".join(self.redirected) + "\n")
        return False


def load(name, argv=(), env=None):
    """Import runs/work/code/<name>.py (a fresh module) with sys.argv and environment set as the script expects."""
    if name in NEVER_IMPORT:
        raise ValueError(f"{name} appends to results.csv; never imported here")
    code = str(profile.path("pretrained_code"))
    if code not in sys.path:
        sys.path.insert(0, code)
    sys.argv = [f"{code}/{name}.py", *map(str, argv)]
    os.environ.update({k: str(v) for k, v in (env or {}).items()})
    sys.modules.pop(name, None)
    return importlib.import_module(name)


def run_main(name, argv=(), env=None):
    """Run runs/work/code/<name>.py as __main__ (its own command line), inside guarded()."""
    import runpy
    if name in NEVER_IMPORT:
        raise ValueError(f"{name} appends to results.csv; never run here")
    code = str(profile.path("pretrained_code"))
    if code not in sys.path:
        sys.path.insert(0, code)
    sys.argv = [f"{code}/{name}.py", *map(str, argv)]
    os.environ.update({k: str(v) for k, v in (env or {}).items()})
    return runpy.run_path(f"{code}/{name}.py", run_name="__main__")


def flatten(x, prefix=""):
    """[(path, leaf)] of a json-like object; list items are indexed by position."""
    if isinstance(x, dict):
        out = []
        for k, v in x.items():
            out += flatten(v, f"{prefix}/{k}" if prefix else str(k))
        return out
    if isinstance(x, (list, tuple)):
        out = []
        for i, v in enumerate(x):
            out += flatten(v, f"{prefix}/{i}" if prefix else str(i))
        return out
    return [(prefix, x)]


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def record(analysis, rebuilt, stored_file, ignore=("when",)):
    """Write values.csv rows for `rebuilt` (a dict, or the path of the rebuilt json) and compare it with the stored
    json `stored_file` leaf by leaf (check_against_stored.csv)."""
    if not isinstance(rebuilt, dict):
        rebuilt = json.load(open(rebuilt))
    # json round trip, as the stored file went through json (tuple keys -> str, tuples -> lists, nan kept)
    rebuilt = json.loads(json.dumps(rebuilt, default=str))
    flat = flatten(rebuilt)
    rows = [dict(analysis=analysis, path=p, value=float(v)) for p, v in flat if _num(v)]
    rows += [dict(analysis=analysis, path=p, value=float(v)) for p, v in flat if isinstance(v, bool)]
    rows += [dict(analysis=analysis, path=p, value=str(v)) for p, v in flat if isinstance(v, str)]
    results.save(f"values_{analysis}.csv", pd.DataFrame(rows))
    stored = dict(flatten(json.load(open(stored_file))))
    mine = dict(flat)
    n_eq = n_num = n_diff = 0
    worst, diffs = 0.0, []
    for p, v in mine.items():
        if any(p.split("/")[-1] == i or p.startswith(i + "/") for i in ignore):
            continue
        if p not in stored:
            diffs.append(f"{p}: missing in stored")
            n_diff += 1
            continue
        s = stored[p]
        if _num(v) and _num(s):
            n_num += 1
            same = (v == s) or (isinstance(v, float) and isinstance(s, float) and math.isnan(v) and math.isnan(s))
            if same:
                n_eq += 1
            else:
                n_diff += 1
                worst = max(worst, abs(v - s))
                diffs.append(f"{p}: rebuilt {v!r} stored {s!r}")
        elif v != s:
            n_diff += 1
            diffs.append(f"{p}: rebuilt {v!r} stored {s!r}")
    only_stored = [p for p in stored if p not in mine and not any(p.split("/")[-1] == i for i in ignore)]
    # the same tally per top-level section (a stored file can be a snapshot taken before every input existed)
    for sec in dict.fromkeys(p.split("/")[0] for p in list(mine) + list(stored)):
        ks = [p for p in mine if p.split("/")[0] == sec and _num(mine[p]) and not any(p.split("/")[-1] == i for i in ignore)]
        eq = sum(1 for p in ks if p in stored and _num(stored[p]) and (mine[p] == stored[p] or (mine[p] != mine[p] and stored[p] != stored[p])))
        nd = [p for p in ks if not (p in stored and _num(stored[p]) and (mine[p] == stored[p] or (mine[p] != mine[p] and stored[p] != stored[p])))]
        so = [p for p in stored if p.split("/")[0] == sec and p not in mine]
        results.add("check_by_section.csv", analysis=analysis, section=sec, numeric=len(ks), numeric_equal=eq,
                    differing_or_missing=len(nd), only_in_stored=len(so),
                    max_abs_diff=max([abs(mine[p] - stored[p]) for p in nd if p in stored and _num(stored[p])] or [0.0]),
                    example=(nd[:1] or so[:1] or [""])[0])
    results.add("check_against_stored.csv", analysis=analysis, stored=str(stored_file), leaves=len(mine),
                numeric=n_num, numeric_equal=n_eq, differing=n_diff, only_in_stored=len(only_stored),
                max_abs_diff=worst, first_differences=" | ".join(diffs[:5])[:1000])
    print(f"[r3_stored] {analysis}: {n_eq}/{n_num} numeric leaves equal to {stored_file}; {n_diff} differ "
          f"(max |diff| {worst:g}); {len(only_stored)} only in stored")
    return rebuilt


def values(question=None):
    """All values_<analysis>.csv of the latest cells of this question, as one frame (summarize)."""
    frames = []
    for f in results.run_folders(question):
        for p in sorted(Path(f).glob("values_*.csv")):
            frames.append(pd.read_csv(p, dtype={"value": str}).assign(run=Path(f).name))
    if not frames:
        raise results.NoRuns("no values_*.csv yet: run the cells first")
    t = pd.concat(frames, ignore_index=True)
    # latest run per analysis
    last = t.groupby("analysis")["run"].max()
    t = t[t.run == t.analysis.map(last)]
    return t


def getter(t):
    idx = {(a, p): v for a, p, v in zip(t.analysis, t.path, t.value)}

    def get(analysis, path, kind=float):
        v = idx[(analysis, path)]
        return kind(v) if kind is not str else v
    return get


def triple(get, analysis, path):
    """[point, lo, hi] stored as path/0, path/1, path/2."""
    return [get(analysis, f"{path}/{i}") for i in range(3)]
