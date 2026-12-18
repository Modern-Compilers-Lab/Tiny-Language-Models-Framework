"""Shared by the stored TinyPy questions: original scripts and stored checkpoints.

The models were trained with `tinypy_repro` (train.py and the scoring scripts next to it) and
archived, one `ckpt_p<run>.tar.zst` per run, under `tinypy_work`. Two sources are kept apart:

    stored    read the numbers the original runs wrote (tinypy_work/original_runs/*.json): checks the tables
    rescore   restore the checkpoint and run the original scoring script again: checks the numbers

A machine without these two profile paths prints a message and skips the cell.
"""
import json
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from tinylm import legacy, profile, results

SOURCES = ["stored", "rescore"]


def available():
    """False (with a message) when this machine does not hold the stored runs."""
    missing = [p for p in ("tinypy_work", "tinypy_repro") if not profile.has(p)]
    if missing:
        print(f"skipped: the profile has no {' and no '.join(missing)} (the stored TinyPy runs)")
    return not missing


def work():
    return profile.path("tinypy_work")


def stored_json(name):
    return json.loads((work() / "original_runs" / name).read_text())


def find_stored(key, pattern):
    """The entry `key` of whichever stored file matching `pattern` has it."""
    for path in sorted((work() / "original_runs").glob(pattern)):
        entries = json.loads(path.read_text())
        if key in entries:
            return entries[key]
    raise KeyError(f"no {pattern} file has the entry {key}")


@contextmanager
def checkpoints(*runs):
    """Final checkpoint file of each run, restored from its archive to a temporary folder.

    A run is the part after `ckpt_p`; `ck/<file>` names a file kept in tinypy_work/original_runs/ck.
    """
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
        yield [_restore(run, Path(folder)) for run in runs]


def _restore(run, folder):
    if run.startswith("ck/"):
        return work() / "original_runs" / run
    plain, archive = work() / f"ckpt_p{run}", work() / f"ckpt_p{run}.tar.zst"
    if plain.is_dir():
        names = [p.name for p in plain.glob("checkpoint_*.pth")]
        return plain / _last(names)
    listing = subprocess.run(f"zstd -dc {archive} | tar -t", shell=True, check=True, capture_output=True, text=True)
    files = listing.stdout.split()
    member = _last([m for m in files if re.search(r"checkpoint_[0-9.]+\.pth$", m)])
    sizes = " ".join(m for m in files if m.endswith("model_cfg.json"))      # layer and width settings
    subprocess.run(f"zstd -dc {archive} | tar -x -C {folder} {member} {sizes}", shell=True, check=True)
    return folder / member


def _last(names):
    return max(names, key=lambda n: float(re.search(r"checkpoint_([0-9.]+)\.pth$", n).group(1)))


def score(script, *args, env=None, name=None):
    """One of the original scoring scripts, unchanged; returns the JSON it wrote to --out."""
    out = results.folder() / f"{name or Path(script).stem}.json"
    legacy.run(profile.path("tinypy_repro") / script, args=[*args, "--out", out],
               env=dict(PYTHONHASHSEED="0", **(env or {})), name=name)
    return json.loads(out.read_text())
