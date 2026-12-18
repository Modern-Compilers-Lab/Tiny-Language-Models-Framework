"""Run folders: one folder per run of an experiment, created automatically.

The results tree mirrors the questions tree. For the experiment
    questions/renaming/diversity_sweep/experiment.py
one run with the settings diversity=0.01, seed=2345 writes to
    <results>/renaming/diversity_sweep/2026-12-10_194501_diversity-0.01_seed-2345/
containing
    config.json       what produced the run (settings, command, code version, machine, status, inputs)
    log.txt           everything the run printed
    README.md, experiment.py, uncommitted.diff   the code as it was when the run started
    *.csv             results written with tinylm.results.add / tinylm.results.save

Students never create these folders; tinylm.cli does.
"""
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import traceback
from pathlib import Path

from . import profile

RENAMED = {}     # settings of the running question that had another name, old -> new (cli(renamed=...))
_current = None  # the Run being executed in this process, if any


class Run:
    """One run of one experiment (usually one cell of its grid)."""

    def __init__(self, question, cell, folder, experiment_file):
        self.question = question          # e.g. "renaming/diversity_sweep"
        self.cell = dict(cell)            # e.g. {"diversity": 0.01, "seed": 2345}
        self.folder = Path(folder)
        self.experiment_file = Path(experiment_file)
        self.config = {}

    def __getstate__(self):
        """Picklable for engine._train_on_gpus (spawned GPU processes get runs.current()): the
        open log file and the saved stdout/stderr stay in this process."""
        state = dict(self.__dict__)
        state.pop("_log", None)
        state.pop("_streams", None)
        return state

    # ------------------------------------------------------------------ inputs
    def record_input(self, kind, name, path, reused):
        """Called by the store each time a stored item (dataset, model, ...) is used."""
        self.config.setdefault("inputs", []).append(
            dict(kind=kind, name=name, path=str(path), reused=bool(reused))
        )
        self._write_config()

    # ------------------------------------------------------------------ files
    def path(self, filename):
        """Path of a file inside this run's folder (subfolders are created)."""
        p = self.folder / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _write_config(self):
        tmp = self.folder / "config.json.tmp"
        tmp.write_text(json.dumps(self.config, indent=2, default=str) + "\n")
        os.replace(tmp, self.folder / "config.json")


# ---------------------------------------------------------------------- locating questions
def question_of(experiment_file):
    """Return (questions_root, question_id) for an experiment file.

    The question id is the path of the experiment's folder relative to the nearest
    ancestor folder named 'questions'.
    """
    folder = Path(experiment_file).resolve().parent
    for parent in [folder, *folder.parents]:
        if parent.name == "questions":
            return parent, folder.relative_to(parent).as_posix()
    raise RuntimeError(f"{experiment_file} is not inside a 'questions' folder")


def results_folder(question):
    """The results folder of a question (mirrors questions/<question>)."""
    return profile.results_root() / question


def safe_name(text, longest=200):
    """`text` as a file name: other characters become "-"; a longer text is cut and gets a hash."""
    name = "".join(c if c.isalnum() or c in "-_.=+" else "-" for c in text)
    if len(name) > longest:
        name = name[:longest - 9] + "-" + hashlib.sha256(text.encode()).hexdigest()[:8]
    return name


def run_name(cell, label=None, now=None):
    now = now or _dt.datetime.now()
    settings = safe_name("_".join(f"{key}-{value}" for key, value in cell.items()))
    return "_".join([now.strftime("%Y-%m-%d_%H%M%S"), *filter(None, [settings, safe_name(label or "")])])


# ---------------------------------------------------------------------- code version
def _git(args, cwd):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def code_version(path):
    """Commit, branch and uncommitted changes of the repository containing `path`."""
    cwd = Path(path).resolve().parent
    commit = _git(["rev-parse", "HEAD"], cwd).strip()
    if not commit:
        return {"commit": None}, ""
    diff = _git(["diff", "HEAD"], cwd)
    return {
        "commit": commit,
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd).strip(),
        "uncommitted_changes": bool(diff.strip()),
    }, diff


def _environment():
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("torch", "transformers", "numpy", "pandas"):
        module = sys.modules.get(package)
        if module is not None:
            env[package] = getattr(module, "__version__", "?")
    return env


def _gpus():
    info = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        info["names"] = [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        info["names"] = []
    return info


# ---------------------------------------------------------------------- start / finish
class _Tee:
    """Write to the terminal and to log.txt at the same time."""

    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start(experiment_file, cell, label=None):
    """Create the run folder and make it the current run."""
    global _current
    questions_root, question = question_of(experiment_file)
    name = run_name(cell, label)
    results_folder(question).mkdir(parents=True, exist_ok=True)
    folder, n = results_folder(question) / name, 1
    while True:                       # two runs of a cell in the same second get _2, _3, ...
        try:
            folder.mkdir(exist_ok=False)
            break
        except FileExistsError:
            n += 1
            folder = results_folder(question) / f"{name}_{n}"
    run = Run(question, cell, folder, experiment_file)

    experiment = Path(experiment_file).resolve()
    shutil.copy2(experiment, folder / "experiment.py")
    readme = experiment.parent / "README.md"
    if readme.exists():
        shutil.copy2(readme, folder / "README.md")
    version, diff = code_version(experiment)
    if diff.strip():
        (folder / "uncommitted.diff").write_text(diff)

    run.config = {
        "question": question,
        "cell": cell,
        "label": label,
        "status": "running",
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "working_directory": os.getcwd(),
        "code": version,
        "machine": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpus": _gpus(),
        "environment": _environment(),
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "inputs": [],
    }
    run._write_config()

    logfile = open(folder / "log.txt", "a", buffering=1)
    run._log = logfile
    run._streams = (sys.stdout, sys.stderr)
    sys.stdout = _Tee(sys.stdout, logfile)
    sys.stderr = _Tee(sys.stderr, logfile)
    _current = run
    print(f"[tinylm] run folder: {folder}")
    return run


def finish(run, error=None):
    """Mark the run done or failed and restore the terminal."""
    global _current
    skipped = isinstance(error, profile.MissingAsset)
    if skipped:
        print(f"[tinylm] skipped: {error}")
    elif error is not None:
        traceback.print_exception(type(error), error, error.__traceback__)
    run.config["status"] = "skipped" if skipped else "failed" if error is not None else "done"
    run.config["ended"] = _dt.datetime.now().isoformat(timespec="seconds")
    run.config["environment"] = _environment()  # packages imported during the run
    run._write_config()
    sys.stdout, sys.stderr = run._streams
    run._log.close()
    _current = None


def current():
    """The run being executed in this process (None outside a run)."""
    return _current


def require_current():
    if _current is None:
        raise RuntimeError(
            "No run is active. Results are written inside a run: start the experiment with "
            "tinylm.cli(...) (python experiment.py ...)."
        )
    return _current


# ---------------------------------------------------------------------- reading run folders
def list_runs(question, status="done"):
    """All run folders of a question, oldest first, as (folder, config) pairs."""
    root = results_folder(question)
    found = []
    if not root.exists():
        return found
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        config_file = folder / "config.json"
        if not config_file.exists():
            continue
        config = json.loads(config_file.read_text())
        config["cell"] = {RENAMED.get(k, k): v for k, v in (config.get("cell") or {}).items()}
        if status is None or config.get("status") == status:
            found.append((folder, config))
    return found
