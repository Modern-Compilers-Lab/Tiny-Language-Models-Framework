"""Command line of an experiment: `cli(run, grid=..., summarize=...)` at the end of experiment.py.

    python experiment.py --diversity 0.01 --seed 2345     one cell, here
    python experiment.py --all                            every cell, here, one after another
    python experiment.py --all --diversity 0.01           every cell with diversity 0.01
    python experiment.py --all --on cluster               one cluster job per cell
    python experiment.py --status                         which cells are done, running, failed
    python experiment.py --summarize                      run summarize() (figures, tables)

Options: --again (rerun cells that already have a finished run), --fresh (recompute stored
datasets and models instead of reusing them), --dry-run (show what would run).
"""
import argparse
import itertools
import json
import os
import shlex
import sys
from pathlib import Path

from . import executors, runs
from .profile import MissingAsset

SKIPPED = 3         # exit code of a cell whose data or checkpoints are not on this machine


def _parse_value(text, choices):
    for choice in choices:
        if str(choice) == text:
            return choice
    for convert in (int, float):
        try:
            value = convert(text)
        except ValueError:
            continue
        for choice in choices:           # "0.10" means the grid's 0.1, and "1" means its 1.0
            if type(choice) in (int, float) and choice == value:
                return choice
        return value
    return text


def _cells(grid, given):
    """All cells of the grid that agree with the values given on the command line."""
    keys = list(grid)
    values = [[given[k]] if k in given else list(grid[k]) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def _cell_args(cell):
    args = []
    for key, value in cell.items():
        args += [f"--{key}", str(value)]
    return args


def _latest_status(question):
    status = {}
    for folder, config in runs.list_runs(question, status=None):
        if (config.get("label") or "").startswith("summary") or config.get("label") == "smoke":
            continue
        status[json.dumps(config.get("cell", {}), sort_keys=True)] = (config.get("status"), folder.name)
    return status


def _has_results(question, smoke):
    """True if at least one cell is finished: a real one, or with `smoke` a --smoke one."""
    labels = [config.get("label") or "" for _, config in runs.list_runs(question)]
    return any(not label.startswith("summary") and (label == "smoke") == smoke for label in labels)


def _execute(function, experiment_file, cell, label=None):
    run = runs.start(experiment_file, cell, label=label)
    try:
        function(**cell)
    except MissingAsset as error:   # e.g. the stored checkpoints are on another machine
        runs.finish(run, error)
        sys.exit(SKIPPED)
    except BaseException as error:  # noqa: BLE001  (record any failure, then re-raise)
        if not (isinstance(error, SystemExit) and not error.code):   # sys.exit(0) is a normal end
            runs.finish(run, error)
            raise
    runs.finish(run)
    print(f"[tinylm] finished: {run.folder}")


def cli(run, grid=None, summarize=None, resources=None, renamed=None, reads=()):
    """Run an experiment from the command line.

    run        function(**cell) doing one cell of the experiment
    grid       dict setting name -> list of values; the cells are all combinations
    summarize  function() that reads results and writes figures/tables (optional)
    resources  what one cell needs on a cluster, e.g. dict(gpus=1, hours=12, cpus=8, memory="64G")
    renamed    settings that had another name, {old name: new name}: runs made under the old name
               still count as done and are still read, and the old option is still accepted
    reads      other questions whose cells summarize() reads, when this one has none of its own
    """
    grid = dict(grid or {})
    runs.RENAMED = dict(renamed or {})
    resources = dict(resources or {})
    experiment_file = Path(sys.modules[run.__module__].__file__ if run.__module__ != "__main__"
                           else sys.argv[0]).resolve()
    _, question = runs.question_of(experiment_file)

    parser = argparse.ArgumentParser(description=(sys.modules[run.__module__].__doc__ or "").strip())
    for key, values in grid.items():
        parser.add_argument(f"--{key}", help=f"one of {list(values)}".replace("%", "%%"))
    for old, new in runs.RENAMED.items():
        parser.add_argument(f"--{old}", dest=new, help=argparse.SUPPRESS)
    parser.add_argument("--all", action="store_true", help="run every cell (or every cell matching the values given)")
    parser.add_argument("--on", default="local", help="where to run: local, or an executor of the profile")
    parser.add_argument("--status", action="store_true", help="show the status of every cell")
    parser.add_argument("--summarize", action="store_true", help="run summarize()")
    parser.add_argument("--again", action="store_true", help="also run cells that already finished")
    parser.add_argument("--fresh", action="store_true", help="recompute stored datasets/models")
    parser.add_argument("--dry-run", action="store_true", help="show what would run")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny sizes to check the wiring; runs are labelled 'smoke' and ignored by results.read")
    args = parser.parse_args()

    if args.smoke:
        os.environ["TINYLM_SMOKE"] = "1"
    if args.fresh:
        os.environ["TINYLM_FRESH"] = "1"
        from . import store
        store.FRESH = True

    given = {k: _parse_value(getattr(args, k), grid[k]) for k in grid if getattr(args, k) is not None}
    for key, value in given.items():        # allowed (a new seed, another model), but often a typing error
        if value not in grid[key]:
            print(f"[tinylm] note: --{key} {value} is not one of this experiment's values: "
                  f"{', '.join(str(v) for v in grid[key])}", file=sys.stderr)
    status = _latest_status(question)

    if args.status:
        count = {}
        for cell in _cells(grid, given):
            state, folder = status.get(json.dumps(cell, sort_keys=True), ("not run", ""))
            count[state] = count.get(state, 0) + 1
            print(f"{state:9s} {json.dumps(cell)} {folder}")
        print("[tinylm] " + ", ".join(f"{n} {state}" for state, n in sorted(count.items())))
        return

    if args.summarize:
        if summarize is None:
            sys.exit("This experiment has no summarize() function.")
        if not any(_has_results(q, args.smoke) for q in (question, *reads)):
            print(f"[tinylm] skipped: no cell of {', '.join(reads) or question} is finished yet"
                  f"{' with --smoke' if args.smoke else ''}, so there is nothing to summarize. Run the cells first.")
            sys.exit(SKIPPED)
        if not args.dry_run:
            _execute(lambda: summarize(), experiment_file, {}, label="summary-smoke" if args.smoke else "summary")
        return

    missing = [k for k in grid if k not in given]
    if missing and not args.all:
        parser.error(f"give --{' --'.join(missing)}, or --all to run every cell")
    cells = _cells(grid, given)
    if args.all and not args.again:
        if not args.smoke:
            cells = [c for c in cells if status.get(json.dumps(c, sort_keys=True), (None,))[0] != "done"]
        print(f"[tinylm] {len(cells)} cell(s) to run (finished cells are skipped; --again reruns them)")

    if args.dry_run:
        for cell in cells:
            print("would run:", json.dumps(cell), "on", args.on)
        return

    if args.on == "local":
        if len(cells) == 1 and not args.all:
            _execute(run, experiment_file, cells[0], label="smoke" if args.smoke else None)
            return
        outcome = {"done": [], "skipped": [], "failed": []}
        for cell in cells:  # each cell in its own process, one after another
            command = [sys.executable, str(experiment_file), *_cell_args(cell)]
            if args.fresh:
                command.append("--fresh")
            if args.smoke:
                command.append("--smoke")
            print("[tinylm] running:", shlex.join(command))
            code = executors.local.run(command, cwd=os.getcwd())
            outcome["done" if code == 0 else "skipped" if code == SKIPPED else "failed"].append(cell)
        print("[tinylm] " + ", ".join(f"{len(v)} {k}" for k, v in outcome.items()))
        for cell in outcome["failed"]:
            print("[tinylm] failed:", json.dumps(cell))
        if outcome["failed"]:
            sys.exit(1)
        return

    executor, refused = executors.get(args.on), 0
    for cell in cells:
        command = [sys.executable, str(experiment_file), *_cell_args(cell)]
        if args.fresh:
            command.append("--fresh")
        if args.smoke:
            command.append("--smoke")
        name = runs.safe_name("_".join(["cl", question, *map(str, cell.values())]), 150)
        try:
            job = executor.submit(command, cwd=os.getcwd(), resources=resources, name=name,
                                  log_folder=runs.results_folder(question) / "_jobs")
            print(f"[tinylm] submitted {json.dumps(cell)} on {args.on}: {job}")
        except executors.NotSubmitted as error:
            refused += 1
            print(f"[tinylm] NOT submitted {json.dumps(cell)} on {args.on}: {error}")
    if refused:
        sys.exit(1)
