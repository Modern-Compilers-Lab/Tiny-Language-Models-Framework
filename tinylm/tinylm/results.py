"""Results are plain CSV files, written into the current run's folder.

    from tinylm import results

    results.add("accuracy.csv", diversity=0.01, seed=2345, accuracy=0.19, n=2048)
    results.save("per_program.csv", table)            # a pandas DataFrame or a list of dicts
    table = results.read("accuracy.csv")              # every finished run of this question
    table = results.read("accuracy.csv", question="renaming/diversity_sweep")

Each question chooses its own files and columns, and may write as many files as it needs.
There is no database: every file opens in a text editor, a spreadsheet or pandas. Files are
not edited after their run ends; a correction is a new run.
"""
import csv
import gzip
import inspect
import json
from pathlib import Path

from . import profile, runs


class NoRuns(FileNotFoundError, profile.MissingAsset):
    """No finished run has the file yet: a summary that needs it is skipped, not failed."""


def _open_text(path, mode):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", newline="")
    return open(path, mode, newline="")


def _value(v):
    """CSV cell for a Python value (lists and dicts as JSON, None as empty)."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v)
    return v


def _check_columns(columns):
    """Cells may not save a column `run`. Summaries may: they save what `read` gave them, and are never read by it."""
    summary = (runs.require_current().config.get("label") or "").startswith("summary")
    if "run" in columns and not summary:
        raise ValueError("a column cannot be called 'run': results.read adds it to say which run a row is from")


# ---------------------------------------------------------------------- writing
def add(filename, **row):
    """Append one row to `filename` in the current run's folder.

    The column names are the keyword names. If a later row has new columns, the file is
    rewritten with the union of columns (earlier rows get empty cells).
    """
    path = runs.require_current().path(filename)
    _check_columns(row)
    row = {k: _value(v) for k, v in row.items()}
    if not path.exists():
        with _open_text(path, "w") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return path
    with _open_text(path, "r") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        new = [k for k in row if k not in columns]
        old_rows = list(reader) if new else None
    if new:
        columns += new
        with _open_text(path, "w") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(old_rows)
            writer.writerow(row)
    else:
        with _open_text(path, "a") as f:
            csv.DictWriter(f, fieldnames=columns).writerow(row)
    return path


def save(filename, table):
    """Write a whole table to `filename` in the current run's folder.

    `table` is a pandas DataFrame or a list of dicts. Use a name ending in .csv.gz for very
    large tables; they stay CSV.
    """
    path = runs.require_current().path(filename)
    if hasattr(table, "to_csv"):
        _check_columns(table.columns)
        table.to_csv(path, index=False)
        return path
    rows = [{k: _value(v) for k, v in r.items()} for r in table]
    columns = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    _check_columns(columns)
    with _open_text(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def folder():
    """The current run's folder, for files that are not tables (figures, text)."""
    return runs.require_current().folder


# ---------------------------------------------------------------------- reading
def _caller_question():
    """Question of the experiment that called read(), found from the call stack."""
    run = runs.current()
    if run is not None:
        return run.question
    for frame in inspect.stack()[2:]:
        try:
            return runs.question_of(frame.filename)[1]
        except RuntimeError:
            continue
    raise RuntimeError("Pass question='topic/name' to results.read outside a question folder.")


def read(filename, question=None, which="latest", include_failed=False):
    """Combine `filename` over the runs of a question into one pandas DataFrame.

    A column `run` holds the run folder's name. By default only the latest finished run of
    each cell is used; which="all" uses every finished run
    (never the folders written by summarize); which="smoke" reads the latest --smoke run of
    each cell (smoke runs are otherwise ignored).
    """
    import pandas as pd

    question = question or _caller_question()
    status = None if include_failed else "done"
    found = [(f, c) for f, c in runs.list_runs(question, status=status)
             if (c.get("label") != "smoke" or which == "smoke")
             and not (c.get("label") or "").startswith("summary")]
    if which == "smoke":                     # latest smoke run of each cell only
        latest = {}
        for folder, config in found:
            if config.get("label") == "smoke":
                latest[json.dumps(config.get("cell", {}), sort_keys=True)] = (folder, config)
        found = list(latest.values())
    if which == "latest":
        latest = {}
        for folder, config in found:  # oldest first, so later runs replace earlier ones
            latest[json.dumps(config.get("cell", {}), sort_keys=True)] = (folder, config)
        found = list(latest.values())
    frames = []
    for folder, _config in found:
        path = folder / filename
        if path.exists():
            try:
                frame = pd.read_csv(path)
            except pd.errors.EmptyDataError:     # a run that found nothing to save
                continue
            frame.insert(0, "run", folder.name)
            frames.append(frame)
    if not frames:
        raise NoRuns(f"No finished run of '{question}' has a file '{filename}'.")
    return pd.concat(frames, ignore_index=True)


def run_folders(question=None, include_failed=False):
    """Paths of the run folders of a question, oldest first."""
    question = question or _caller_question()
    status = None if include_failed else "done"
    return [folder for folder, _ in runs.list_runs(question, status=status)]


def cell_folders(question=None, smoke=False):
    """Paths of the finished cells of a question, oldest first: the real ones, or the --smoke ones.

    Folders written by summarize are never included. The choice uses the label in config.json, not the folder's name.
    """
    question = question or _caller_question()
    wanted = "smoke" if smoke else ""
    return [folder for folder, config in runs.list_runs(question) if (config.get("label") or "") == wanted]
