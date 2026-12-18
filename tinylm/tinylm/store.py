"""The store: large outputs (datasets, token files, checkpoints) saved once and reused.

Library functions that are expensive are decorated with @stored. Calling one with the same
inputs a second time returns the saved result instead of recomputing it, and the log says so:

    @stored("datasets", load=Dataset.open)
    def generate(language, n, seed, *, out):
        ...                       # write files into the folder `out`

    generate("alpha", 1000, seed=1)    # computes, saves to <store>/datasets/generate-<hash>/
    generate("alpha", 1000, seed=1)    # [tinylm] reused datasets/generate-<hash>

How it works, in four rules:
1. The key of a call is the function's name, its `version`, and its arguments. Arguments must
   be plain values (numbers, strings, lists, dicts) or objects with a `store_key` attribute
   (datasets and models have one).
2. The function writes into `out`, a folder named <key>.partial while it works. If a run
   crashes, calling again resumes in the same folder (training uses this to resume).
3. When the function returns, the folder is renamed to its final name and an `item.json` file
   records what made it. Nothing is ever deleted: `--fresh` moves an old item aside.
   An item records the source file of its function; two functions with one name and the same
   arguments, in two files, are an error, not a reuse.
4. A lock stops two jobs from computing the same item at the same time; the second waits.
"""
import datetime as _dt
import functools
import hashlib
import inspect
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

from . import profile, runs

FRESH = os.environ.get("TINYLM_FRESH", "") == "1"   # set by --fresh
_made_here = set()    # items this process computed: --fresh does not compute them again


def _plain(value):
    """Turn an argument into a JSON-able value for the key."""
    if hasattr(value, "store_key"):
        return {"store_key": value.store_key}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "__dict__"):  # small settings objects (dataclasses, policies)
        return {"type": type(value).__name__, **{k: _plain(v) for k, v in sorted(vars(value).items())
                                                if not k.startswith("_")}}
    raise TypeError(f"Cannot use {type(value).__name__} in a store key; give it a store_key.")


def key_of(function_name, version, arguments):
    text = json.dumps({"f": function_name, "v": version, "args": _plain(arguments)},
                      sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class _Lock:
    """A lock that works on shared cluster file systems: a folder created atomically.

    The holder refreshes a heartbeat file every minute. A lock whose heartbeat is older than
    ten minutes belongs to a job that died (killed, timed out) and is taken over.
    """

    STALE_SECONDS = 600
    POLL_SECONDS = 15

    def __init__(self, path):
        self.path = Path(path)

    def _beat(self):
        while not self._stop.wait(60):
            try:
                (self.path / "heartbeat").write_text(f"{socket.gethostname()} {os.getpid()} {time.time()}")
            except OSError:
                pass

    def _age(self):
        """Seconds since the holder's last sign of life; None if the lock is gone."""
        for path in (self.path / "heartbeat", self.path):
            try:
                return time.time() - path.stat().st_mtime
            except FileNotFoundError:
                pass
        return None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        waited = False
        while True:
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                age = self._age()
                if age is None:              # released since: try again
                    continue
                if age > self.STALE_SECONDS:
                    print(f"[tinylm] taking over a stale lock {self.path.name} (no heartbeat for {age:.0f} s)")
                    old = self.path.with_name(f"{self.path.name}.stale-{socket.gethostname()}-{os.getpid()}")
                    try:
                        self.path.rename(old)        # only one of several waiting jobs can do this
                    except OSError:
                        continue
                    shutil.rmtree(old, ignore_errors=True)
                    continue
                if not waited:
                    print(f"[tinylm] waiting for another job working on {self.path.stem}")
                    waited = True
                time.sleep(self.POLL_SECONDS)
        (self.path / "heartbeat").write_text(f"{socket.gethostname()} {os.getpid()} {time.time()}")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        shutil.rmtree(self.path, ignore_errors=True)


def _source(function):
    """The file of a function: relative to its 'questions' folder or to the package, so that it
    is the same on every machine."""
    path = Path(inspect.getfile(function)).resolve()
    for parent in path.parents:
        if parent.name in ("questions", "tinylm"):
            return path.relative_to(parent.parent).as_posix()
    return path.name


def _read_item(folder):
    try:
        return json.loads((folder / "item.json").read_text())
    except FileNotFoundError:
        return {}


def stored(kind, load=None, version=1):
    """Decorator for an expensive function whose output is a folder in the store.

    kind     subfolder of the store ("datasets", "models", "tokens", ...)
    load     function(folder) -> object returned to the caller; default: the folder Path
    version  increase it when a change to the function changes its output
    """

    def decorate(function):
        signature = inspect.signature(function)
        source = _source(function)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            arguments = {k: v for k, v in bound.arguments.items() if k != "out"}
            key = key_of(function.__qualname__, version, arguments)
            name = f"{function.__name__}-{key}"
            final = profile.store_root() / kind / name
            partial = final.with_name(name + ".partial")

            with _Lock(final.with_name(name + ".lock")):
                if final.exists() and FRESH and final not in _made_here:
                    aside = final.with_name(f"{name}.old-{_dt.datetime.now():%Y%m%d%H%M%S}")
                    final.rename(aside)
                    print(f"[tinylm] --fresh: moved the old {kind}/{name} to {aside.name}")
                reused = final.exists()
                if reused:
                    made_from = (_read_item(final).get("source") or "").replace("codelab/", "tinylm/", 1)   # the package's earlier name
                    if made_from and made_from != source:
                        raise RuntimeError(f"{kind}/{name} was made by {function.__name__} of {made_from}, not of "
                                           f"{source}: rename one of the two functions")
                    print(f"[tinylm] reused {kind}/{name}")
                else:
                    print(f"[tinylm] computing {kind}/{name} ({function.__name__})")
                    partial.mkdir(parents=True, exist_ok=True)
                    started = _dt.datetime.now().isoformat(timespec="seconds")
                    function(*args, **kwargs, out=partial)
                    run = runs.current()
                    item = {
                        "function": f"{function.__module__}.{function.__qualname__}",
                        "source": source,
                        "version": version,
                        "arguments": _plain(arguments),
                        "started": started,
                        "finished": _dt.datetime.now().isoformat(timespec="seconds"),
                        "made_by_run": str(run.folder) if run else None,
                    }
                    (partial / "item.json").write_text(json.dumps(item, indent=2) + "\n")
                    partial.rename(final)
                    _made_here.add(final)
            run = runs.current()
            if run is not None:
                run.record_input(kind, name, final, reused)
            return load(final) if load else final

        wrapper.stored_kind = kind
        wrapper.stored_version = version
        return wrapper

    return decorate


def list_items(kind=None):
    """(kind, name, item.json contents) for every finished item in the store."""
    root = profile.store_root()
    kinds = [kind] if kind else sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
    found = []
    for k in kinds:
        for folder in sorted((root / k).glob("*")):
            info = folder / "item.json"
            if folder.is_dir() and info.exists():
                found.append((k, folder.name, json.loads(info.read_text())))
    return found
