"""Run an original (legacy) script unchanged, inside a CodeLab run.

Some published numbers are reproduced by calling the script that produced them, as it is,
until the native CodeLab version has been shown to give the same numbers. This module makes
such calls visible and recorded:

    from codelab import legacy
    out = legacy.run("release_2026/dry_framework_new/03_evaluation/eval_checkpoint.py",
                     args=["--ckpt", ckpt, "--test", test_file],
                     outputs=["results.json"])          # files copied into the run folder
    print(out.stdout_tail)

- `script` is relative to the repository root (or absolute).
- The script runs in a fresh working folder inside the current run's folder (`legacy/<name>/`),
  so files it writes with relative paths land there, never in the repository.
- Its output goes to the run's log, and config.json records the script, its arguments and the
  SHA-256 of the script file, so a later change to the script is noticed.
"""
import hashlib
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from . import runs

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LegacyResult:
    returncode: int
    folder: Path            # the working folder (inside the run folder)
    stdout_tail: str        # last lines printed, for a quick look


def script_path(script):
    path = Path(script)
    return path if path.is_absolute() else REPO_ROOT / path


def run(script, args=(), outputs=(), env=None, python=None, name=None, check=True, timeout=None):
    """Run `script` with `args`; return a LegacyResult.

    Raises if the script fails or does not write one of `outputs` (unless check=False), and if it
    runs longer than `timeout` seconds."""
    current = runs.require_current()
    path = script_path(script)
    if not path.exists():
        raise FileNotFoundError(path)
    name = name or path.stem
    folder = current.path(f"legacy/{name}/.keep").parent
    command = [python or sys.executable, str(path), *[str(a) for a in args]]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    current.config.setdefault("legacy_scripts", []).append(
        {"script": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
         "sha256": digest, "args": [str(a) for a in args], "folder": str(folder)})
    current._write_config()

    print(f"[codelab] legacy script: {' '.join(command)}")
    process = subprocess.Popen(command, cwd=folder, env=dict(os.environ, **(env or {})),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    expired = threading.Event()
    timer = threading.Timer(timeout or 0, lambda: (expired.set(), process.kill()))
    if timeout:
        timer.start()
    tail = []
    for line in process.stdout:
        sys.stdout.write(line)           # goes to the terminal and to log.txt
        tail = (tail + [line])[-40:]
    code = process.wait()
    timer.cancel()
    if expired.is_set():
        raise TimeoutError(f"legacy script {path.name} was stopped after {timeout} s")
    missing = []
    for output in outputs:
        source = folder / output
        if source.exists():
            target = current.path(Path(output).name)
            target.write_bytes(source.read_bytes())
        else:
            print(f"[codelab] expected output not found: {source}")
            missing.append(str(output))
    if check and code != 0:
        raise RuntimeError(f"legacy script {path.name} failed with exit code {code}")
    if check and missing:
        raise FileNotFoundError(f"legacy script {path.name} did not write {', '.join(missing)}")
    return LegacyResult(code, folder, "".join(tail))
