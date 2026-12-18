"""GPU lanes: a job queue for a multi-GPU machine without Slurm.

A queue is a folder with the subfolders pending/, running/, done/, skipped/, failed/. Each job is one
small JSON file (command, working directory, environment, GPUs needed). Submitting writes a
file to pending/. A lane is a worker process that owns some GPUs and runs jobs one at a time:

    python -m codelab lanes worker --queue /path/to/codelab_lanes --gpus 0,1 --name lane01

A job moves pending/ -> running/ -> done/, skipped/ (its data are not on this machine) or failed/,
and its output goes to <queue>/logs/.
If a lane is restarted, the jobs it was running go back to pending/ (the experiments resume
from their saved state). Profile entry:
    "lanes": {"type": "lanes", "queue": "/path/to/codelab_lanes"}
"""
import datetime as _dt
import json
import os
import subprocess
import time
from pathlib import Path

FOLDERS = ("pending", "running", "done", "skipped", "failed", "logs")
PASSED_ON = ("PYTHONPATH", "PYTHONHASHSEED")          # with every CODELAB_ variable


def _write(path, job):
    """Write a job file in one step, so that a lane never reads half a file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=2))
    tmp.rename(path)


class Lanes:
    def __init__(self, name, queue):
        self.name = name
        self.queue = Path(queue)

    def submit(self, command, cwd, resources, name, log_folder=None):
        for sub in FOLDERS:
            (self.queue / sub).mkdir(parents=True, exist_ok=True)
        job = {
            "name": name,
            "command": command,
            "cwd": str(cwd),
            "gpus": int(resources.get("gpus", 1)),
            "env": {k: v for k, v in os.environ.items() if k.startswith("CODELAB_") or k in PASSED_ON},
            "submitted": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        path = self.queue / "pending" / f"{_dt.datetime.now():%Y%m%d%H%M%S%f}_{name}.json"
        _write(path, job)
        return f"queued {path.name}"


def worker(queue, gpus, name, poll_seconds=30, forever=True):
    """Run queued jobs on `gpus` (a list of GPU ids) until stopped (forever=False: until none is left)."""
    queue = Path(queue)
    for sub in FOLDERS:
        (queue / sub).mkdir(parents=True, exist_ok=True)
    # Jobs this lane was running when it stopped go back to the queue.
    for path in (queue / "running").glob(f"*__{name}.json"):
        path.rename(queue / "pending" / path.name.replace(f"__{name}", ""))
    print(f"[lanes] {name} on GPUs {gpus}, queue {queue}")
    while True:
        job_path = None
        for candidate in sorted((queue / "pending").glob("*.json")):
            job = json.loads(candidate.read_text())
            if job.get("gpus", 1) <= len(gpus):
                target = queue / "running" / f"{candidate.stem}__{name}.json"
                try:
                    candidate.rename(target)   # atomic: only one lane gets the job
                except FileNotFoundError:
                    continue
                job_path = target
                break
        if job_path is None:
            if not forever:
                return
            time.sleep(poll_seconds)
            continue
        env = dict(os.environ, **job.get("env", {}))
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus[: job.get("gpus", 1)])
        log = queue / "logs" / f"{job_path.stem}.out"
        print(f"[lanes] {name} starts {job['name']}")
        with open(log, "a") as out:
            try:
                code = subprocess.run(job["command"], cwd=job["cwd"], env=env,
                                      stdout=out, stderr=subprocess.STDOUT).returncode
            except OSError as error:         # e.g. the folder is gone: the job fails, the lane goes on
                out.write(f"[lanes] could not start: {error}\n")
                code = 127
        job["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
        job["exit_code"] = code
        _write(queue / {0: "done", 3: "skipped"}.get(code, "failed") / job_path.name, job)
        job_path.unlink()
        print(f"[lanes] {name} finished {job['name']} with exit code {code}")
