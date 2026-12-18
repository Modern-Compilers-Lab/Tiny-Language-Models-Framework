"""Submit one cell as one Slurm job.

Profile entry, for example:
    "cluster": {"type": "slurm",
                "sbatch": ["-A", "myaccount", "-p", "nvidia", "--qos=nvidia"],
                "gpu_flag": "--gres=gpu:a100:{gpus}",
                "setup": ["module load gcc/12.2.0"],
                "python": "/path/to/env/bin/python",
                "refuse_if_preempts": true}

Before submitting, the job is checked with `sbatch --test-only`. If Slurm says the job would
preempt other jobs, it is not submitted (unless refuse_if_preempts is false).
"""
import os
import re
import shlex
import subprocess
from pathlib import Path

from . import NotSubmitted


class Slurm:
    def __init__(self, name, sbatch=(), gpu_flag="--gres=gpu:{gpus}", setup=(), python=None,
                 refuse_if_preempts=True):
        self.name = name
        self.sbatch = list(sbatch)
        self.gpu_flag = gpu_flag
        self.setup = list(setup)
        self.python = python
        self.refuse_if_preempts = refuse_if_preempts

    def script(self, command, cwd, resources, name, log_folder):
        h, m = divmod(max(1, round(float(resources.get("hours", 4)) * 60)), 60)
        lines = [
            "#!/bin/bash",
            f"#SBATCH -J {name[:60]}",
            f"#SBATCH -o {log_folder}/{name}-%j.out",
            f"#SBATCH -t {h:02d}:{m:02d}:00",
            f"#SBATCH -c {int(resources.get('cpus', 8))}",
            f"#SBATCH --mem={resources.get('memory', '64G')}",
        ]
        lines += [f"#SBATCH {option}" for option in _pairs(self.sbatch)]
        gpus = int(resources.get("gpus", 0))
        if gpus:
            lines.append("#SBATCH " + self.gpu_flag.format(gpus=gpus))
        lines += ["", "set -e", *self.setup]
        for var in ("CODELAB_PROFILE", "CODELAB_RESULTS", "CODELAB_STORE"):
            if os.environ.get(var):
                lines.append(f"export {var}={shlex.quote(os.environ[var])}")
        if self.python:
            command = [self.python, *command[1:]]
        lines += [f"cd {shlex.quote(str(cwd))}", "exec " + shlex.join(command), ""]
        return "\n".join(lines)

    def submit(self, command, cwd, resources, name, log_folder):
        log_folder = Path(log_folder)
        log_folder.mkdir(parents=True, exist_ok=True)
        path = log_folder / f"{name}.sbatch"
        path.write_text(self.script(command, cwd, resources, name, log_folder))
        test = subprocess.run(["sbatch", "--test-only", str(path)], capture_output=True, text=True)
        report = (test.stdout + test.stderr).strip()
        if self.refuse_if_preempts and "Preempts" in report:
            raise NotSubmitted(f"Slurm says this job would preempt others ({report})")
        if test.returncode != 0:
            raise NotSubmitted(f"sbatch --test-only failed ({report})")
        done = subprocess.run(["sbatch", str(path)], capture_output=True, text=True)
        match = re.search(r"Submitted batch job (\d+)", done.stdout)
        if not match:
            raise NotSubmitted(f"sbatch failed ({(done.stdout + done.stderr).strip()})")
        return f"job {match.group(1)} (estimated: {report})"


def _pairs(options):
    """Join ["-A", "acct", "-p", "x", "--qos=y"] into SBATCH lines ["-A acct", "-p x", "--qos=y"]."""
    lines, i = [], 0
    while i < len(options):
        option = options[i]
        if option.startswith("-") and not option.startswith("--") and i + 1 < len(options):
            lines.append(f"{option} {options[i + 1]}")
            i += 2
        else:
            lines.append(option)
            i += 1
    return lines
